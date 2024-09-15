import pandas as pd
from pandas import DataFrame
import json
import numpy as np
import os
import random
from warnings import filterwarnings
filterwarnings('ignore')
import re
import yaml
import torch
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM, pipeline, AutoModelForSeq2SeqLM, StoppingCriteria, StoppingCriteriaList, HfArgumentParser, set_seed
from sklearn.metrics  import classification_report
from sklearn.metrics import precision_recall_fscore_support, f1_score, accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
from typing import Optional, List
from dataclasses import dataclass, field
from huggingface_hub import login
import logging
from transformers import logging as transformers_logging
from tqdm import tqdm

logging.getLogger("transformers").setLevel(logging.ERROR)
transformers_logging.set_verbosity_error()


login(token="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")
work_dir = os.getcwd()
root_dir = os.path.dirname(work_dir)
with open(os.path.join(root_dir,'data/prompt_sa.yaml'), 'r') as file:
    Prompt = yaml.safe_load(file)

demo_list = [Prompt["p1"], Prompt["p2"], Prompt["p3"], Prompt["p4"], Prompt["p5"], Prompt["p6"], Prompt["p7"], Prompt["p8"]]

def map_relation(item_list):            #find from ap
    for item in item_list:
        number = re.findall(r'\d+', item[0])
        item[0] = int(number[0]) -1
        number = re.findall(r'\d+', item[1])
        item[1] = int(number[0]) -1
        if (item[2] == "sup" or item[2] == "add"):
            item[2] = "Support"
        if (item[2] == "und" or item[2] == "reb"):
            item[2] = "Attack"
    return(item_list)

def map_essay(item_list):
    essay = ""

    for item in item_list:
        essay += (item + " ")
    return(essay)

# Set seeds for reproducibility
def set_random_seed(seed: int):
    random.seed(seed)
    #np.random.seed(seed)
    #torch.manual_seed(seed)
    #if torch.cuda.is_available():
    #    torch.cuda.manual_seed_all(seed)
    set_seed(seed)  # Setting the seed for the transformers library

@dataclass
class ScriptArguments:

    model_name: Optional[str] = field(default="mistralai/Mistral-7B-v0.1", metadata={"help": "the model name"})
    output_name: Optional[str] = field(default="argmin", metadata={"help": "the output directory"})
    dataset_name: Optional[str] = field(
        default="dfMT_PC.json", metadata={"help": "the dataset name"}
    )
    shot_num: Optional[int] = field(default=int, metadata={"help": "the number of shots. Could be 0-12"})
    prompt_style: Optional[str] = field(default="simple", metadata={"help": "the prompt style. Can be simple or context"})
    gen_seed: Optional[int] = field(default=None, metadata={"help": "the seed for generation"})

class StoppingCriteriaarg(StoppingCriteria):

    def __init__(self, stops = []):
        super().__init__()
        self.stops = [stop.to("cuda") for stop in stops]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for seq in input_ids:
            for stop in self.stops:
                if len(stop.shape)==0:
                    stop=stop.unsqueeze(0)
                if len(seq) >= len(stop) and torch.all((stop == seq[-len(stop):])).item():
                    #print(stop, seq[-len(stop):])
                    return True
        return False
    
def extract_ans_sa(output):
    """
    use re to find and extract the answe 'Support' or 'Attack' from the model output. If no answer found return 'INVALID')
    
    """
    output = output.lower()
    match = re.search(r'\b(support|attack|contrast)\b', output)
    if match:
        out = match.group(1)
        if out == "contrast":
            out = "Attack"
        elif out == "support":
            out = "Support"
        else:
            out = "Attack"
        return out
    else:
        return 'INVALID'

def format_prompt_context(Essay, se1, se2, shot_numbers, prompt_list = demo_list, with_sys=True):
    """
    format the input prompt with the given context and query text
    
    """
    random.shuffle(prompt_list)
    
    system = f"You are an expert in linguistics and you are very good at Relation Mining.  Now you are given two sentences in an essay. Your task is to classify the relationship between the two sentences as 'Support' if Sentence 1 supports the stance of Sentence 2; or 'Attack' if Sentence 1 does not support Sentence 2. Provide only one word. DO NOT give explanation."
    if with_sys:
        messages = [
            {"role": "system", "content": system},
        ]
    else:
        messages = [{"role": "user", "content": system}]
        messages.append({"role": "assistant", "content": "Sure, I can help you with that. Let's start.\n"})
    
    for i in range(shot_numbers):
        messages.append({"role": "user", "content": f"{prompt_list[i]['demo']}"})
        messages.append({"role": "assistant", "content": f"{prompt_list[i]['answer']}"})
    
    messages.append({"role": "user", "content": f"Consider the Essay:{Essay}. Sentence 1:{se1}. Sentence 2:{se2}."})
    messages.append({"role": "assistant", "content": f"The relationship between Sentence 1 and Sentence 2 is:"})
    return messages

def format_prompt_simple(Essay, se1, se2, shot_numbers, prompt_list = demo_list, with_sys=True):
    """
    format the input prompt with the given context and query text
    
    """
    # shuffle the prompt list:
    random.shuffle(prompt_list)

    system = f"You are an expert in linguistics and you are very good at Relation Mining.  Now you are given two sentences in an essay. Your task is to classify the relationship between the two sentences as 'Support' if Sentence 1 supports the stance of Sentence 2; or 'Attack' if Sentence 1 does not support Sentence 2. Provide only one word. DO NOT give explanation."
    if with_sys:
        messages = [
            {"role": "system", "content": system},
        ]
    else:
        messages = [{"role": "user", "content": system}]
        messages.append({"role": "assistant", "content": "Sure, I can help you with that. Let's start.\n"})
    
    for i in range(shot_numbers):
        messages.append({"role": "user", "content": f"{prompt_list[i]['demo']}"})
        messages.append({"role": "assistant", "content": f"{prompt_list[i]['answer']}"})
    
    messages.append({"role": "user", "content": f"Sentence 1:{se1}. Sentence 2:{se2}."})
    messages.append({"role": "assistant", "content": f"The relationship between Sentence 1 and Sentence 2 is:"})
    return messages



def classify_context(df, model, tokenizer, stopping_criteria, shot_number, use_sys=True):
    """
    classify the relationship between two sentences using the model with simple prompt style
    
    """
    gts = []
    ans = []
    for i in tqdm(range(len(df))):
        Essay = df.loc[i, 'Essay']
        for j in range(len(df.loc[i,"Relations"])):
            se1 = df.EDU[i][df.Relations[i][j][0]]
            se2 = df.EDU[i][df.Relations[i][j][1]]
            ground_truth = df.Relations[i][j][2]
            message = format_prompt_context(Essay,se1,se2, shot_numbers=shot_number, with_sys=use_sys)
            input_ids = tokenizer.apply_chat_template(
                message,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(model.device)

            outputs = model.generate(
                input_ids,
                max_new_tokens=50,
                stopping_criteria=stopping_criteria,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )

            response = outputs[0][input_ids.shape[-1]:]
            response = tokenizer.decode(response, skip_special_tokens=True)
            answer = extract_ans_sa(response)
            gts.append(ground_truth)
            ans.append(answer)
            print(f"Ground Truth: {ground_truth}, Prediction: {answer} from {response}")
    return gts, ans

def classify_simple(df, model, tokenizer, stopping_criteria, shot_number, use_sys=True):
    """
    classify the relationship between two sentences using the model with simple prompt style
    
    """
    gts = []
    ans = []
    for i in tqdm(range(len(df))):
        Essay = df.loc[i, 'Essay']
        for j in range(len(df.loc[i,"Relations"])):
            se1 = df.EDU[i][df.Relations[i][j][0]]
            se2 = df.EDU[i][df.Relations[i][j][1]]
            ground_truth = df.Relations[i][j][2]
            message = format_prompt_simple(Essay,se1,se2, shot_numbers=shot_number, with_sys=use_sys)
            input_ids = tokenizer.apply_chat_template(
                message,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(model.device)

            outputs = model.generate(
                input_ids,
                max_new_tokens=50,
                stopping_criteria=stopping_criteria,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )

            response = outputs[0][input_ids.shape[-1]:]
            response = tokenizer.decode(response, skip_special_tokens=True)
            answer = extract_ans_sa(response)
            gts.append(ground_truth)
            ans.append(answer)
            print(f"Ground Truth: {ground_truth}, Prediction: {answer} from {response}")
    return gts, ans



def main():
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    if args.gen_seed:
        set_random_seed(args.gen_seed)
    shot_numbers = args.shot_num
    shot_numbers = [i for i in range(shot_numbers+1)]

    # prepare model
    model_id = args.model_name
    quantization_config = BitsAndBytesConfig(
            load_in_4bit=True
            )
    
    tokenizer = AutoTokenizer.from_pretrained(model_id,token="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")
    model = AutoModelForCausalLM.from_pretrained(model_id,
                                                device_map="auto",
                                                use_cache=False,
                                                quantization_config=quantization_config,
                                                token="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"
                                                )
    stop_words = ["\n\n", "\n"]
    stop_words_ids = [tokenizer(stop_word, add_special_tokens=False, return_tensors='pt')['input_ids'].squeeze() for stop_word in stop_words]
    stop_words_ids.append(torch.tensor(tokenizer.eos_token_id))
    stop_words_ids.append(torch.tensor(tokenizer.convert_tokens_to_ids("<|eot_id|>")))
    
    print("stop_word_ids: ",stop_words_ids)
    stopping_criteria = StoppingCriteriaList([StoppingCriteriaarg(stops=stop_words_ids)])

    if "llama" in model_id.lower():
        use_sys=True
    elif "mistral" in model_id.lower():
        use_sys=False

    # prepare dataset:
    df =pd.read_json(os.path.join(root_dir,f'data/{args.dataset_name}'))
    #df_pool = df[:12]
    #df = df[12:]
    #df = df.reset_index(drop=True)
    if "MT" in args.dataset_name:
        df["Relations"]=df["Relations"].apply(map_relation)
        df["Essay"]=df["EDU"].apply(map_essay)

    res = {}

    for shot in shot_numbers:
        print(f"---------------------running with {shot} shots---------------------")
        if args.prompt_style == "context":
            gts, ans = classify_context(df, model, tokenizer, stopping_criteria, shot, use_sys=use_sys)
        else:
            gts, ans = classify_simple(df, model, tokenizer, stopping_criteria, shot, use_sys=use_sys)
        # create a dataframe with the predictions and the ground truth:
        all_labels = {"predictions": ans, "ground_truth": gts}
        res[str(shot)] = all_labels

    # saving results
    #df_labels.to_csv(os.path.join(root_dir,f'results/{args.output_name}.csv'), index=False)
    with open(os.path.join(root_dir,f'results/{args.output_name}.json'), 'w') as f:
        json.dump(res, f)


    

if __name__ == "__main__":
        main()
