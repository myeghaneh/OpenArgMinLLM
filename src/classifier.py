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
from langchain_openai import ChatOpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.prompts import PromptTemplate
from langchain import LLMChain, HuggingFaceHub
from transformers import BitsAndBytesConfig, AutoTokenizer, AutoModelForCausalLM, pipeline, AutoModelForSeq2SeqLM, StoppingCriteria, StoppingCriteriaList, HfArgumentParser
from langchain_community.llms import HuggingFaceEndpoint, GPT4All, ollama, HuggingFacePipeline, OpenAI, cohere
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

login(token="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")
work_dir = os.getcwd()
root_dir = os.path.dirname(work_dir)
with open(os.path.join(root_dir,'data/prompt.yaml'), 'r') as file:
    Prompt = yaml.safe_load(file)

demo_list = [Prompt["p1"], Prompt["p2"], Prompt["p3"], Prompt["p4"], Prompt["p5"], Prompt["p6"], Prompt["p7"], Prompt["p8"], Prompt["p9"], Prompt["p10"], Prompt["p11"], Prompt["p12"]]

# Define and parse arguments.
@dataclass
class ScriptArguments:

    model_name: Optional[str] = field(default="mistralai/Mistral-7B-v0.1", metadata={"help": "the model name"})
    output_name: Optional[str] = field(default="argmin", metadata={"help": "the output directory"})
    dataset_name: Optional[str] = field(
        default="dfMT_PC.json", metadata={"help": "the dataset name"}
    )
    shot_num: Optional[int] = field(default=int, metadata={"help": "the number of shots. Could be 0-12"})
    prompt_style: Optional[str] = field(default="simple", metadata={"help": "the prompt style. Can be simple or context"})
    gen_seed: Optional[int] = field(default=42, metadata={"help": "the seed for generation"})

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
    

def to_class(text):
    to_class = {"Major Claim":1, "Claim":1, "Premise":0}
    return to_class.get(text,text)


def extract_answer(response,true_label, use_PE=False):
    if not use_PE:
        find = re.findall(r'<(\d+)>', response)
        if len(find) != 1:
            pred = -1
        else:
            pred = int(find[0])
        print("output:",response, "predicted:", pred, "gt:", true_label)
    else:
        find_res = re.findall(r'<(\d+)>', response)
        pred = [int(i) for i in find_res]
        pred = list(set(pred))
        print("output:",response, "predicted:", pred, "gt:", true_label)
    return pred, true_label

def format_prompt(shot_num):
    """
    format the input prompt for the model based on the numebr of shots
    
    #NOTE: input variables are hard coded for now
    #TODO: make the input variables dynamic

    Input: shot_num
    Output: prompt
    """
    prompt_temp = ""
    if shot_num > 0:
        prompt_temp += "Consdiering these examples:\n"
        for i in range(shot_num):
            prompt_temp += f"Example:{demo_list[i]['text']}\nCategory:{demo_list[i]['annotations']}\n\n"
        
    prompt_temp += "Example:{text}\nCategory:" 

    prompt = PromptTemplate(template=prompt_temp, input_variables=["text"])
    return prompt

def format_prompt2(shot_num):
    """
    format the input prompt for the model based on the numebr of shots
    
    #NOTE: input variables are hard coded for now
    #TODO: make the input variables dynamic

    Input: shot_num
    Output: prompt
    """
    prompt_temp = "You are given a paragraph with indexs. Each sub-text is either the claim or premise. Your task is to find the claim in the paragraph. Provide the index of the claim in the text with < >. There is only one correct index."
    if shot_num > 0:
        prompt_temp += "Consider the following examples:\n"
        for i in range(shot_num):
            prompt_temp += f"Paragraph:{demo_list[i]['text']}\nThe answer is:{demo_list[i]['label']}\n\n"
        
    prompt_temp += "Paragraph:{text}\nThe answer is:" 

    prompt = PromptTemplate(template=prompt_temp, input_variables=["text"])
    return prompt

def format_prompt_llama3(shot_num, demo_list, query,with_sys=True, use_PE = False):
    """
    format the input prompt for llama3 instruct based on the numebr of shots
    
    #NOTE: Mistral family models do not support system prompts, so we have a workaround for that by adding a round of conversation in the beginning.
    """
    if not use_PE:
        system = "You are an expert in linguistics and you are very good at argumentation mining. Now you are given a paragraph with indexs. Each sub-text is either the claim or premise. Your task is to find the claim in the paragraph. Provide the index of the claim in the text with < >. There is only one correct index."
    else:
        system = "You are an expert in linguistics and you are very good at argumentation mining. Now you are given a paragraph with indexs. Each sub-text is either the claim or premise. Your task is to find every sub-text of class 'Claim'. Provide the indexs of the claim sub-text with < >. There can be multiple claims. DO NOT provide indexs of premise class. Seperate each correct index with a comma."
    if with_sys:
        messages = [
            {"role": "system", "content": system},
        ]
    else:
        messages = [{"role": "user", "content": system}]
        messages.append({"role": "assistant", "content": "Sure, I can help you with that. Let's start.\n"})
    for i in range(shot_num):
        messages.append({"role": "user", "content": f"Paragraph:{demo_list[i]['text']}"})
        messages.append({"role": "assistant", "content": f"The answer is:{demo_list[i]['label']}\n\n"})
    messages.append({"role": "user", "content": f"Paragraph:{query}"})
    #messages.append({"role": "assistant", "content": f"The answer is:"})
    return messages

def prepare_demo(df,idx):
    """
    prepare the demo for in context learning
    """
    text_list=df.EDU[idx]
    label_list=df.Label[idx]
    # generate random index:
    i = random.randint(0, len(label_list)-1)
    text = text_list[i]
    label = label_list[i]
    context = ' '.join(text_list)
    return text, label, context

def format_prompt_context(shot_num, query_text,query_context,df_pool,with_sys=True):
    """
    format the input prompt for llama3 instruct based on the numebr of shots
    
    """
    system = "You are an expert in linguistics and you are very good at argumentation Mining. Now you are given a sentence and a paragraph containing this sentence as a reference. Your task is to classify the sentence as either a claim or a premise according to the paragraph. Answer with <0> for premise and <1> for claim. There is only one claim in the paragraph."
    if with_sys:
        messages = [
            {"role": "system", "content": system},
        ]
    else:
        messages = [{"role": "user", "content": system}]
        messages.append({"role": "assistant", "content": "Sure, I can help you with that. Let's start.\n"})
    for i in range(shot_num):
        text, label, context = prepare_demo(df_pool,i)
        messages.append({"role": "user", "content": f"Please classify the sentence:{text} as either <1> for claim or <0> for premise in the given context: {context}\n"})
        messages.append({"role": "assistant", "content": f"The answer is:<{label}>\n\n"})
    messages.append({"role": "user", "content": f"Please classify the sentence:{query_text} as either <1> for claim or <0> for premise in the given context: {query_context}\n"})
    return messages

def format_data(data):
    """
    format the input data to fit the prompting templates: <1>xxxx <2>xxxx ...
    """
    txt = ""
    for i in range(len(data)):
        txt+= f"<{i+1}>" + data[i]
    return txt

def classify_simple(df, shot_num, demo_list, model, tokenizer, stopping_criteria, with_sys=True,use_PE=False,gen_seed=42):
    """
    classify the data using the simple prompt
    """
    
    ans = []
    gts = []
    for q in range(len(df)):
        if not use_PE:
            query = format_data(df.EDU[q])
            labels = df.Label[q]#.strip('][').split(', ')
            for i, val in enumerate(labels):
                if int(val) == 1:
                    gt = i+1
                    break
        else:
            query = format_data(df.EDU[q])
            gt = df.Label[q]
            gt = [to_class(i) for i in gt] # covnert ["Claim","Major Claim", "Premise"] to [1,1,0]

            
        # prepare input data:
        
        messages = format_prompt_llama3(shot_num, demo_list, query, with_sys=with_sys,use_PE=use_PE)
        input_ids = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(model.device)

        #print(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))

        outputs = model.generate(
            input_ids,
            max_new_tokens=256,
            stopping_criteria=stopping_criteria,
            do_sample=True,
            temperature=0.75,
            top_p=0.9,
        )
        response = outputs[0][input_ids.shape[-1]:]
        response = tokenizer.decode(response, skip_special_tokens=True)

        pred,gt = extract_answer(response,gt,use_PE=use_PE)
        ans.append(pred)
        gts.append(gt)
    return gts, ans

def classify_context(df,df_pool, shot_num, demo_list, model, tokenizer, stopping_criteria, with_sys=True, use_PE=False,gen_seed=42):
    """
    classify the data using the context prompt
    """
    ans = []
    gts = []
    for q in range(len(df)):
        
        if not use_PE:
            query_context = ". ".join(df.EDU[q])
            labels = df.Label[q]#.strip('][').split(', ')
            for label in labels:
                gts.append(label)
        else:
            query_context = df.Essay[q]
            labels = df.Label[q]
            labels = [to_class(i) for i in labels] # covnert ["Claim","Major Claim", "Premise"] to [1,1,0]
            for label in labels:
                gts.append(label)
        
        for j in range(len(labels)):
            query_text = df.EDU[q][j]
            messages = format_prompt_context(shot_num, query_text, query_context, df_pool, with_sys=with_sys)
            input_ids = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(model.device)

            #print(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))

            outputs = model.generate(
                input_ids,
                max_new_tokens=256,
                stopping_criteria=stopping_criteria,
                do_sample=True,
                temperature=0.75,
                top_p=0.9
                
            )
            response = outputs[0][input_ids.shape[-1]:]
            response = tokenizer.decode(response, skip_special_tokens=True)

            find = re.findall(r'<(\d+)>', response)
            if len(find) != 1:
                pred = -1
            else:
                pred = int(find[0])
            print("output:",response, "predicted:", pred, "gt:", labels[j])
            ans.append(pred)
    
    print("accuracy:", accuracy_score(gts, ans))
    return gts, ans

def main():
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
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
    df_pool = df[:12]
    df = df[12:]
    df = df.reset_index(drop=True)
    res = {}
    if args.dataset_name == "dfPE_PC.json":
        use_PE = True
        print("----------using PE dataset------------")
    else:
        use_PE = False

    for shot_num in shot_numbers:
        print(f"---------------------running with {shot_num} shots---------------------")
        
        if args.prompt_style == "simple":
            gts, ans = classify_simple(df, shot_num, demo_list, model, tokenizer, stopping_criteria, with_sys=use_sys,use_PE=use_PE,gen_seed=args.gen_seed)
        elif args.prompt_style == "context":
            gts, ans = classify_context(df,df_pool, shot_num, demo_list, model, tokenizer, stopping_criteria, with_sys=use_sys,use_PE=use_PE,gen_seed=args.gen_seed)
        # create a dataframe with the predictions and the ground truth:
        all_labels = {"predictions": ans, "ground_truth": gts}
        res[str(shot_num)] = all_labels

    # saving results
    #df_labels.to_csv(os.path.join(root_dir,f'results/{args.output_name}.csv'), index=False)
    with open(os.path.join(root_dir,f'results/{args.output_name}.json'), 'w') as f:
        json.dump(res, f)


    

if __name__ == "__main__":
        main()
