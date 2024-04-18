import pandas as pd
from pandas import DataFrame
from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig,TrainingArguments, DataCollatorWithPadding, HfArgumentParser
import json
import numpy as np
import os
import xml.etree.ElementTree as ET
from warnings import filterwarnings
import re
import yaml
import torch
filterwarnings('ignore')
#import spacy
#from spacy.lang.fa import Persian
#from __future__ import unicode_literals
from transformers import StoppingCriteria, StoppingCriteriaList
from langchain_openai import ChatOpenAI
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from langchain.prompts import PromptTemplate
from langchain import LLMChain
from langchain_community.llms import OpenAI, cohere
from langchain import HuggingFaceHub
from langchain.llms import HuggingFacePipeline, gpt4all
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, AutoModelForSeq2SeqLM
from langchain_community.llms import HuggingFaceEndpoint, GPT4All
#from gpt4all import GPT4All
from langchain_community.llms import ollama
import json 
from sklearn.metrics  import classification_report
from sklearn.metrics import precision_recall_fscore_support, f1_score, accuracy_score
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import ipywidgets as widgets
from IPython.display import display
from typing import Optional, List
from dataclasses import dataclass, field
work_dir = os.getcwd()
root_dir = os.path.dirname(work_dir)
with open(os.path.join(root_dir,'data/prompt.yaml'), 'r') as file:
    Prompt = yaml.safe_load(file)

demo_list = [Prompt["p1"], Prompt["p2"], Prompt["p3"], Prompt["p4"], Prompt["p5"], Prompt["p6"], Prompt["p7"], Prompt["p8"], Prompt["p9"], Prompt["p10"], Prompt["p11"], Prompt["p12"]]
template_10 =  """ Consdiering these examples:  
Example:[Yes, it's annoying and cumbersome to separate your rubbish properly all the time., Three different bin bags stink away in the kitchen and have to be sorted into different wheelie bins., But still Germany produces way too much rubbish, and too many resources are lost when what actually should be separated and recycled is burnt., We Berliners should take the chance and become pioneers in waste separation!]
Category: [0 Premise,0 Premise,0 Premise,0 Premise,1 Claim]

Example:[One can hardly move in Friedrichshain or Neukölln these days without permanently scanning the ground for dog dirt., And when bad luck does strike and you step into one of the many 'land mines' you have to painstakingly scrape the remains off your soles., Higher fines are therefore the right measure against negligent, lazy or simply thoughtless dog owners., Of course, first they'd actually need to be caught in the act by public order officers,, but once they have to dig into their pockets, their laziness will sure vanish!
Category: [0 Premise, 0 Premise, 1 Claim, 0 Premise, 0 Premise]

Example:[Health insurance companies should not cover treatment in complementary medicine, unless the promised effect and its medical benefit have been concretely proven., Yet this very proof is lacking in most cases., Patients do often report relief of their complaints after such treatments., But as long as it is unclear as to how this works, the funds should rather be spent on therapies where one knows with certainty.]
Category: [1 Claim, 0 Premise, 0 Premise, 0 Premise, 0 Premise]

Example:[Of course there are a number of programmes in public broadcasting that are not worth the licencing fee,, and others, such as “Musikantenstadl” and soap operas, are only interesting to certain audiences., Nevertheless, everybody should contribute to the funding of the public broadcasters in equal measure,, for we need general and independent media., After all we want to get our view of the world neither through the lens of the government nor through that of rich media entrepreneurs.]
Category: [0 Premise, 0 Premise, 1 Claim, 0 Premise, 0 Premise]

Example:[Intelligence services must urgently be regulated more tightly by parliament;, this should be clear to everyone after the disclosures of Edward Snowden., Granted, those concern primarily the British and American intelligence services,, but the German services evidently do collaborate with them closely., Their tools, data and expertise have been used to keep us under surveillance for a long time.]
Category: [1 Claim, 0 Premise, 0 Premise, 0 Premise, 0 Premise]

Example:[The death penalty is a legal means that as such is not practicable in Germany., For one thing, inviolable human dignity is anchored in our constitution,, and furthermore no one may have the right to adjudicate upon the death of another human being., Even if many people think that a murderer has already decided on the life or death of another person,, this is precisely the crime that we should not repay with the same.]
Category: [1 Claim, 0 Premise, 0 Premise, 0 Premise, 0 Premise]

Example:[Dog dirt on the pavement requires my complete, ground-focused attention on my way to work., This results in a lack of alertness in the road traffic comparable to a minor offense of the traffic regulations., That's why causing such obstacles must to be more urgently punished., Dog owners may think that dog dirt is only a harmless secretion of an animal like any other., Yet then they misjudge its impact on road traffic.]
Category: [0 Premise, 0 Premise, 1 Claim, 0 Premise, 0 Premise]

Example:[Of course it would be nice and simple if after a fun night out with a party acquaintance you could simply take the 'morning-after pill' and feel at ease., But it's not that simple., Perhaps a new life was already created that night., I would kill it without further thought., That's why a visit to the doctor and professional advice should remain mandatory.]
Category: [0 Premise, 0 Premise, 0 Premise, 0 Premise, 1 Claim]

Example:[Alternative treatments should be subsidized in the same way as conventional treatments,, since both methods can lead to the prevention, mitigation or cure of an illness., Besides it should be in the interest of the health insurers to recognize alternative medicine as treatment,, since there is a chance of recovery., It doesn't matter after all that those who administer the treatment don't have 'doctor status'.]
Category: [1 Claim, 0 Premise, 0 Premise, 0 Premise, 0 Premise]

Example:[For dog dirt left on the pavement dog owners should by all means pay a bit more., Indeed it's not the fault of the animals,, but once you step in it, their excrement seems to stick rather persistently to your soles.]
Category: [1 Claim, 0 Premise, 0 Premise]


For the following sentence: {adu} on this context: {context}, Choose one of the following predefined category:
0. Premise
1. Claim
Enter your choice (0 or 1 ): You will only respond with one single number from the predefined category. Do not include the word "Category". Do not provide any explanations or notes."""

# Define and parse arguments.
@dataclass
class ScriptArguments:

    model_name: Optional[str] = field(default="mistralai/Mistral-7B-v0.1", metadata={"help": "the model name"})
    output_name: Optional[str] = field(default="argmin", metadata={"help": "the output directory"})
    dataset_name: Optional[str] = field(
        default="dfMT_PC.json", metadata={"help": "the dataset name"}
    )
    shot_num: Optional[int] = field(default=1, metadata={"help": "the number of shots. Could be 0-12"})


class StoppingCriteriaarg(StoppingCriteria):

    def __init__(self, stops = []):
        super().__init__()
        self.stops = [stop.to("cuda") for stop in stops]

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        for seq in input_ids:
            for stop in self.stops:
                if len(seq) >= len(stop) and torch.all((stop == seq[-len(stop):])).item():
                    #print(stop, seq[-len(stop):])
                    return True
        return False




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
    prompt_temp = "You are given a paragraph with indexs. Each sub-text is either the claim or premise. Your task is to find the claim in the paragraph. Provide the index of the claim in the text with < >. There is only one right index."
    if shot_num > 0:
        prompt_temp += "Consider the following examples:\n"
        for i in range(shot_num):
            prompt_temp += f"Paragraph:{demo_list[i]['text']}\nThe answer is:{demo_list[i]['label']}\n\n"
        
    prompt_temp += "Paragraph:{text}\nThe answer is:" 

    prompt = PromptTemplate(template=prompt_temp, input_variables=["text"])
    return prompt

def format_data(data):
    """
    format the input data to fit the prompting templates: <1>xxxx <2>xxxx ...
    """
    txt = ""
    for i in range(len(data)):
        txt+= f"<{i+1}>" + data[i]
    return txt

def adu_classifer(model, df, seed, shot_num, num_predict =-1):        #model = ["mistral", "mixtral", "llama2", "Phi"]
    """
    This function takes in the model, the dataframe, the seed, the number of shots, and the number of predictions to make
    It returns the predicted labels and the true labels
    """
    seed_value = seed    
    np.random.seed(seed_value)
    ans = []
    gts = []
    import pdb
    #pdb.set_trace()
    for j in range(len(df)):
        
        text = format_data(df.EDU[j])
        labels = df.Label[j]#.strip('][').split(', ')
        for i, val in enumerate(labels):
            if int(val) == 1:
                gt = i+1
                break
        gts.append(gt)
        print("current example:", text)
        prompt = format_prompt2(shot_num)
        llm_chain = LLMChain ( prompt=prompt, llm = model, verbose=True)

        #llm_chain = prompt | model.bind(stop=["\n"])
        output = llm_chain.invoke({"text": text})
        output = output["text"]
        # use regex to extract a singel digit between "<" and ">" and convert to int, if not found return -1:
        find = re.findall(r'<(\d+)>', output)
        if find:
            pred = int(find[0])
        else:
            pred = -1
        ans.append(pred)
        print("output:",output, "predicted:", pred, "gt:", gt)

    return(ans, gts) 


def adu_classifer_moha(model, template, df, seed, num_predict =-1):        #model = ["mistral", "mixtral", "llama2"]
    seed_value = seed    
    np.random.seed(seed_value)
    all_label=[]
    for j in range(len(df)):
        label=[]
        sents  = df.EDU[j]
        context = ' '.join( df.EDU[j])
        for adu in sents:
            input = ["adu", "context"]
            prompt = PromptTemplate(template=template, input_variables=input)
            callbacks = [StreamingStdOutCallbackHandler()]
            llm_chain = LLMChain ( prompt=prompt, llm = model, verbose=True)
            c = llm_chain.run({"adu": adu, "context": context})
            label.append(c)
            print(label)
        all_label.append(label)
    return(all_label) 


def replace_with_numbers(lst):
    new_list = []
    for inner_list in lst:
        new_inner_list = []
        for item in inner_list:
            if re.match(r'^\s*0\.?', item) or 'Premise' in item:
                new_inner_list.append(0)  # If the element starts with '  1.' or contains 'Premise', append 0
            elif re.match(r'^\s*1\.?', item) or 'Claim' in item:
                new_inner_list.append(1)  # If the element starts with '  2.' or contains 'Claim', append 1
            else:
                new_inner_list.append(3)  # If neither '1.' nor '2.' is found, append 3
        new_list.append(new_inner_list)
    return new_list

def remove_extra_label(x):
    for i, lists in enumerate(x):
        for j, element in enumerate(lists):
            if element not in [0, 1]:
                x[i][j] = 0
    return x


def main():
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]

    # prepare model
    model_id = args.model_name

    
    tokenizer = AutoTokenizer.from_pretrained(model_id,token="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")
    model = AutoModelForCausalLM.from_pretrained(model_id,
                                                device_map="auto",
                                                use_cache=False,
                                                load_in_8bit=True,
                                                token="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"
                                                )
    stop_words = ["\n\n", "\n"]
    stop_words_ids = [tokenizer(stop_word, return_tensors='pt')['input_ids'].squeeze()[1:] for stop_word in stop_words]
    print("stop_word_ids: ",stop_words_ids)
    stopping_criteria = StoppingCriteriaList([StoppingCriteriaarg(stops=stop_words_ids)])
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_length=2048,
        stopping_criteria=stopping_criteria,
    )


    # prepare dataset:
    df =pd.read_json(os.path.join(root_dir,f'data/{args.dataset_name}'))
    df = df[12:]
    df = df.reset_index(drop=True)

    # run Langchain
    llm = HuggingFacePipeline(pipeline=pipe)
    predictions, ground_truth = adu_classifer(llm, df, 42, args.shot_num)

    #calculate the accuracy:
    print("accuracy:", accuracy_score(ground_truth, predictions))

    # create a dataframe with the predictions and the ground truth:
    all_labels = {"predictions": predictions, "ground_truth": ground_truth}
    df_labels = pd.DataFrame(all_labels)

    # saving results
    df_labels.to_csv(os.path.join(root_dir,f'results/{args.output_name}.csv'), index=False)
    
    """

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id,
                                                device_map="auto",
                                                use_cache=False,
                                                load_in_4bit=True
                                                )
    stop_words = ["\n\n", "\n"]
    stop_words_ids = [tokenizer(stop_word, return_tensors='pt')['input_ids'].squeeze()[2:] for stop_word in stop_words]
    stopping_criteria = StoppingCriteriaList([StoppingCriteriaarg(stops=stop_words_ids)])
    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_length=2048,
        #stopping_criteria=stopping_criteria
    )
    llm = HuggingFacePipeline(pipeline=pipe)


    # prepare dataset:
    df =pd.read_json(os.path.join(root_dir,f'data/{args.dataset_name}'))
    df = df[12:]
    df = df.reset_index(drop=True)

    # prepare model
    
    shot_num = args.shot_num
    template = template_10
    res = adu_classifer_moha(llm, template, df, 43 )
    res_path = os.path.join(root_dir,f'results/{args.output_name}')
    with open(res_path, "w") as fp:      #temp03
     json.dump(res , fp)

    # calculate the accuracy:
    ParaY= (df.Label.tolist())
    transformed_res = replace_with_numbers(res)
    transformed_res_W = remove_extra_label(transformed_res)
    accuracy_res = accuracy_score(np.concatenate(ParaY), np.concatenate(transformed_res_W) )
    f1_macro__mixtral_0shot = f1_score(np.concatenate(ParaY), np.concatenate(transformed_res_W), average="macro" )

    print("accuracy:", accuracy_res)
    print("f1_macro:", f1_macro__mixtral_0shot)
    """

if __name__ == "__main__":
        main()
