import pandas as pd
from pandas import DataFrame
import json
import numpy as np
import os
import xml.etree.ElementTree as ET
from warnings import filterwarnings
import re
filterwarnings('ignore')
#import spacy
#from spacy.lang.fa import Persian
from __future__ import unicode_literals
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


def adu_classifer(model, template, temperature, df, seed, num_predict =-1):        #model = ["mistral", "mixtral", "llama2", "Phi"]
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
            llm= ollama.Ollama(model=model, temperature=temperature)
            llm_chain = LLMChain ( prompt=prompt, llm = llm, verbose=True)
            c = llm_chain.run({"adu": adu, "context": context})
            label.append(c)
            print(label)
        all_label.append(label)
    return(all_label) 