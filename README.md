# OpenArgMinLLM
Here is the code, pre-processed data and intermediate results of research with this title:

"GIVE ME AN ARGUMENT!
Analyzing the Reasoning Ability of Large
Language Models in Argumentation Mining"

on usage of open source foundational models to solve Argumetation Mining subtasks.
### DONE

- Data pre-procssing to get ADU
- Context aware prompt has been written
- The zeroshot results on  Llama 2, mistral, Mixtral, Phi has been done!
- The fewshots results (0-2-4-8-10-12) on Llama 2, mistral has been done!
- Eval code is there

### TODO

Should: 
- Get the results of Mixtral (0,2,4,8,10,12 shots)
- - Get the results of another open LLms with good argumentation asspects (0,2,4,8,10,12 shots)
- Add more corpra (Part 2 Microtext, Persuasive EssayPE,...)
- Have another prompt (e.g solve the whole task, on all pragraphs, first function, add lingu hints to prompt, e.g. change input format like BIO, AMR and so on)

Good to have:
- Solve other subtask of AM (attack, support...)
- Error analysis
