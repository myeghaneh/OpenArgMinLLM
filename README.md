# OpenArgMinLLM
Here is the code, pre-processed data of the project:

**Assessing Open-Weight Large Language Models on Argumentation Mining Subtasks**

## Abstract
We explore the capability of four open-weight large language models (LLMs) in argumenta- tion mining (AM). We conduct experiments on three different corpora; persuasive essays (PE), argumentative microtexts (AMT) Part 1 and Part 2, based on two argumentation mining subtasks: (i) argument component type classi- fication (ACTC), and (ii) argumentative rela- tion classification (ARC). This work aims to assess the argumentation capability of open- weight LLMs, including Mistral 7B, Mixtral 8x7B, LLaMA2 7B and LLaMA3 8B in both, zero-shot and few-shot scenarios. Our results demonstrate that open-weight LLMs can effec- tively tackle argumentation mining subtasks, with context-aware prompting improving re- lation classification performance, though the models’ effectiveness varies across different argumentation patterns and corpus types, sug- gesting potential for specialized adaptation in future argumentation systems. Our analysis advances the assessment of computational ar- gumentation capabilities in open-weight LLMs and provides a foundation for future research.


## Usage

- Clone the repository

- Create conda environment from the provided environment.yml:
```bash
conda env create -f environment.yml
```

- Activate the environment:
```bash
conda activate openarg
```

- Run classification:

```bash
python3 -m classifier --prompt_style=simple --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_pe_0-8_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6 # run ACTC task using PE dataset with 0-6 demonstrations
python3 -m st_classify --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6 # run ARC task using PE dataset with 0-6 demonstrations

```


## Citation

If you use this paper or code, please cite:

Mohammad Yeghaneh Abkenar, Weixing Wang, Hendrik Graupner, and Manfred Stede. 2025. [Assessing Open-Weight Large Language Models on Argumentation Mining Subtasks](https://aclanthology.org/2025.swisstext-1.2/). In *Proceedings of the 10th edition of the Swiss Text Analytics Conference*, pages 11–24, Winterthur, Switzerland. Association for Computational Linguistics.

```bibtex
@inproceedings{yeghaneh-abkenar-etal-2025-assessing,
  title     = {Assessing Open-Weight Large Language Models on Argumentation Mining Subtasks},
  author    = {Yeghaneh Abkenar, Mohammad and Wang, Weixing and Graupner, Hendrik and Stede, Manfred},
  booktitle = {Proceedings of the 10th edition of the Swiss Text Analytics Conference},
  year      = {2025},
  pages     = {11--24},
  address   = {Winterthur, Switzerland},
  publisher = {Association for Computational Linguistics},
  url       = {https://aclanthology.org/2025.swisstext-1.2/}
}
```
