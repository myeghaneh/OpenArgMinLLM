#!/bin/bash

#SBATCH -A meinel-mlai
#SBATCH -n 1
#SBATCH --time=3-00
#SBATCH -p sorcery
#SBATCH --gres gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=10000
#SBATCH --constraint="GPU_SKU:A100"

mkdir -p /scratch/weixing.wang
export HF_HOME=/scratch/weixing.wang

cd /hpi/fs00/home/weixing.wang/projects/OpenArgMinLLM/src
eval "$(conda shell.bash hook)"
conda activate openarg


echo "Start"
#python3 -m classifier --prompt_style=simple --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_pe_0-6_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_ds2_0-12_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC.json --shot_num=6
#python3 -m sa_classify --prompt_style=simple --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_mt2_sa_8shot_simple_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6

#python3 -m classifier --prompt_style=simple --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_pe_0-6_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_ds2_0-12_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC.json --shot_num=12
#python3 -m sa_classify --prompt_style=simple --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_mt2_sa_8shot_simple_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=context --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6

#python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_pe_0-6_context_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_ds2_0-12_context_33 --gen_seed=33 --dataset_name=dfMTv2-PC.json --shot_num=8
#python3 -m sa_classify --prompt_style=simple --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_mt2_sa_8shot_simple_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
python3 -m st_classify --prompt_style=simple --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_pe_st_6shot_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6

#python3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_pe_0-6_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#dpython3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_ds2_0-12_context_33 --gen_seed=33 --dataset_name=dfMTv2-PC.json --shot_num=8
#python3 -m sa_classify --prompt_style=simple --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_mt2_sa_8shot_simple_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6


#python3 -m classifier --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_instruct_pe_0-6_context --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_chat_pe_0-6_context --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_instruct_pe_0-6_context --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_instruct_pe_0-6_context --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixrtral_instruct_ds2_0-12_context --dataset_name=dfMTv2-PC.json --shot_num=12


#python3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_instruct_ds2_0-12_context --dataset_name=dfMTv2-PC.json --shot_num=12
