#!/bin/bash

#SBATCH -A meinel-mlai
#SBATCH -n 1
#SBATCH --time=2-00
#SBATCH -p sorcery
#SBATCH --gres gpu:1
#SBATCH --constraint="GPU_SKU:A100"

mkdir -p /scratch/weixing.wang
export HF_HOME=/scratch/weixing.wang

cd /hpi/fs00/home/weixing.wang/projects/OpenArgMinLLM/src
eval "$(conda shell.bash hook)"
conda activate openarg



python3 -m classifier --model_name=mistralai/Mistral-7B-v0.1 --output_name=mistral_ds1_0-12 --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --model_name=mistralai/Mistral-7B-v0.1 --output_name=mistral_ds2_0-12 --dataset_name=dfMTv2-PC.json --shot_num=12

python3 -m classifier --model_name=NousResearch/Llama-2-7b-hf --output_name=llama2_ds1_0-12 --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --model_name=NousResearch/Llama-2-7b-hf --output_name=llama2_ds2_0-12 --dataset_name=dfMTv2-PC.json --shot_num=12

python3 -m classifier --model_name=mistralai/Mixtral-8x7B-v0.1 --output_name=mixtral_ds1_0-12 --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --model_name=mistralai/Mixtral-8x7B-v0.1 --output_name=mixrtral_ds2_0-12 --dataset_name=dfMTv2-PC.json --shot_num=12
