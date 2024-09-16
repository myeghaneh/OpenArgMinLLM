#!/bin/sh

#SBATCH --partition=alpha
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --time=3-00
#SBATCH --exclude=i8024,i8027,i8008,i8009,i8030,i8017,i8011
#SBATCH -N 1

cd /data/horse/ws/wewa245g-openarg/OpenArgMinLLM/src

#export WANDB_API_KEY=efab507f5371b2d33bf204f5ff02886fd88f4dcd

echo "Run on:"
echo $(hostname)

module purge
module load release/23.04 GCCcore/11.2.0 Python/3.9.6

source ../../bin/activate

echo "Start Python Script"

#python3 -m classifier --prompt_style=simple --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_pe_0-6_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_ds2_0-12_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC.json --shot_num=6
#python3 -m sa_classify --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_mt2_sa_8shot_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6

#python3 -m classifier --prompt_style=simple --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_pe_0-6_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_ds2_0-12_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC.json --shot_num=12
#python3 -m sa_classify --prompt_style=context --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_mt2_sa_8shot_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=context --model_name=meta-llama/Llama-2-7b-chat-hf --output_name=llama2_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6

#python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_pe_0-6_context_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_ds2_0-12_context_33 --gen_seed=33 --dataset_name=dfMTv2-PC.json --shot_num=8
#python3 -m sa_classify --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_mt2_sa_8shot_context_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=simple --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_pe_st_6shot_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6

#python3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_pe_0-6_33 --gen_seed=33 --dataset_name=dfPE_PC.json --shot_num=6
#python3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_ds2_0-12_context_33 --gen_seed=33 --dataset_name=dfMTv2-PC.json --shot_num=8
python3 -m sa_classify --prompt_style=simple --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_mt2_sa_8shot_55 --gen_seed=55 --dataset_name=dfMTv2-PC-SA.json --shot_num=8
#python3 -m st_classify --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_pe_st_6shot_context_42 --gen_seed=42 --dataset_name=dfPE_PC_SA_ST.json --shot_num=6



