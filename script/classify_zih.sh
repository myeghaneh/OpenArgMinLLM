#!/bin/sh

#SBATCH --partition=alpha
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=10000
#SBATCH --time=3-00
#SBATCH --exclude=i8024,i8027,i8008,i8009,i8030,i8017

cd /beegfs/ws/0/wewa245g-openarg/OpenArgMinLLM/src

export WANDB_API_KEY=efab507f5371b2d33bf204f5ff02886fd88f4dcd

echo "Run on:"
echo $(hostname)

module purge
module load GCCcore/11.2.0 Python/3.9.6

source ../../env/bin/activate

echo "Start Python Script"

#python3 -m classifier --prompt_style=context  --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_instruct_ds1_0-12_context --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --prompt_style=context --model_name=meta-llama/Meta-Llama-3-8B-Instruct --output_name=llama3_instruct_ds2_0-12_context --dataset_name=dfMTv2-PC.json --shot_num=12

python3 -m classifier --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_instruct_ds1_0-12_context --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --prompt_style=context --model_name=mistralai/Mistral-7B-Instruct-v0.2 --output_name=mistral_instruct_ds2_0-12_context --dataset_name=dfMTv2-PC.json --shot_num=12

python3 -m classifier --prompt_style=context --model_name=NousResearch/Llama-2-7b-chat-hf --output_name=llama2_chat_ds1_0-12_context --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --prompt_style=context --model_name=NousResearch/Llama-2-7b-chat-hf --output_name=llama2_chat_ds2_0-12_context --dataset_name=dfMTv2-PC.json --shot_num=12

python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixtral_instruct_ds1_0-12_context --dataset_name=dfMT_PC.json --shot_num=12
python3 -m classifier --prompt_style=context --model_name=mistralai/Mixtral-8x7B-Instruct-v0.1 --output_name=mixrtral_instruct_ds2_0-12_context --dataset_name=dfMTv2-PC.json --shot_num=12
