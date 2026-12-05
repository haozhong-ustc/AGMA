#!/bin/bash
task="factor"
factor_task="expert"
seed=42
num_epoch=10

run_factor() {
    local gpu=$1 model=$2 topk=$3 train_bs=$4 eval_bs=$5
    local lr=5e-4
    local l1=0
    echo "$model"
    CUDA_VISIBLE_DEVICES=$gpu python Memory_Activation.py \
        --task $task \
        --factor_task $factor_task \
        --base_model_name "$model" \
        --apply_chat_template False \
        --lr $lr \
        --train_batch "$train_bs" \
        --eval_batch "$eval_bs" \
        --topk_layers "$topk" \
        --num_epoch $num_epoch \
        --run_mode train \
        --output_file_name "./results/${task}/${model}/lr${lr}_l1lam${l1}_epo${num_epoch}_seed${seed}" \
        --l1_lambda $l1 \
        --seed $seed
}

run_factor 1 "llama2_7B" 2 4 32
#run_factor 1 "llama2_chat_7B" 7 4 32
#run_factor 1 "llama2_13B" 3 1 16
#run_factor 1 "llama2_chat_13B" 1 1 16
#run_factor 1 "llama3_8B" 4 2 32
#run_factor 5 "gemma_7b" 9 1 4
#run_factor 1 "mistral_inst_7B_v0.3" 1 4 32