#!/bin/bash
task="clutrr"
seed=42
num_epoch=10

run_clutrr() {
    local gpu=$1 model=$2 lr=$3 l1=$4 topk=$5 batch=$6
    echo "$model"
    CUDA_VISIBLE_DEVICES=$gpu python Memory_Activation.py \
        --task $task \
        --base_model_name "$model" \
        --apply_chat_template False \
        --lr "$lr" \
        --train_batch "$batch" \
        --eval_batch 16 \
        --topk_layers "$topk" \
        --num_epoch $num_epoch \
        --run_mode train \
        --output_file_name "./results/${task}/${model}/lr${lr}_l1lam${l1}_epo${num_epoch}_seed${seed}" \
        --l1_lambda "$l1" \
        --train_size 300 \
        --seed $seed
}

run_clutrr 1 "llama2_7B" 5e-3 2e-3 4 4
#run_clutrr 1 "llama2_13B" 1e-3 4e-4 7 4
#run_clutrr 1 "llama2_chat_13B" 1e-3 4e-4 11 4
#run_clutrr 1 "llama2_chat_7B" 5e-3 2e-3 8 4
#run_clutrr 1 "gemma_7b" 5e-3 0 6 2
#run_clutrr 6 "mistral_inst_7B_v0.3" 5e-3 5e-4 5 4