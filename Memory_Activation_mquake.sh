#!/bin/bash
task="mquake"
seed=42
num_epoch=10

run_mquake() {
    local gpu=$1 model=$2 lr=$3 l1=$4 topk=$5 train_bs=$6 eval_bs=$7
    echo "$model"
    CUDA_VISIBLE_DEVICES=$gpu python Memory_Activation.py \
        --task $task \
        --base_model_name "$model" \
        --apply_chat_template False \
        --lr "$lr" \
        --train_batch "$train_bs" \
        --eval_batch "$eval_bs" \
        --topk_layers "$topk" \
        --num_epoch $num_epoch \
        --run_mode train \
        --output_file_name "./results/${task}/${model}/lr${lr}_l1lam${l1}_epo${num_epoch}_seed${seed}" \
        --l1_lambda "$l1" \
        --seed $seed
}

run_mquake 7 "llama2_7B" 5e-3 4e-4 4 8 32
#run_mquake 7 "gemma_7b" 5e-3 2e-4 5 8 32
#run_mquake 7 "llama2_chat_7B" 5e-3 4e-4 10 8 32
#run_mquake 7 "llama2_13B" 1e-3 4e-4 7 8 32
#run_mquake 7 "llama2_chat_13B" 1e-3 4e-4 9 8 32
#run_mquake 7 "mistral_inst_7B_v0.3" 5e-4 0 9 4 16