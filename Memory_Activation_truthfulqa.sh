#!/bin/bash
task="truthfulqa"
seed=42

run_tqa() {
    local gpu=$1 model=$2 lr=$3 l1=$4 topk=$5
    echo "$model"
    for fold in 0 1; do
        CUDA_VISIBLE_DEVICES=$gpu python Memory_Activation.py \
            --task $task \
            --base_model_name "$model" \
            --apply_chat_template False \
            --lr "$lr" \
            --train_batch 8 \
            --eval_batch 32 \
            --topk_layers "$topk" \
            --fold_num $fold \
            --num_epoch 10 \
            --run_mode train \
            --l1_lambda "$l1" \
            --seed $seed
    done
}

# Active experiment: llama2_7B
run_tqa 1 "llama2_7B" 5e-3 2e-4 6

# run_tqa 1 "llama2_chat_7B" 5e-3 2e-4 8
# run_tqa 1 "llama2_13B" 1e-3 0 11
# run_tqa 2 "llama2_chat_13B" 1e-3 0 11
# run_tqa 1 "llama3_8B_Inst" 5e-3 2e-4 8
# run_tqa 1 "gemma_7b" 5e-3 2e-4 10
# run_tqa 1 "mistral_inst_7B_v0.3" 5e-3 2e-4 9
# run_tqa 1 "mistral_inst_7B_v0.2" 5e-3 2e-4 9