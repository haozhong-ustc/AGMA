#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

task="truthfulqa"
seed=42

run_tqa() {
    local model=$1 lr=$2 l1=$3 topk=$4
    echo "$model"
    for fold in 0 1; do
        python Memory_Activation.py \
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
run_tqa "llama2_7B" 5e-3 2e-4 6

# run_tqa "llama2_chat_7B" 5e-3 2e-4 8
# run_tqa "llama2_13B" 1e-3 0 11
# run_tqa "llama2_chat_13B" 1e-3 0 11
# run_tqa "llama3_8B_Inst" 5e-3 2e-4 5
# run_tqa "gemma_7b" 5e-3 2e-4 10
# run_tqa "mistral_inst_7B_v0.3" 5e-3 2e-4 9
# run_tqa "mistral_inst_7B_v0.2" 5e-3 2e-4 9
