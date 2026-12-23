#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

task="clutrr"
seed=42
num_epoch=10

run_clutrr() {
    local model=$1 lr=$2 l1=$3 topk=$4 batch=$5
    if [[ ! -s "layer_ranking/${model}_${task}.npy" ]]; then
        python Attention_Guided.py --base_model_name "$model" --task "$task" \
            --seed "$seed" --get_activates True --is_plot False
    fi
    python Memory_Activation.py \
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

run_clutrr "llama2_7B" 5e-3 2e-3 4 4
#run_clutrr "llama2_13B" 1e-3 4e-4 7 4
#run_clutrr "llama2_chat_13B" 1e-3 4e-4 11 4
#run_clutrr "llama2_chat_7B" 5e-3 2e-3 8 4
#run_clutrr "gemma_7b" 5e-3 0 6 2
#run_clutrr "mistral_inst_7B_v0.3" 5e-3 5e-4 5 4
