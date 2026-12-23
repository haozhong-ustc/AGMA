#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

task="mquake"
seed=42
num_epoch=10

run_mquake() {
    local model=$1 lr=$2 l1=$3 topk=$4 train_bs=$5 eval_bs=$6
    if [[ ! -s "layer_ranking/${model}_${task}.npy" ]]; then
        python Attention_Guided.py --base_model_name "$model" --task "$task" \
            --seed "$seed" --get_activates True --is_plot False
    fi
    python Memory_Activation.py \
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

run_mquake "llama2_7B" 5e-3 4e-4 4 8 32
#run_mquake "gemma_7b" 5e-3 2e-4 5 8 32
#run_mquake "llama2_chat_7B" 5e-3 4e-4 10 8 32
#run_mquake "llama2_13B" 1e-3 4e-4 7 8 32
#run_mquake "llama2_chat_13B" 1e-3 4e-4 9 8 32
#run_mquake "mistral_inst_7B_v0.3" 5e-4 0 9 4 16
