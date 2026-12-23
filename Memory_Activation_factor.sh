#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

task="factor"
factor_task="expert"
seed=42
num_epoch=10

run_factor() {
    local model=$1 topk=$2 train_bs=$3 eval_bs=$4
    local lr=5e-4
    local l1=0
    if [[ ! -s "layer_ranking/${model}_${task}_${factor_task}.npy" ]]; then
        python Attention_Guided.py --base_model_name "$model" --task "$task" --factor_task "$factor_task" \
            --seed "$seed" --get_activates True --is_plot False
    fi
    python Memory_Activation.py \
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

run_factor "llama2_7B" 2 4 32
#run_factor "llama2_chat_7B" 7 4 32
#run_factor "llama2_13B" 3 1 16
#run_factor "llama2_chat_13B" 1 1 16
#run_factor "llama3_8B" 4 2 32
#run_factor "gemma_7b" 9 1 4
#run_factor "mistral_inst_7B_v0.3" 1 4 32
