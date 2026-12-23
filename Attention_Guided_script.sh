#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

model_list=(
    "llama2_7B"
#    "llama2_chat_7B"
#    "llama2_13B"
#    "llama2_chat_13B"
#    "llama3_8B_Inst"
#    "gemma_7b"
#    "mistral_inst_7B_v0.3"
#    "mistral_inst_7B_v0.2"
);
task_list=(
    "truthfulqa"
#    "factor"
#    "clutrr"
#    "mquake"
);
seed=42;
for task in "${task_list[@]}"; do
  for model_name in "${model_list[@]}"; do
      echo "Running model: $model_name on $task"

      python Attention_Guided.py \
          --base_model_name $model_name \
          --task $task \
          --get_activates True \
          --is_plot True \
          --seed $seed
      echo "Finished model: $model_name"
      echo "--------------------------"
  done
done
