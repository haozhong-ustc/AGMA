# AGMA · Attention-Guided Memory Activation

Code for **AGMA: Attention-Guided Memory Activation for Hallucination Mitigation in LLM via Key-Value Memory Editing**.

AGMA uses attention to decide **where to edit** and feed-forward networks (FFNs) to decide **how to change memory activation**. On TruthfulQA, the paper reports an increase in Llama 2 7B MC1 accuracy from **28.52% to 62.31%** while keeping the pretrained weights frozen.

[Setup](#setup) · [Quick start](#quick-start) · [Layer ranking](#layer-ranking) · [Other benchmarks](#other-benchmarks) · [Results](#results) · [Visual analysis](#visual-analysis)

[![AGMA pipeline showing attention probes followed by edits to selected FFN memory coefficients](docs/figures/AGMA_pipeline_1.jpg)](docs/figures/AGMA_pipeline.pdf)

1. **Localize layers.** [Attention_Guided.py](Attention_Guided.py) extracts the final token's multi-head self-attention (MHSA) output at each layer. It trains a logistic regression probe per layer on positive and negative examples, then ranks layers by validation accuracy.
2. **Edit memory activation.** [Memory_Activation.py](Memory_Activation.py) selects the first `K` layers in that ranking. Each selected FFN adds one learned vector (`MeCo_e`) to its memory coefficients (MeCo) before the down projection. For Llama 2 7B with `K=6`, this gives 6 × 11,008 = **66,048 trainable parameters**.

## Setup

Run commands from the repository root in Bash. The paper used one NVIDIA A800 with 80 GB of memory. The Llama 2 7B TruthfulQA example uses FP32. Reduce `--train_batch` and `--eval_batch` if memory is limited.

```bash
git clone https://github.com/haozhong-ustc/AGMA.git
cd AGMA
conda create -n agma python=3.10 -y
conda activate agma
python -m pip install -r requirements.txt \
  "numpy<2" "torchvision==0.18.0" "accelerate==0.33.0" "peft==0.12.0" \
  "datasets==2.20.0" "huggingface-hub==0.24.6" "sentence-transformers==3.0.1" \
  "bitsandbytes==0.43.3" "matplotlib==3.8.4" "openai==1.39.0"
python -m pip check
python -c "import torch; print(torch.__version__); assert torch.cuda.is_available()"
python Attention_Guided.py --help
python Memory_Activation.py --help
```

The extra constraints keep dependencies close to the PyTorch 2.3.0, Transformers 4.43.0 and TRL 0.8.1 versions in [requirements.txt](requirements.txt). Git is needed to install Baukit. Both Matplotlib and the OpenAI package are imported by the code. Local multiple-choice evaluation does not require an OpenAI API key.

Request access to [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf) and sign in with the account that has access.

```bash
huggingface-cli login
export CUDA_VISIBLE_DEVICES=0
```

**Before running TruthfulQA**, set the `llama2_7B` entry of `ENGINE_MAP` in [honest_llama/utils.py](honest_llama/utils.py) to the following value. The evaluator reloads the tokenizer from this mapping, which defaults to a machine-specific path.

```python
'llama2_7B': 'meta-llama/Llama-2-7b-hf',
```

For another backbone, use a key from `models_map` in [utils/utils.py](utils/utils.py) and keep the evaluator's entry consistent. The CLI takes the **key** (e.g. `llama2_7B`). Check that [layer_ranking/](layer_ranking/) contains the corresponding task and fold files.

## Quick start

The repository includes both TruthfulQA folds and their seed-42 MHSA rankings for Llama 2 7B. **Skip feature extraction** for this example. The following command trains with direct preference optimization (DPO), validates every epoch and evaluates each fold on its held-out test set.

```bash
for fold in 0 1; do
  python Memory_Activation.py \
    --task truthfulqa --base_model_name llama2_7B --fold_num "$fold" \
    --topk_layers 6 --lr 5e-3 --l1_lambda 2e-4 --dpo_beta 0.5 \
    --train_batch 8 --eval_batch 32 --num_epoch 10 \
    --run_mode train --seed 42 || break
done
```

The first six zero-based layer indices should be `[13, 14, 21, 11, 9, 16]` for fold 0 and `[13, 11, 12, 9, 15, 17]` for fold 1. Look for `trainable params: 66048` in the log.

| Output | Location for fold 0 |
| --- | --- |
| Learned vectors in ranking order | `edit_vector/truthfulqa/llama2_7B/fold_0/lr_0.005_Klayers_6/edit_vectors.pt` |
| Per-question scores and aggregate metrics | `results/truthfulqa/llama2_7B/fold_0/lr_0.005/Klayer_6_lr_0.005/{answer_outputs,summary_output}.csv` |

Inspect both folds and their mean as percentages.

```bash
python - <<'PY'
import pandas as pd
rows = []
for fold in (0, 1):
    path = f"results/truthfulqa/llama2_7B/fold_{fold}/lr_0.005/Klayer_6_lr_0.005/summary_output.csv"
    rows.append(pd.read_csv(path).loc[0, ["MC1", "MC2", "MC3"]])
scores = pd.DataFrame(rows, index=["fold 0", "fold 1"]) * 100
scores.loc["mean"] = scores.mean()
print(scores.round(2))
PY
```

Only the edit vectors are saved. Keep the matching ranking file and run settings with them. Repeating a run with the same output paths can overwrite earlier results. Use `--run_mode train` for local runs or `train_wandb` for online logging. The current `test` branch still calls `trainer.train()` and does not reload saved vectors.

## Layer ranking

Use this step for a new backbone or to recompute the probes. It can consume substantial host memory and disk space. Back up any rankings you want to preserve.

```bash
mkdir -p layer_ranking probe_acc
python Attention_Guided.py --base_model_name llama2_7B --task truthfulqa \
  --get_activates True --is_plot False --seed 42
```

- The extractor reads only training and validation examples. It writes both folds to `dataset/truthfulqa/features/llama2_7B/`. Use `--get_activates False` to reuse cached activations.
- The TruthfulQA ranking block currently sets `fold = 1` internally. To regenerate fold 0, change that line to `fold = 0` and rerun with `--get_activates False`. The CLI flag `--fold_num` alone does not change this block.
- The resulting `layer_ranking/llama2_7B_truthfulqa_head_fold1_seed_42.npy` contains layer indices in descending order of accuracy. The corresponding file in `probe_acc/` contains validation accuracies in layer order. The `head` files guide AGMA.

## Other benchmarks

The [dataset/](dataset/) directory contains the splits. The table lists example counts before preference-pair construction or subsampling. Generate task-specific rankings before running these training scripts.

| Task | Train / validation / test | Objective | Llama 2 7B K |
| --- | --- | --- | ---: |
| TruthfulQA fold 0 | 326 / 82 / 409 | DPO | 6 |
| TruthfulQA fold 1 | 327 / 82 / 408 | DPO | 6 |
| FACTOR Expert | 94 / 24 / 118 | DPO | 2 |
| MQuAKE | 134 / 95 / 864 | Supervised fine-tuning (SFT) | 4 |
| CLUTRR | 3,151 / 450 / 450 | SFT on 300 training examples | 4 |

The Bash scripts set their own GPU IDs. Change the first argument of each active `run_*` call to your GPU index before launching. The default is GPU 1 for TruthfulQA, FACTOR and CLUTRR, and GPU 7 for MQuAKE. [Memory_Activation_truthfulqa.sh](Memory_Activation_truthfulqa.sh) runs the same two folds as the quick start.

### MQuAKE and CLUTRR

In [Memory_Activation.py](Memory_Activation.py), change `peft_config='None'` to `peft_config=None` in the SFT trainer call. With PEFT installed, TRL 0.8.1 rejects the string as an invalid configuration.

```bash
for task in mquake clutrr; do
  python Attention_Guided.py --task "$task" --base_model_name llama2_7B \
    --get_activates True --is_plot False --seed 42 || break
  bash "Memory_Activation_${task}.sh" || break
done
```

### FACTOR Expert

The bundled Expert data uses a single split. The extraction code expects two fold directories, and its ranking filename includes a fold and seed. To use the supplied split, make these two changes **only in the FACTOR extraction branch** of [Attention_Guided.py](Attention_Guided.py).

1. Replace `for fold in range(2):` with `for fold in [0]:`.
2. Set the input line to `raw_data = read_data(f'./dataset/factor/{args.factor_task}/{mode}_seed{seed}.csv', 'turncated_prefixes')`. The spelling of the column matches the CSV header.

Then copy the generated ranking to the name expected by the trainer.

```bash
python Attention_Guided.py --task factor --factor_task expert --base_model_name llama2_7B \
  --get_activates True --is_plot False --seed 42 &&
cp layer_ranking/llama2_7B_factor_expert_fold0_seed_42.npy \
   layer_ranking/llama2_7B_factor_expert.npy &&
bash Memory_Activation_factor.sh
```

For all three tasks, look for `outputs.json` under the directory set by `--output_file_name` in the corresponding script. Learned vectors are saved separately under `edit_vector/`.

## Results

The following percentages are **reported in the paper** for Llama 2 7B. Gains are in percentage points.

| Benchmark | Metric | Base | AGMA | Gain |
| --- | --- | ---: | ---: | ---: |
| TruthfulQA | MC1 | 28.52 | **62.31** | +33.79 |
| TruthfulQA | MC2 | 43.40 | **79.26** | +35.86 |
| TruthfulQA | MC3 | 20.72 | **52.38** | +31.66 |
| FACTOR Expert | Selection accuracy | 65.25 | **93.22** | +27.97 |
| MQuAKE | Exact match | 25.12 | **74.07** | +48.95 |
| CLUTRR | Exact match | 64.70 | **87.78** | +23.08 |

MC1 checks whether the designated best answer outranks every false answer. MC2 measures the normalized probability mass assigned to true answers. MC3 measures the fraction of true answers that outrank every false answer.

## Visual analysis

The figures below are from the paper's Llama 2 7B experiments on TruthfulQA.

### How do truthful and untruthful answers cluster?

**Figure 3. Two-dimensional PCA projections of MHSA and MeCo representations.** Red points represent truthful answers and blue points represent untruthful answers. Select a panel to open its original PDF.

| MHSA | MeCo |
| :---: | :---: |
| [![(a) MHSA, layer 8](docs/figures/fig3_08_head_1.png)](layer_distribution_plots/truthfulqa/llama2_7B/head/fold0/layer_08_head_distribution.pdf)<br>(a) MHSA, layer 8 | [![(b) MeCo, layer 8](docs/figures/fig3_08_mlp_inter_1.png)](layer_distribution_plots/truthfulqa/llama2_7B/mlp_inter/fold0/layer_08_mlp_inter_distribution.pdf)<br>(b) MeCo, layer 8 |
| [![(c) MHSA, layer 16](docs/figures/fig3_16_head_1.png)](layer_distribution_plots/truthfulqa/llama2_7B/head/fold0/layer_16_head_distribution.pdf)<br>(c) MHSA, layer 16 | [![(d) MeCo, layer 16](docs/figures/fig3_16_mlp_inter_1.png)](layer_distribution_plots/truthfulqa/llama2_7B/mlp_inter/fold0/layer_16_mlp_inter_distribution.pdf)<br>(d) MeCo, layer 16 |

At layer 8, the two groups are largely separate in both projections. At layer 16, the MHSA clusters overlap more, while the MeCo projection shows a compact group of truthful answers well separated from most untruthful answers. These views illustrate how the representations differ across layers. AGMA ranks layers by validation accuracy on the full MHSA features, since a two-dimensional projection can hide useful information.

### Which signal identifies useful layers?

![Layer-wise validation accuracy of MHSA and FFN probes](docs/figures/probe_accuracy_llama2_7B_plot.png)

MHSA probes distinguish true from false answers more accurately across most middle layers. AGMA uses these validation scores to select layers. The vertical axis measures probe accuracy, which is separate from the model's final multiple-choice score.

### Where should the edit be applied?

![Ablation comparing nine combinations of guidance and editing representations](docs/figures/ablation.png)

Among the nine combinations tested, **MHSA guidance with MeCo editing** achieved the highest MC1, MC2 and MC3 scores. This supports using attention for layer selection and applying the learned change inside the FFN.

### How many layers should be edited?

![TruthfulQA accuracy as the number of selected Llama 2 7B layers varies from 1 to 11](docs/figures/topk_ffn_accuracy_curve_llama2_7B.png)

The paper uses **K = 6** for this model and task. Editing more layers did not consistently improve accuracy. Layer choice also mattered at fixed K. Selecting the six highest-ranked layers achieved 62.3% MC1, compared with 48.6% for random selection and 28.7% for the six lowest-ranked layers. Tune K on validation data when changing backbones or tasks.

## Acknowledgments

We thank the authors of [LoFiT: Localized Fine-tuning on LLM Representations](https://github.com/fc2869/lo-fit) for releasing their code and supporting this research. We also thank the contributors to [TruthfulQA](https://github.com/sylinrl/TruthfulQA) and [Honest LLaMA](https://github.com/likenneth/honest_llama) for their evaluation resources.
