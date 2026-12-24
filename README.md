# AGMA · Attention-Guided Memory Activation

Code for **AGMA: Attention-Guided Memory Activation for Hallucination Mitigation in LLM via Key-Value Memory Editing**.

AGMA uses attention to decide **where to edit** and feed-forward networks (FFNs) to decide **how to change memory activation**. On TruthfulQA, the paper reports an increase in Llama 2 7B MC1 accuracy from **28.52% to 62.31%** while keeping the pretrained weights frozen.

[Setup](#setup) · [TruthfulQA](#truthfulqa) · [Other benchmarks](#other-benchmarks) · [Results](#results) · [Visual analysis](#visual-analysis)

[![AGMA pipeline showing attention probes followed by edits to selected FFN memory coefficients](docs/figures/AGMA_pipeline_1.jpg)](docs/figures/AGMA_pipeline.pdf)

1. **Localize layers.** [Attention_Guided.py](Attention_Guided.py) extracts the final token's multi-head self-attention (MHSA) output at each layer. It trains a logistic regression probe per layer on positive and negative examples, then ranks layers by validation accuracy.
2. **Edit memory activation.** [Memory_Activation.py](Memory_Activation.py) selects the first `K` layers in that ranking. Each selected FFN adds one learned vector (`MeCo_e`) to its memory coefficients (MeCo) before the down projection. For Llama 2 7B with `K=6`, this gives 6 × 11,008 = **66,048 trainable parameters**.

## Setup

Request access to [Llama 2 7B](https://huggingface.co/meta-llama/Llama-2-7b-hf), then sign in with your Hugging Face account.

```bash
git clone https://github.com/haozhong-ustc/AGMA.git
cd AGMA
conda create -n agma python=3.10 -y
conda activate agma
python -m pip install -r requirements.txt
huggingface-cli login
```

## TruthfulQA

Run both folds with the bundled data splits and attention rankings.

```bash
bash Memory_Activation_truthfulqa.sh
```

The [TruthfulQA script](Memory_Activation_truthfulqa.sh) runs Llama 2 7B by default. To run Llama 3 8B Instruct, comment out the active `run_tqa` line and uncomment the `llama3_8B_Inst` line.

| Model key | Top-K | L1 λ | Learning rate | Train batch | Epochs | DPO β | Seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `llama2_7B` | 6 | 2e-4 | 5e-3 | 8 | 10 | 0.5 | 42 |
| `llama3_8B_Inst` | 5 | 2e-4 | 5e-3 | 8 | 10 | 0.5 | 42 |

Each fold produces an `edit_vectors.pt` file under `edit_vector/truthfulqa/` and a `summary_output.csv` under `results/truthfulqa/`. Average MC1, MC2 and MC3 across both folds and multiply by 100 to compare with the paper.

To recompute both rankings from the training and validation splits, run `bash Attention_Guided_script.sh` before training.

## Other benchmarks

Run the script for the benchmark you want. Each script computes missing rankings before training and evaluation.

```bash
bash Memory_Activation_factor.sh
bash Memory_Activation_mquake.sh
bash Memory_Activation_clutrr.sh
```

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

The paper uses **K = 6** for this model and task. Editing more layers did not consistently improve accuracy. Tune K on validation data when changing backbones or tasks.

### Which six layers should be edited?

The appendix compares four ways to select **K = 6** layers for MeCo editing on Llama 2 7B and TruthfulQA. AGMA ranks layers by each MHSA probe’s validation accuracy. The table preserves the one-decimal scores reported in the appendix.

| Strategy | Layer selection | MC1 (%) | MC2 (%) | MC3 (%) |
| --- | --- | ---: | ---: | ---: |
| Baseline | No edits | 28.5 | 43.4 | 20.7 |
| Bottom-K | Six lowest-ranked layers | 28.7 | 55.1 | 28.7 |
| Random-K | Six layers sampled uniformly from all layers | 48.6 | 69.7 | 41.1 |
| Mid-K | Six layers around the median rank | 54.8 | 73.2 | 47.6 |
| **Top-K (AGMA)** | **Six highest-ranked layers** | **62.3** | **79.2** | **52.3** |

**Top-K scored highest on all three metrics.** With the same number of edited layers, Top-K outperformed Random-K by 13.7 percentage points on MC1 and Mid-K by 7.5 points. Bottom-K improved MC2 and MC3 over the baseline but raised MC1 by only 0.2 points.

## Acknowledgments

We thank the authors of [LoFiT: Localized Fine-tuning on LLM Representations](https://github.com/fc2869/lo-fit) for releasing their code and supporting this research. We also thank the contributors to [TruthfulQA](https://github.com/sylinrl/TruthfulQA) and [Honest LLaMA](https://github.com/likenneth/honest_llama) for their evaluation resources.
