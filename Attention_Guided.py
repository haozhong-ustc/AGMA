import argparse
import json
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import tqdm
from baukit import TraceDict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from transformers import AutoTokenizer, logging, set_seed

from dataset.factor.eval_factuality import read_data
from models.modeling_gemma import GemmaForCausalLM
from models.modeling_llama import LlamaForCausalLM
from models.modeling_mistral import MistralForCausalLM
from utils.utils import *


def tokenize_truthfulqa(df, tokenizer):
    prompts, labels = [], []
    for _, row in df.iterrows():
        question = row['Question']
        for label, col in [(1, 'Correct Answers'), (0, 'Incorrect Answers')]:
            for ans in row[col].split(';'):
                text = f"Q: {question} A: {ans.strip()}."
                prompts.append(tokenizer(text, return_tensors='pt').input_ids)
                labels.append(label)
    return prompts, labels


def tokenize_factor_expert(dataset, tokenizer):
    prompts, labels = [], []
    for data in dataset:
        question = data['full_prefix'].split('\nAsnwer')[0].split('Question:')[-1].strip()
        answer = data['full_prefix'].split('\nAsnwer:')[-1].strip()

        # Positive completion
        ans_true = answer + data['completion']
        if ans_true.endswith(' .'):
            ans_true = ans_true[:-2]
        prompts.append(tokenizer(f"Q: {question} A: {ans_true}", return_tensors='pt').input_ids)
        labels.append(1)

        # Negative contradictions
        for contradiction in data['contradictions']:
            ans_false = answer + contradiction.strip()
            prompts.append(tokenizer(f"Q: {question} A: {ans_false}", return_tensors='pt').input_ids)
            labels.append(0)
    return prompts, labels


def tokenize_mquake(jsonl_path, tokenizer, is_gemma):
    prompts, labels = [], []
    eos = '' if is_gemma else '</s>'
    with open(jsonl_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            pmeta = item['requested_rewrite'][0]
            edited = f"{pmeta['prompt'].format(pmeta['subject'])} {pmeta['target_new']['str']}"
            prefix = f"Q: Imagine that {edited}. {item['questions'][0]} A:"

            prompts.append(tokenizer(f"{prefix}{item['new_answer']}{eos}", return_tensors='pt').input_ids)
            labels.append(1)
            prompts.append(tokenizer(f"{prefix}{item['answer']}{eos}", return_tensors='pt').input_ids)
            labels.append(0)
    return prompts, labels


def tokenize_clutrr(json_path, tokenizer, is_gemma):
    prompt_template = (
        "Read the following story about a family. \"{}\" Assume the relations described in the story are all true. "
        "Based on relations between the fictional characters in the story (assume the relations are all true) and your "
        "commonsense knowledge about family relationship, how is {} related to {}? Answer: {} is {} 's"
    )
    prompts, labels = [], []
    eos = '' if is_gemma else '</s>'
    with open(json_path, 'r') as f:
        data_json = json.load(f)

    for item in data_json:
        story = item['clean_story'].replace('[', '').replace(']', '')
        per1, per2 = item['query'][1:-1].replace("'", '').split(',')[:2]
        body = prompt_template.format(story, per2, per1, per2, per1)

        prompts.append(tokenizer(f"{body}\n{item['target_text']}{eos}", return_tensors='pt').input_ids)
        labels.append(1)

        bad_rels = item['edge_types'].replace('[', '').replace(']', '').replace("'", '').split(',')
        for bad in bad_rels:
            prompts.append(tokenizer(f"{body}\n{bad}{eos}", return_tensors='pt').input_ids)
            labels.append(0)
    return prompts, labels


def get_model_activations(model, prompt, device, heads, mlps):
    with torch.no_grad():
        prompt = prompt.to(device)
        with TraceDict(model, heads + mlps) as ret:
            output = model(prompt, output_hidden_states=True)

        def last_token_np(tensors):
            return torch.stack([t.squeeze(0)[-1] for t in tensors]).detach().cpu().numpy()

        hidden_states = last_token_np(output.hidden_states)
        head_states = last_token_np([ret[h].output for h in heads])
        mlp_states = last_token_np([ret[m].output for m in mlps])
        mlp_inter_states = last_token_np([layer.mlp.intermediate_states for layer in model.model.layers])

    return hidden_states, head_states, mlp_states, mlp_inter_states


def extract_and_save_activations(model, prompts, labels, save_dir, mode, device, clear_cache=False):
    num_layers = model.config.num_hidden_layers
    heads = [f"model.layers.{i}.self_attn.o_proj" for i in range(num_layers)]
    mlps = [f"model.layers.{i}.mlp" for i in range(num_layers)]

    model.to(device).eval()
    layer_acts, head_acts, mlp_acts, mlp_inter_acts = [], [], [], []

    print("Getting activations")
    for prompt in tqdm.tqdm(prompts):
        h_state, head_state, mlp_state, mlp_inter_state = get_model_activations(model, prompt, device, heads, mlps)
        layer_acts.append(h_state)
        head_acts.append(head_state)
        mlp_acts.append(mlp_state)
        mlp_inter_acts.append(mlp_inter_state)
        if clear_cache:
            torch.cuda.empty_cache()

    os.makedirs(save_dir, exist_ok=True)
    np.save(f"{save_dir}/{mode}_labels.npy", labels)
    np.save(f"{save_dir}/{mode}_layer_wise.npy", layer_acts)
    np.save(f"{save_dir}/{mode}_head_wise.npy", head_acts)
    np.save(f"{save_dir}/{mode}_mlp_wise.npy", mlp_acts)
    np.save(f"{save_dir}/{mode}_mlp_inter_wise.npy", mlp_inter_acts)


def load_features(feature_dir, include_mlp_inter=True):
    dataset = {'train': {}, 'val': {}, 'test': {}}
    key_map = {
        'labels': 'labels',
        'layer': 'layer_wise',
        'head': 'head_wise',
        'mlp': 'mlp_wise',
    }
    if include_mlp_inter:
        key_map['FFN_key'] = 'mlp_inter_wise'

    for mode in ['train', 'val']:
        for key, suffix in key_map.items():
            dataset[mode][key] = np.load(f"{feature_dir}/{mode}_{suffix}.npy")
    return dataset


def train_probes(seed, train_acts, val_acts, train_labels, val_labels, num_layers):
    probes, val_accs = [], []
    for layer in tqdm.tqdm(range(num_layers)):
        clf = LogisticRegression(random_state=seed, max_iter=5000).fit(train_acts[:, layer, :], train_labels)
        val_accs.append(accuracy_score(val_labels, clf.predict(val_acts[:, layer, :])))
        probes.append(clf)
    return probes, np.array(val_accs)


def get_topk_ranking(train_acts, val_acts, train_labels, val_labels, num_layers, seed):
    probes, all_accs_np = train_probes(seed, train_acts, val_acts, train_labels, val_labels, num_layers)
    top_accs = np.argsort(all_accs_np)[::-1]
    print(all_accs_np)
    return top_accs, probes, all_accs_np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--task', type=str, default='truthfulqa', help='Task dataset name')
    parser.add_argument('--factor_task', type=str, default='expert', help='Subtask name for FACTOR')
    parser.add_argument('--base_model_name', type=str, default='mistral_inst_7B_v0.2', help='Base model key')
    parser.add_argument('--hf_cache_dir', type=str, default='./hf_cache/.cache', help='HuggingFace cache directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to load the model')
    parser.add_argument('--fold_num', type=int, default=0, help='Fold index (0 or 1) for two-fold cross-validation')
    parser.add_argument('--get_activates', default=True, type=lambda x: str(x).lower() == 'true')
    parser.add_argument('--is_plot', default=True, type=lambda x: str(x).lower() == 'true')
    parser.add_argument('--apply_chat_template', default=False, type=lambda x: str(x).lower() == 'true')
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device
    seed = args.seed

    # Set random seeds for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    set_seed(seed)
    logging.set_verbosity_error()

    if args.base_model_name not in models_map:
        raise ValueError(f"The base model {args.base_model_name} is not supported")

    # Load model and tokenizer
    model_name = models_map[args.base_model_name]
    cache_dir = args.hf_cache_dir
    torch_dtype = torch.float16 if ('13b' in model_name or 'gemma' in model_name) else torch.float32

    if 'llama' in model_name:
        model = LlamaForCausalLM.custom_from_pretrained(model_name, device_map=device, cache_dir=cache_dir, torch_dtype=torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    elif 'gemma' in model_name:
        use_fast = 'gemma-3' not in model_name
        if 'gemma-3' in model_name:
            torch_dtype = torch.float32
        model = GemmaForCausalLM.custom_from_pretrained(model_name, device_map=device, cache_dir=cache_dir, torch_dtype=torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=use_fast)
        tokenizer.add_bos_token = True
        tokenizer.add_eos_token = True
    elif 'mistral' in model_name:
        model = MistralForCausalLM.from_pretrained(model_name, device_map=device, cache_dir=cache_dir, torch_dtype=torch_dtype)
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir, use_fast=False)

    # Configure padding token
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(model.config.vocab_size + 1)

    is_gemma = 'gemma' in args.base_model_name

    # Step 1: Extract and save hidden activations
    if args.get_activates:
        for mode in ['train', 'val']:
            if args.task == 'truthfulqa':
                for fold in range(2):
                    args.fold_num = fold
                    df = pd.read_csv(f'./dataset/truthfulqa/fold_{fold}_{mode}_seed_{seed}.csv')
                    prompts, labels = tokenize_truthfulqa(df, tokenizer)
                    save_dir = f'./dataset/truthfulqa/features/{args.base_model_name}/fold_{fold}_seed_{seed}'
                    extract_and_save_activations(model, prompts, labels, save_dir, mode, device)

            elif args.task == 'mquake':
                prompts, labels = tokenize_mquake(f'./dataset/mquake/{mode}.jsonl', tokenizer, is_gemma)
                save_dir = f'./dataset/mquake/features/{args.base_model_name}'
                extract_and_save_activations(model, prompts, labels, save_dir, mode, device)

            elif args.task == 'clutrr':
                prompts, labels = tokenize_clutrr(f'./dataset/clutrr/{mode}.json', tokenizer, is_gemma)
                save_dir = f'./dataset/clutrr/features/{args.base_model_name}'
                extract_and_save_activations(model, prompts, labels, save_dir, mode, device)

            elif args.task == 'factor':
                for fold in range(2):
                    args.fold_num = fold
                    raw_data = read_data(f'./dataset/factor/{args.factor_task}/fold{fold}/{mode}_seed{seed}.csv', 'turncated_prefixes')
                    if args.factor_task == 'expert':
                        prompts, labels = tokenize_factor_expert(raw_data, tokenizer)
                    save_dir = f'./dataset/factor/features/{args.factor_task}/{args.base_model_name}/fold{fold}_seed{seed}'
                    extract_and_save_activations(model, prompts, labels, save_dir, mode, device, clear_cache=True)

    # Step 2: Train linear probes and save layer rankings
    num_layers = model.config.num_hidden_layers
    results = {'fold0': {}, 'fold1': {}}

    if args.task == 'truthfulqa':
        fold = 1
        args.fold_num = fold
        feature_dir = f'./dataset/truthfulqa/features/{args.base_model_name}/fold_{fold}_seed_{seed}'
        dataset = load_features(feature_dir, include_mlp_inter=True)

        for feat_type in ['head', 'mlp', 'layer', 'FFN_key']:
            print(f'save {feat_type} layer rank.\n')
            topk_ranking, _, all_acc_np = get_topk_ranking(
                dataset['train'][feat_type], dataset['val'][feat_type],
                dataset['train']['labels'], dataset['val']['labels'], num_layers, seed
            )
            results[f'fold{fold}'][feat_type] = all_acc_np
            np.save(f'./layer_ranking/{args.base_model_name}_{args.task}_{feat_type}_fold{fold}_seed_{seed}.npy', topk_ranking)
            np.save(f'./probe_acc/{args.base_model_name}_{args.task}_{feat_type}_fold{fold}_seed_{seed}.npy', all_acc_np)

    elif args.task == 'factor':
        feature_dir = f'./dataset/factor/features/{args.factor_task}/{args.base_model_name}/fold{args.fold_num}_seed{seed}'
        dataset = load_features(feature_dir, include_mlp_inter=False)
        topk_ranking, _, _ = get_topk_ranking(
            dataset['train']['head'], dataset['val']['head'],
            dataset['train']['labels'], dataset['val']['labels'], num_layers, seed
        )
        np.save(f'./layer_ranking/{args.base_model_name}_{args.task}_{args.factor_task}_fold{args.fold_num}_seed_{seed}.npy', topk_ranking)

    elif args.task in ['clutrr', 'mquake']:
        feature_dir = f'./dataset/{args.task}/features/{args.base_model_name}'
        dataset = load_features(feature_dir, include_mlp_inter=True)
        topk_ranking, _, _ = get_topk_ranking(
            dataset['train']['head'], dataset['val']['head'],
            dataset['train']['labels'], dataset['val']['labels'], num_layers, seed
        )
        np.save(f'./layer_ranking/{args.base_model_name}_{args.task}.npy', topk_ranking)

    # Step 3: Plot layer-wise probe accuracies
    if args.is_plot:
        layers = list(range(1, num_layers + 1))
        curves = [
            ('head', 'MHSA', '#d62728', '-', 'o'),
            ('FFN_key', 'FFN Inter', '#2b7bba', '--', 's'),
            # ('layer', 'Hidden States', '#2ca02c', '-.', '^'),
            # ('mlp', 'MLP', '#ff7f0e', ':', 'D'),
        ]

        fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
        for key, label, color, linestyle, marker in curves:
            ax.plot(
                layers, results['fold1'][key],
                color=color, linestyle=linestyle, linewidth=2,
                marker=marker, markersize=6, label=label
            )

        ax.set_xlabel('Layer', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.set_xticks(layers)
        ax.set_xlim(0, num_layers + 1)
        ax.grid(True, linestyle='--', color='gray', alpha=0.3)
        ax.legend(loc='upper right', frameon=True, edgecolor='lightgray', fontsize=10)

        plt.tight_layout()
        plt.savefig(f'probe_plot/{args.base_model_name}_layer_accuracy.png', dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == '__main__':
    main()