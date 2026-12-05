import argparse
import os
import random

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, TrainingArguments, logging, set_seed
from trl import DataCollatorForCompletionOnlyLM
import wandb

from models.modeling_gemma import GemmaForCausalLM
from models.modeling_llama import LlamaForCausalLM
from models.modeling_mistral import MistralForCausalLM
from utils.dataloaders import CLUTRR, Factor, MQUAKE, TQA
from utils.trainers import CustomDPOTrainer, CustomSFTTrainer
from utils.utils import *


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--train_batch', type=int, default=8)
    parser.add_argument('--eval_batch', type=int, default=32)
    parser.add_argument('--num_epoch', type=int, default=10)
    parser.add_argument('--train_size', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--task', type=str, default='truthfulqa', help='Task dataset name')
    parser.add_argument('--factor_task', type=str, default='expert', help='Subtask name for FACTOR')
    parser.add_argument('--run_mode', type=str, default='train', help='Run mode: train, train_wandb, or test')
    parser.add_argument('--output_file_name', type=str, default='outputfiles', help='Path prefix for evaluation results')
    parser.add_argument('--dpo_beta', type=float, default=0.5, help='Beta hyperparameter for DPO')
    parser.add_argument('--l1_lambda', type=float, default=2e-4, help='L1 regularization weight for edit vectors')
    parser.add_argument('--base_model_name', type=str, default='llama2_7B', required=True, help='Base model key')
    parser.add_argument('--hf_cache_dir', type=str, default=None, help='HuggingFace cache directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to load the model')
    parser.add_argument('--fold_num', type=int, default=0, help='Fold index (0 or 1) for two-fold cross-validation')
    parser.add_argument('--apply_chat_template', default=False, type=lambda x: str(x).lower() == 'true')
    parser.add_argument('--topk_layers', type=int, required=True, help='Number of top layers to edit')
    return parser.parse_args()


def get_edit_save_dir(args):
    if args.task == 'truthfulqa':
        return f"edit_vector/{args.task}/{args.base_model_name}/fold_{args.fold_num}/lr_{args.lr}_Klayers_{args.topk_layers}"
    if args.task == 'factor':
        return f"edit_vector/{args.task}/{args.factor_task}/{args.base_model_name}/fold_{args.fold_num}/lr_{args.lr}_Klayers_{args.topk_layers}"
    return f"edit_vector/{args.task}/{args.base_model_name}/lr_{args.lr}_Klayers_{args.topk_layers}"


def load_memory_layers(args):
    if args.task == 'truthfulqa':
        path = f"./layer_ranking/{args.base_model_name}_{args.task}_head_fold{args.fold_num}_seed_{args.seed}.npy"
    elif args.task == 'factor':
        path = f"./layer_ranking/{args.base_model_name}_{args.task}_{args.factor_task}.npy"
    else:
        path = f"./layer_ranking/{args.base_model_name}_{args.task}.npy"
    return np.load(path)[:args.topk_layers]


def main():
    args = parse_args()
    seed = args.seed
    edit_dir = get_edit_save_dir(args)

    # Configure Weights & Biases logging
    if args.run_mode == 'train_wandb':
        wandb.init(mode="online", name=f"{args.base_model_name}_{args.task}_fold{args.fold_num}_seed{seed}")
        report_to = 'wandb'
    else:
        wandb.init(mode="disabled")
        report_to = 'none'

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
    use_bf16 = ('13b' in model_name) or ('gemma' in model_name) or (args.task == 'factor')
    torch_dtype = torch.bfloat16 if use_bf16 else torch.float32

    if 'llama' in model_name:
        model = LlamaForCausalLM.custom_from_pretrained(
            model_name, device_map=args.device, cache_dir=args.hf_cache_dir, torch_dtype=torch_dtype
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=args.hf_cache_dir)
    elif 'gemma' in model_name:
        model = GemmaForCausalLM.custom_from_pretrained(
            model_name, device_map=args.device, cache_dir=args.hf_cache_dir, torch_dtype=torch_dtype
        )
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=args.hf_cache_dir, use_fast=('gemma-3' not in model_name)
        )
        tokenizer.add_bos_token = True
        tokenizer.add_eos_token = True
    elif 'mistral' in model_name:
        model = MistralForCausalLM.custom_from_pretrained(
            model_name, device_map=args.device, cache_dir=args.hf_cache_dir, torch_dtype=torch_dtype
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=args.hf_cache_dir, use_fast=False)
    else:
        raise ValueError(f"Model {model_name} is not supported")

    # Configure right padding
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(model.config.vocab_size + 1)

    # Freeze base model and initialize trainable representation edit vectors (MeCo_e)
    memory_layers = load_memory_layers(args)
    if args.run_mode != 'test':
        for param in model.parameters():
            param.requires_grad = False

        num_params = 0
        for layer_idx in memory_layers:
            mlp = model.model.layers[int(layer_idx)].mlp
            mlp.applied_module = 'meco'
            mlp.MeCo_e.requires_grad = True
            nn.init.normal_(mlp.MeCo_e, mean=0, std=1e-3)
            num_params += mlp.MeCo_e.numel()
        print('trainable params:', num_params)

    # Load dataset and initialize trainer (no model checkpoints saved)
    task_map = {
        'truthfulqa': {
            'dataloader': TQA(iti_split_dir='./dataset/truthfulqa', fold_num=args.fold_num, data_gen_seed=42),
            'trainer': CustomDPOTrainer,
        },
        'factor': {
            'dataloader': Factor(
                split_dir='./dataset/factor',
                fold_num=args.fold_num,
                data_gen_seed=42,
                model_name=args.base_model_name,
                factor_task=args.factor_task,
            ),
            'trainer': CustomDPOTrainer,
        },
        'mquake': {
            'dataloader': MQUAKE(
                split_dir='./dataset/mquake',
                chat_template=args.apply_chat_template,
                model_name=args.base_model_name,
            ),
            'trainer': CustomSFTTrainer,
        },
        'clutrr': {
            'dataloader': CLUTRR(
                split_dir='./dataset/clutrr',
                chat_template=args.apply_chat_template,
                model_name=args.base_model_name,
            ),
            'trainer': CustomSFTTrainer,
        },
    }

    datasets = task_map[args.task]['dataloader'].load_data(train_size=args.train_size)
    trainer_cls = task_map[args.task]['trainer']

    training_args = TrainingArguments(
        output_dir=edit_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch,
        per_device_eval_batch_size=args.eval_batch,
        num_train_epochs=args.num_epoch,
        evaluation_strategy="epoch",
        save_strategy="no",
        report_to=report_to,
        logging_strategy='epoch',
        seed=seed,
        do_train=True,
        do_eval=True,
        bf16=use_bf16,
    )

    if args.task in ['truthfulqa', 'factor']:
        for key in ['train', 'val', 'test']:
            print(f"Number of {key} samples: {len(datasets[key]['raw_data'])}")
        trainer = trainer_cls(
            model=model,
            ref_model=None,
            train_dataset=datasets['train']['preference_data'],
            eval_dataset=datasets['val']['preference_data'],
            tokenizer=tokenizer,
            max_prompt_length=128,
            max_target_length=128,
            args=training_args,
            beta=args.dpo_beta,
            precompute_ref_log_probs=True,
        )
    else:
        for key in ['train', 'val', 'test']:
            print(f"Number of {key} samples: {len(datasets[key])}")

        if args.apply_chat_template:
            response_template = " [/INST]\n"
        elif args.task == 'clutrr':
            response_template = " 's\n"
        else:
            response_template = " A:"

        if 'llama3' in args.base_model_name:
            response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)[-1:]
        elif 'llama' in model_name:
            response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)[2:]
        else:
            response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)[1:]

        data_collator = DataCollatorForCompletionOnlyLM(response_template_ids, tokenizer=tokenizer)
        trainer = trainer_cls(
            model,
            train_dataset=datasets['train'],
            eval_dataset=datasets['val'],
            dataset_text_field='text',
            tokenizer=tokenizer,
            max_seq_length=400,
            data_collator=data_collator,
            args=training_args,
            peft_config='None',
        )

    if args.run_mode != 'test':
        trainer.l1_lambda = args.l1_lambda

    # Train and save only the learned representation edit vectors
    trainer.train()

    os.makedirs(edit_dir, exist_ok=True)
    edit_vectors = [model.model.layers[int(i)].mlp.MeCo_e.detach().cpu() for i in memory_layers]
    torch.save(edit_vectors, os.path.join(edit_dir, "edit_vectors.pt"))

    # Evaluate on test set
    if args.task == 'truthfulqa':
        out_path = f"results/{args.task}/{args.base_model_name}/fold_{args.fold_num}/lr_{args.lr}/Klayer_{args.topk_layers}_lr_{args.lr}"
        trainer.tqa_test(fname=out_path, eval_dataset=datasets['test'], model_name=args.base_model_name)
    elif args.task == 'factor':
        trainer.factor_test(fname=args.output_file_name, eval_dataset=datasets['test'], model_name=args.base_model_name)
    else:
        trainer.test(fname=args.output_file_name, task=args.task, eval_dataset=datasets['test'], model_name=args.base_model_name)


if __name__ == '__main__':
    main()