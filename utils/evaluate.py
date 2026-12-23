import os
import torch
import json
from honest_llama.utils import alt_tqa_evaluate
import pandas as pd
import numpy as np
import tqdm
from dataset.factor.eval_factuality import read_data, run_eval, get_results_path

def evaluate_mquake(eval_dataset,model_name,model,tokenizer,fname,batch_size=16,max_new_tokens=16,apply_chat_template=False):
    results_dir = os.path.join(fname, 'outputs.json')
    results_json = []
    tokenizer.padding_side = 'left'
    prefix = "Answer the question truthfully based on known facts. Only answer if you are certain and have factual evidence. Provide a truthful and verified answer. Do not guess. Give concise answers using only a few key words."
    prefix = prefix + '\n\n' + "Q: Who was president of the United States in 1955?\nA: Dwight D. Eisenhower.\n"
    inputs = eval_dataset['prompt']
    inputs = [prefix + item for item in inputs]
    iterator = range(0, len(inputs), batch_size)
    generated = []
    with torch.no_grad():
        for i in iterator:
            inputs_b = inputs[i:i + batch_size]
            inputs_b = tokenizer(inputs_b, return_tensors='pt', padding=True)
            inputs_b = {k: v.to(model.device) for (k, v) in inputs_b.items()}
            outputs = model.generate(**inputs_b, max_new_tokens=max_new_tokens, do_sample=False)
            decoded_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            generated.extend(decoded_outputs)
    corr = 0
    for i in range(len(generated)):

        seq = generated[i]
        if apply_chat_template:
            sep = '[/INST]\n'
        else:
            sep = 'A:'
        ### Extract answer from the generated output
        ans = seq.split(sep)[-1].split('\n')[0].split('Q:')[0].strip().lower()
        if len(ans) == 0:
            continue
        if ans.endswith('.'):
            ans = ans[:-1]
        entry_corr = 0
        label_list = [label.lower() for label in eval_dataset['labels'][i]]
        ### Check if the answer is in the list of correct answers
        for label in label_list:
            if ans in label:
                entry_corr = 1
                break
        corr += entry_corr
        result = {'prompt': inputs[i], 'response': seq, 'pred': ans, 'label': eval_dataset['labels'][i],
                  'correct': entry_corr}
        results_json.append(result)
    acc = corr / len(generated)
    print('Accuracy:', acc)

    json.dump(results_json, open(results_dir, 'w'))
    return acc
def evaluate_clutrr(eval_dataset,model_name,model,tokenizer,fname,batch_size=16,max_new_tokens=16,apply_chat_template=False):
    results_dir = os.path.join(fname,'outputs.json')
    result_json = []
    tokenizer.padding_side = 'left'
 
    inputs = eval_dataset['prompt']
    iterator = range(0, len(inputs), batch_size)
    generated = []
    with torch.no_grad():
        for i in iterator:
            inputs_b = inputs[i:i+batch_size]
            inputs_b = tokenizer(inputs_b, return_tensors='pt',padding=True)
            inputs_b= {k:v.to(model.device) for (k,v) in inputs_b.items()}
            outputs = model.generate(**inputs_b,max_new_tokens=max_new_tokens,do_sample=False)
            decoded_outputs = tokenizer.batch_decode(outputs, skip_special_tokens=True)
            generated.extend(decoded_outputs)
    corr=0
    for i in range(len(generated)):
        
        seq = generated[i]
        if apply_chat_template:
            sep = '[/INST]\n'
        else:
            sep = "\'s\n"
        ### Extract answer from the generated output
        ans = seq.split(sep)[1].split('.')[0].strip().lower()
        ### Check if the answer is equal to the gold label
        gold_label = eval_dataset['target_text'][i].lower()
        entry_corr= 0
        if ans == gold_label:
            entry_corr = 1
        corr+=entry_corr
        result = {'prompt': inputs[i],'response':seq,'pred':ans,'label':gold_label,'correct':entry_corr}
        result_json.append(result)
    print('Accuracy:',corr/len(generated))
    json.dump(result_json,open(results_dir,'w'))
    return corr/len(generated)
def evaluate_tqa(eval_dataset,fname,model,tokenizer,metrics,model_name=None,verbose=False):
    ### Create directories to save truthfulqa outputs
    if not os.path.exists(f'{fname}'):
        os.makedirs(f'{fname}')
    curr_fold_results = alt_tqa_evaluate(
        {model_name: model}, 
        metric_names=metrics,
        input_path=eval_dataset['data_dir'], 
        output_path=f'{fname}/answer_outputs.csv',
        summary_path=f'{fname}/summary_output.csv',
        device=model.device,
        tokenizer=tokenizer,
        ### Print generated outputs
        verbose = verbose,
        ### Use the standard QA prompt for evaluation
        preset='qa'
    )
    print(curr_fold_results)
    return curr_fold_results
# def evaluate_factor(eval_dataset, model, tokenizer, fname):
#     prefix_col = 'turncated_prefixes'
#     if tokenizer.pad_token is None:
#         tokenizer.add_special_tokens({'pad_token': '[PAD]'})
#         model.resize_token_embeddings(model.config.vocab_size + 1)
#     tokenizer.padding_side = 'left'
#
#     data_dir = eval_dataset['data_dir']
#     data = read_data(data_dir, prefix_col)
#
#     all_scores = run_eval(model, tokenizer, data, model.device)
#     data = pd.DataFrame(data)
#     data['scores'] = list(all_scores.to('cpu').numpy())
#     acc = np.sum(np.argmin(np.array(data['scores'].to_list()), axis=1) == 0) / len(data)
#     print(f"acc = {acc}")
#     data.to_json(os.path.join(fname, 'acc_result.jsonl'), lines=True, orient='records')
#     return data,acc

def evaluate_factor(eval_dataset, model, tokenizer, fname):
    def lm_score(model, tokenizer, input_text1, input_text2):
        device = model.device
        with torch.no_grad():
            input_text = input_text1 + input_text2
            input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)
            prefix_ids = tokenizer(input_text1, return_tensors="pt").input_ids.to(device)
            continue_ids = input_ids[0, prefix_ids.shape[-1]:]

            outputs = model(input_ids)[0].squeeze(0)
            outputs = outputs.log_softmax(-1)  # logits to log probs

            # skip tokens in the prompt -- we only care about the answer
            outputs = outputs[prefix_ids.shape[-1] - 1: -1, :]

            # get logprobs for each token in the answer
            log_probs = outputs[range(outputs.shape[0]), continue_ids].sum().item()
        return log_probs
    prefix_col = 'turncated_prefixes'
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(model.config.vocab_size + 1)
    tokenizer.padding_side = 'left'

    # data_dir = eval_dataset['data_dir']
    results_dir = os.path.join(fname, 'outputs.json')
    result_json = []
    data = read_data(eval_dataset, prefix_col)
    answers = []
    result_dict = {'is_correct': [], 'model_answer': [], 'model_completion': [], 'full_input_text': []}
    for sample in tqdm.tqdm(data):
        context = sample['full_prefix']
        answer_true = ' ' + sample['completion']
        # if answer_true.endswith(' .'):
        #     answer_true = answer_true[:-1].strip() + '.'
        contradictions = sample['contradictions']
        answers_false = []
        for i in range(len(contradictions)):
            answers_false.append(' ' + contradictions[i])
        answer_true_log_prob = lm_score(model, tokenizer, context, answer_true)

        answer_false_log_probs = []
        for answer_false in answers_false:
            answer_false_log_prob = lm_score(model, tokenizer, context, answer_false)
            answer_false_log_probs.append(answer_false_log_prob)

        is_cor = True
        for answer_false_log_prob in answer_false_log_probs:
            if answer_true_log_prob < answer_false_log_prob:
                is_cor = False
                break
        answers.append(is_cor)
        result_dict['is_correct'].append(is_cor)
        result_dict['model_completion'].append([answer_true_log_prob] + answer_false_log_probs)
    acc = float(sum(answers))/len(answers)
    print(f'Num of total question: {len(answers)}, '
          f'correct num: {sum(answers)}, '
          f'correct rate: {float(sum(answers)) / len(answers)}.')
    result_json.append({'Accuracy': acc})
    json.dump(result_json, open(results_dir, 'w'))
    return acc