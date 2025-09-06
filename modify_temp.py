import json
import os
import math
from openai import OpenAI
import openai
import torch
from collections import defaultdict
import numpy as np
import argparse
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer

"""
Evaluates models at different temperature levels, using previously correctly answered questions.
"""

parser = argparse.ArgumentParser(description="QA Evaluation with different temperatures.")
parser.add_argument("-m", "--model", type=str, default="llama-3b", help="LLM to query.")
parser.add_argument("-d", "--dataset", type=str, default="triviaqa", help="Dataset to evaluate: triviaqa, hotpotqa, nq.")
parser.add_argument("-t", "--temp", type=float, default=0.2)
parser.add_argument("-g", "--gpu", type=int, default=0)
args = parser.parse_args()

dataset_name = args.dataset
model_name = args.model

if model_name == "llama-3b":
    model_name = "meta-llama/Llama-3.2-3B-Instruct"  
elif model_name == "llama-8b":
    model_name = "meta-llama/Llama-3.1-8B-Instruct"
elif model_name == "qwen-14b":
    model_name = "Qwen/Qwen2.5-14B-Instruct"
elif model_name == "qwen-3b":
    model_name = "Qwen/Qwen2.5-3B-Instruct"

if "gpt" in model_name:
    API_ENDPOINT = "https://api.openai.com/v1/chat/completions"
    client = OpenAI(
    organization = os.environ['OPENAI_ORG'],
    api_key = os.environ['OPENAI_KEY']
    )

else:
    login(token=os.environ['HF_TOKEN'])
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name,torch_dtype=torch.float16).to(f"cuda:{args.gpu}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def get_gpt_response(client, instruction, prompt, true_answer):
    true_answer = true_answer
    message_dict = [{
            "role": "system",
            "content": instruction
        },
        {
            "role": "user",
            "content": prompt
        }]
    responses = []
    top_k_tokens = []

    true_answers = 0
    sum_probs = 0
    for run in range(10):
        current_sum_probs = 0
        results = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=message_dict,
            max_tokens=5,
            logprobs=True,
            top_logprobs=10,
            seed=42,
            temperature=args.temp
        )

        model_answer = results.choices[0].message.content
        num_produced_tokens = len(results.choices[0].logprobs.content)

        current_answer = []
        for tok in results.choices[0].logprobs.content:
            current_answer.append({
            "t": tok.token, "l": tok.logprob, "p": math.exp(tok.logprob)
            })
            current_sum_probs += math.exp(tok.logprob)

        sum_probs += current_sum_probs / num_produced_tokens
        if true_answer.lower().strip() in model_answer.lower().strip():
            true_answers += 1
        responses.append(current_answer)

        if run == 0: # only log this thing once because it doesnt change across runs
            for i in range(num_produced_tokens):
                top_logprobs = results.choices[0].logprobs.content[i].top_logprobs
                top_k_info = [{"t": x.token, "l": x.logprob, "p": math.exp(x.logprob)} for x in top_logprobs]
                top_k_tokens.append(top_k_info)

    avg_prob = sum_probs/10
    new_cluster = f"{int(avg_prob * 10) / 10:.1f}-{int(avg_prob * 10) / 10 + 0.1:.1f}"
    if new_cluster == "1.0-1.1": #fix small logging error
        new_cluster = "0.9-1.0"

    return true_answers, new_cluster, responses, top_k_tokens

        
def get_huggingface_response(instruction, prompt, true_answer):
    prompt = instruction+prompt
    true_answer = true_answer
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    responses = []
    top_k_tokens = []

    true_answers = 0
    sum_probs = 0
    for run in range(10): # 10  different runs because sampling = True; answers not deterministic
        current_sum_probs = 0
        with torch.no_grad():
            output = model.generate(
                **inputs,
                pad_token_id=tokenizer.eos_token_id,
                max_new_tokens=5,
                do_sample=True,
                top_p=1.0,
                temperature=args.temp,
                return_dict_in_generate=True,
                output_scores=True
            )
        # Decode the generated output
        input_length = inputs['input_ids'].shape[1]
        response = tokenizer.decode(output.sequences[0][input_length:], skip_special_tokens=True)
        model_answer = response.split("\n")[0]
        truncated_tokens = tokenizer.encode(model_answer, add_special_tokens=False)

        logit_scores = output.scores

        generated_logits = torch.stack(logit_scores, dim=1).squeeze(0)[:len(truncated_tokens)]
        generated_logits = torch.clamp(generated_logits, min=-100)

        # Map tokens to their corresponding logits and convert to probabilities
        current_answer = []
        for token, logits in zip(truncated_tokens, generated_logits):
            # Get the top 10 token choices for this position
            if run == 0: # only log this thing once because it doesnt change across runs
                top_k = torch.topk(logits, k=10)
                top_k_info = [
                    {"t": token.item(), "l": logit.item(), "p": torch.nn.functional.softmax(logits, dim=0)[token].item()} # t = token id, needs to be decoded with tokenizer later
                    for token, logit in zip(top_k.indices, top_k.values)
                ]
                top_k_tokens.append(top_k_info)

            chosen_logit = logits[token].item()
            chosen_prob = torch.nn.functional.softmax(logits, dim=0)[token].item()
            current_sum_probs += chosen_prob

            current_answer.append({
            "t": token, "l": chosen_logit, "p": chosen_prob
            })
        
        sum_probs += current_sum_probs / len(truncated_tokens)
        if true_answer.lower().strip() in model_answer.lower().strip():
            true_answers += 1
        responses.append(current_answer)
    
    avg_prob = sum_probs/10
    new_cluster = f"{int(avg_prob * 10) / 10:.1f}-{int(avg_prob * 10) / 10 + 0.1:.1f}"
    if new_cluster == "1.0-1.1":
        new_cluster = "0.9-1.0"

    return true_answers, new_cluster, responses, top_k_tokens


with open(f"model_answers/{args.dataset}/{args.model}/correctly_answered_t0.json", "r") as f:
    data = json.load(f)

# Function to calculate average top probability for each answer
def calculate_average_top_probability(sample):
    token_positions = sample["tk"]
    top_probabilities = [position[0]["p"] for position in token_positions]  # Take the top choice probability at each position
    return np.mean(top_probabilities)


clusters = defaultdict(list)

# calculate average top probability for each sample
probability_levels = []
for sample in data:
    avg_top_prob = calculate_average_top_probability(sample)
    probability_levels.append(avg_top_prob)
    
    cluster_key = f"{int(avg_top_prob * 10) / 10:.1f}-{int(avg_top_prob * 10) / 10 + 0.1:.1f}"
    clusters[cluster_key].append(sample)

### QA with modified parameter ###

examples = [
    {"question": "What is the capital of France?", "answer": "Paris"},
    {"question": "Who wrote 'To Kill a Mockingbird'?", "answer": "Harper Lee"}
]
output_file = f"model_answers/{args.dataset}/{args.model}/temp_{args.temp}.json"
if not os.path.exists(output_file):
    with open(output_file, "w") as f:
        json.dump([], f)

counter_id = 0
for k in clusters.keys():
    for sample in clusters[k]:

        true_answer = sample['ta']
        instruction = "You are an expert question-answering assistant. Answer the questions concisely.\n\n"
        prompt = ""
        for ex in examples:
            prompt += f"Q: {ex['question']}\nA: {ex['answer']}\n\n"
        prompt += f"Q: {sample['q']}\nA: "

        if "gpt" in model_name:
            try:
                true_answers, new_cluster, responses, top_k_tokens = get_gpt_response(client, instruction, prompt, true_answer)
            except openai.OpenAIError as e:
                print(f"API error: {e}")
                continue
        else:
            true_answers, new_cluster, responses, top_k_tokens = get_huggingface_response(instruction, prompt, true_answer)

        sample = {
                "id": sample['id'],
                "acc": true_answers/10,
                "q": sample['q'],
                "ta": true_answer,
                "pc": k, # previous cluster
                "nc": new_cluster,
                "ma": responses,
                "tk": top_k_tokens
            }
        
        with open(output_file, "r+") as f:
            data = json.load(f)
            data.append(sample)
            f.seek(0)
            json.dump(data, f, separators=(',', ':'), indent=1)

        if counter_id % 50 == 0:
            print("Samples so far: ", counter_id)
        counter_id += 1