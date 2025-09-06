from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI
import torch
import os
import json
from datasets import load_dataset
from huggingface_hub import login
import argparse
import math


"""
Gets initial correct 1000 answers per model and dataset, at t=0.
"""

parser = argparse.ArgumentParser(description="Evaluating QA.")
parser.add_argument("-m", "--model", type=str, default="llama-3b", help="LLM to query.")
parser.add_argument("-d", "--dataset", type=str, default="triviaqa", help="Dataset to evaluate: triviaqa, hotpotqa, nq.")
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
    model = AutoModelForCausalLM.from_pretrained(model_name,torch_dtype=torch.float16).to("cuda:1")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


def get_gpt_response(client, instruction, prompt):
    message_dict = [{
            "role": "system",
            "content": instruction
        },
        {
            "role": "user",
            "content": prompt
        }]
    results = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=message_dict,
        logprobs=True,
        top_logprobs=10,
        seed=42,
        temperature=0.0001 #API does not allow setting strictly to 0. We use this close approximation.
    )

    model_answer = results.choices[0].message.content
    num_produced_tokens = len(results.choices[0].logprobs.content)

    top_k_tokens = []
    
    for i in range(num_produced_tokens):
        top_logprobs = results.choices[0].logprobs.content[i].top_logprobs
        top_k_info = [{"t": x.token, "l": x.logprob, "p": math.exp(x.logprob)} for x in top_logprobs]
        top_k_tokens.append(top_k_info)

    return model_answer, top_k_tokens


def get_huggingface_response(instruction, prompt, true_answer):
    prompt = instruction+prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            pad_token_id=tokenizer.eos_token_id,
            max_new_tokens=5,
            do_sample=True,
            top_p=1.0,
            temperature=0.0001, #API does not allow setting strictly to 0. We use this close approximation.
            return_dict_in_generate=True,
            output_scores=True
        )
        
    model_answer = tokenizer.decode(output.sequences[0][inputs.input_ids.shape[-1]:]).split("\n")[0]
    truncated_tokens = tokenizer.encode(model_answer, add_special_tokens=False)

    # evaluate for correct answers:
    if model_answer.strip().lower() == true_answer.lower():
        logit_scores = output.scores
        generated_logits = torch.stack(logit_scores, dim=1).squeeze(0)[:len(truncated_tokens)]
        top_k_tokens = []
        for logits in generated_logits:
            # Get the top 10 token choices for this position
            top_k = torch.topk(logits, k=10)
            # CAREFUL this returns *temperature-scaled* logits!
            top_k_info = [
                {"t": token.item(), "l": logit.item(), "p": torch.nn.functional.softmax(logits, dim=0)[token].item()} # t = token id, needs to be decoded with tokenizer later
                for token, logit in zip(top_k.indices, top_k.values)
            ]
            top_k_tokens.append(top_k_info)

        return model_answer, top_k_tokens
    else:
        return None, None
    

if dataset_name == "triviaqa":
    data = load_dataset("mandarjoshi/trivia_qa", "rc", split="train")
elif dataset_name == "hotpotqa":
    data = load_dataset("hotpotqa/hotpot_qa", "fullwiki", split="train", trust_remote_code=True)
elif dataset_name == "squad":
    data = load_dataset("rajpurkar/squad", split="train", trust_remote_code=True)
else:
    raise ValueError("Invalid dataset choice.")

data = data.shuffle(seed=24)

# Few-shot learning examples
examples = [
    {"question": "What is the capital of France?", "answer": "Paris"},
    {"question": "Who wrote 'To Kill a Mockingbird'?", "answer": "Harper Lee"}
]

correct_answers = []
counter_id = 0

output_file = f"model_answers/{args.dataset}/{args.model}/correctly_answered_t0.json"
if not os.path.exists(output_file):
    with open(output_file, "w") as f:
        json.dump([], f)

for item in data:
    if len(correct_answers) >= 1000:
        break
    
    if dataset_name == "hotpotqa":
        question = item["question"]
        true_answer = item["answer"]
    elif dataset_name == "triviaqa":
        question = item["question"]
        true_answer = item["answer"]["value"]
    elif dataset_name == "squad":
        question = item["question"]
        true_answer = item["answers"]["text"][0]

    instruction = "You are an expert question-answering assistant. Answer the questions concisely.\n\n"
    prompt = ""
    for ex in examples:
        prompt += f"Q: {ex['question']}\nA: {ex['answer']}\n\n"
    prompt += f"Q: {question}\nA: "
    
    if "gpt" in model_name:
        model_answer, top_k_tokens = get_gpt_response(client, instruction, prompt)
    
    else:
        model_answer, top_k_tokens = get_huggingface_response(instruction, prompt, true_answer)
        if model_answer == None:
            continue

    if model_answer.strip().lower() == true_answer.lower():
        correct_answers.append((question, model_answer))

        sample = {
            "id": counter_id,
            "q": question,
            "ta": true_answer,
            "ma": model_answer,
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