import json
import argparse
import os
import math

"""
Computes the entropies of correct answers per model and dataset.
"""

parser = argparse.ArgumentParser(description="Computing entropy of raw logits.")
parser.add_argument("-m", "--model", type=str, default="llama-3b", help="LLM to query.")
parser.add_argument("-d", "--dataset", type=str, default="triviaqa", help="Dataset to evaluate: triviaqa, hotpotqa, nq.")

args = parser.parse_args()

def shannon_entropy(logits):
    scale_factor = 1
    if args.model != "gpt":
        scale_factor = 0.0001 # Multiplying by 0.0001 to get back to the raw logits (huggingface API returns temperature-scaled tokens, here t=0.0001)
    exp_logits = [math.exp(l*scale_factor) for l in logits]
    sum_exp_logits = sum(exp_logits)
    probabilities = [x / sum_exp_logits for x in exp_logits]
    
    # Compute entropy
    entropy = -sum(p * math.log10(p) for p in probabilities if p > 0)
    return entropy


with open(f"model_answers/{args.dataset}/{args.model}/correctly_answered_t0.json", "r") as g:
    data = json.load(g)

    output_file = f"model_answers/{args.dataset}/{args.model}/raw_logit_entropy.json"
    if not os.path.exists(output_file):
        with open(output_file, "w") as f:
            json.dump([], f)

    for sample in data:
        id = sample["id"]
        topk = sample["tk"]  # list of lists of top-10-token choices for each position
        
        position_entropies = []
        for position in topk:
            logits = [token["l"] for token in position]
            entropy = shannon_entropy(logits)
            position_entropies.append(entropy)
        
        # Compute average entropy over all positions
        avg_entropy = sum(position_entropies) / len(position_entropies) if position_entropies else 0
        entry = {
            "id": sample["id"],
            "q": sample["q"],
            "ta": sample["ta"],
            "entropy": avg_entropy
        }
        with open(output_file, "r+") as f:
            data = json.load(f)
            data.append(entry)
            f.seek(0)
            json.dump(data, f, separators=(',', ':'), indent=1)