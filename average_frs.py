import json
import collections
import statistics


"""
Computes average FRS per model, for varying values of d (see Table 1).
"""

models = ["llama-3b", "llama-8b", "qwen-3b", "qwen-14b", "gpt"]
datasets = ["triviaqa", "squad", "hotpotqa"]

models_correct = {"llama-3b":"LLaMA-3b", "llama-8b":"LLaMA-8b", "qwen-3b":"Qwen-3b", "qwen-14b": "Qwen-14b", "gpt": "GPT-4o-mini"}
datasets_correct = {"squad": "SQuAD", "triviaqa":"TriviaQA", "hotpotqa": "HotpotQA"}

d=50

def frs(entropy, break_temp, d=1):
    base = (1 - entropy)**d * (break_temp + 1) - (entropy / (break_temp + 1))
    scaled_frs = (base + 1) / (base + 2)
    return scaled_frs

frs_by_model = collections.defaultdict(list)

for model in models:
    for dataset in datasets:
        try:
            with open(f"model_answers/{dataset}/{model}/breaking_temps_0.5.json", "r") as file:
                data = json.load(file)
                for sample in data:
                    t_b = sample["breaking_t"]
                    h = sample["raw_entropy"]
                    if t_b == "inf":
                        t_b = 2.0
                        frs_x = 1
                    else:
                        frs_x = frs(h, t_b, d=d)

                    frs_by_model[model].append(frs_x)
        except FileNotFoundError:
            print(f"Warning: File for {model} on {dataset} not found. Skipping.")

for model in frs_by_model:
    values = frs_by_model[model]
    n = len(values)

    avg_frs = statistics.mean(values)

    print(f"Model: {model}")
    print(f"${avg_frs:.3f}$")