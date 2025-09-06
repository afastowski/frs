import json
import os

"""
Calculates breaking temperatures t_b for all models and datasets.
"""
models = ["llama-3b", "llama-8b", "qwen-3b", "qwen-14b", "gpt"]
dataset = "squad"

t_b_threshold = 0.5 # accuracy under threshold considered "broken answer"

for model in models:
    print("Currently processing ", model)

    with open(f"model_answers/{dataset}/{model}/raw_logit_entropy.json", "r") as file:
        entropies = json.load(file)

    entropy_dict = {item["id"]: item["entropy"] for item in entropies}

    temps = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
    matched_samples = []

    output_file = f"model_answers/{dataset}/{model}/breaking_temps_{t_b_threshold}.json"
    if not os.path.exists(output_file):
        with open(output_file, "w") as g:
            json.dump([], g)

    # first get the samples that did not break even at t = 2.0. for them, set t_b to inf.
    with open(f"model_answers/{dataset}/{model}/temp_2.0.json") as f:
        data = json.load(f)
        for sample in data:
            if sample["acc"] >= t_b_threshold:
                matched_samples.append(sample["id"])
                entry = {
                        "id": sample["id"],
                        "q": sample["q"],
                        "ta": sample["ta"],
                        "acc": sample["acc"],
                        "breaking_t": "inf", # if there is no t_b, we set t_b to inf
                        "raw_entropy": entropy_dict[sample["id"]]
                    }
                with open(output_file, "r+") as g:
                        data = json.load(g)
                        data.append(entry)
                        g.seek(0)
                        json.dump(data, g, separators=(',', ':'), indent=1)

    for t in temps:
        with open(f"model_answers/{dataset}/{model}/temp_{t}.json") as f:
            data = json.load(f)
            for sample in data:
                if sample["acc"] < t_b_threshold and sample["id"] not in matched_samples:
                    matched_samples.append(sample["id"])
                    entry = {
                        "id": sample["id"],
                        "q": sample["q"],
                        "ta": sample["ta"],
                        "acc": sample["acc"],
                        "breaking_t": t,
                        "raw_entropy": entropy_dict[sample["id"]]
                    }

                    with open(output_file, "r+") as g:
                        data = json.load(g)
                        data.append(entry)
                        g.seek(0)
                        json.dump(data, g, separators=(',', ':'), indent=1)