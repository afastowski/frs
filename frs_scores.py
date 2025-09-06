import json
import numpy as np
import os
import matplotlib.pyplot as plt

models = ["llama-3b", "llama-8b", "qwen-3b", "qwen-14b", "gpt"]
datasets = ["squad", "triviaqa", "hotpotqa"]


def frs(entropy, break_temp, d=1):
    base = (1 - entropy)**d * (break_temp + 1) - (entropy / (break_temp + 1))
    scaled_frs = (base + 1) / (base + 2)
    return scaled_frs


for dataset in datasets:
    for model in models:
        output_file = f"frs/{dataset}/{model}/frs_scores.json"
        if not os.path.exists(output_file):
            with open(output_file, "w") as f:
                json.dump([], f)

        with open(f"model_answers/{dataset}/{model}/breaking_temps_0.5.json", "r") as file:
            data = json.load(file)
            for sample in data:
                t_b = sample["breaking_t"]
                h = sample["raw_entropy"]
                if t_b == "inf":
                    #t_b = 2.0
                    frs_x = 1
                else:
                    frs_x = frs(h, t_b)

                entry = {
                    "q": sample["q"],
                    "ta": sample["ta"],
                    "breaking_t": t_b,
                    "raw_entropy": h,
                    "frs": frs_x
                }
                with open(output_file, "r+") as f:
                    out_data = json.load(f)
                    out_data.append(entry)
                    f.seek(0)
                    json.dump(out_data, f, separators=(',', ':'), indent=1)

