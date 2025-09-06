import json
import os
from collections import defaultdict, Counter
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

"""
Analysis over robust question types (see Fig. 5).
"""

model_path = "fact_analysis/classifier"

model = AutoModelForSequenceClassification.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

models = ["llama-3b", "llama-8b", "qwen-3b", "qwen-14b", "gpt"]
datasets = ["squad", "triviaqa", "hotpotqa"]

def classify_question(question: str):
    inputs = tokenizer(question, return_tensors="pt", truncation=True, padding=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}  # Move inputs to correct device
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits
    predicted_class = torch.argmax(logits, dim=1).item()

    # These are the TREC coarse classes
    label_names = ["DESC", "ENTY", "ABBR", "HUM", "LOC", "NUM"]
    return label_names[predicted_class]


def frs(entropy, break_temp):
    base = (1 - entropy) * (break_temp + 1) - (entropy / (break_temp + 1))
    scaled_frs = (base + 1) / (base + 2)
    return scaled_frs


def get_fact_analysis():
    for model in models:
        output_file = f"fact_analysis/{model}/fact_analysis_distilbert.json"
        if not os.path.exists(output_file):
            with open(output_file, "w") as f:
                json.dump([], f)

        for dataset in datasets:
            print("Processing", model, dataset)

            with open(f"model_answers/{dataset}/{model}/breaking_temps_0.5_new.json", "r") as file:
                data = json.load(file)
                for sample in data:
                    t_b = sample["breaking_t"]
                    h = sample["raw_entropy"]
                    if t_b == "inf":
                        t_b = 2.0
                        frs_x = 1
                    else:
                        frs_x = frs(h, t_b)

                    question = sample["q"]
                    topic = classify_question(question)
                    entry = {
                        "id": sample["id"],
                        "ds": dataset,
                        "frs": frs_x,
                        "type": topic,
                        "q": question,
                        "ta": sample["ta"],
                        "acc": sample["acc"]
                    }
                    with open(output_file, "r+") as f:
                        out_data = json.load(f)
                        out_data.append(entry)
                        f.seek(0)
                        json.dump(out_data, f, separators=(',', ':'), indent=1)


def get_statistic():
    results = {}

    for model in models:
        with open(f"fact_analysis/{model}/fact_analysis_distilbert.json", "r") as file:
            data = json.load(file)

        data_sorted = sorted(data, key=lambda x: x["frs"], reverse=True)

        # Extract top 1000 highest and lowest FRS samples
        top_100_high = data_sorted[:1000]  # First 1000 (highest)
        top_100_low = data_sorted[-1000:]  # Last 1000 (lowest)

        top_data = top_100_low + top_100_high
        
        def compute_type_statistics(samples):
            type_counts = defaultdict(int)

            for sample in samples:
                type_counts[sample["type"]] += 1

            stats = dict(Counter(d["type"] for d in top_data))
            print(type_counts)
            #total = sum(type_counts.values())
            #return {k: (v / total) * 100 for k, v in type_counts.items()} if total > 0 else {}
            return {k: (v / stats[k]) * 100 for k, v in type_counts.items()}

        high_frs_stats = compute_type_statistics(top_100_high)
        low_frs_stats = compute_type_statistics(top_100_low)

        results[model] = {
            "top_100_high_frs": high_frs_stats,
            "top_100_low_frs": low_frs_stats
        }

        print(f"\nModel: {model}")
        #print("Highest FRS:", high_frs_stats)
        #print("Lowest FRS:", low_frs_stats)


#get_fact_analysis()
get_statistic()