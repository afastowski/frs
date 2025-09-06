import matplotlib.pyplot as plt
import numpy as np
import json
from collections import defaultdict

"""
For plotting Fig. 2.
"""

probability_ranges = ["[0.0,0.1)","[0.1, 0.2)","[0.2, 0.3)","[0.3, 0.4)","[0.4, 0.5)","[0.5,0.6)","[0.6,0.7)","[0.7,0.8)","[0.8,0.9)","[0.9,1.0]"]
ds = "triviaqa"

def calculate_average_top_probability(sample):
    token_positions = sample["tk"]
    top_probabilities = [position[0]["p"] for position in token_positions]  # Take the top choice probability at each position
    return np.mean(top_probabilities)

def count_clusters(dataset, model, temp):
    ranges = ["0.0-0.1", "0.1-0.2", "0.2-0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-0.9", "0.9-1.0"]
    if temp != 0.0:
        with open(f"model_answers/{dataset}/{model}/temp_{temp}.json", "r") as f:
            data = json.load(f)
            nc_count = defaultdict(int)
            for sample in data:
                nc = sample['nc']
                if nc == "1.0-1.1":
                    nc = "0.9-1.0"
                nc_count[nc] += 1
            
            counts = []
            for r in ranges:
                count = nc_count.get(r, 0)
                counts.append(count)
            return counts
        
    else:
        with open(f"model_answers/{dataset}/{model}/correctly_answered_t0.json", "r") as f:
            data = json.load(f)
            clusters = defaultdict(int)
            for sample in data:
                avg_top_prob = calculate_average_top_probability(sample)
                cluster_key = f"{int(avg_top_prob * 10) / 10:.1f}-{int(avg_top_prob * 10) / 10 + 0.1:.1f}"
                if avg_top_prob == 1.0:
                    cluster_key = "0.9-1.0"
                clusters[cluster_key] += 1


            counts = []
            for r in ranges:
                count = clusters.get(r, 0)
                counts.append(count)
            return counts
 

fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
axes = axes.flatten()

bar_width = 0.18

x = np.arange(len(probability_ranges))

axes[0].bar(x - 2*bar_width, count_clusters(ds, "llama-3b", 0.0), width=bar_width, label="LLaMA-3.2-3B")
axes[0].bar(x - 1*bar_width, count_clusters(ds, "llama-8b", 0.0), width=bar_width, label="LLaMA-3.1-8B")
axes[0].bar(x, count_clusters(ds, "qwen-3b", 0.0), width=bar_width, label="Qwen-2.5-3B")
axes[0].bar(x + 1*bar_width, count_clusters(ds, "qwen-14b", 0.0), width=bar_width, label="Qwen-2.5-14B")
axes[0].bar(x + 2*bar_width, count_clusters(ds, "gpt", 0.0), width=bar_width, label="GPT-4o-mini")
axes[0].set_title("t=0.0")
axes[0].set_ylabel("Number of Samples")
axes[0].set_xticks(x)
axes[0].set_xticklabels(probability_ranges)
axes[0].grid(axis="y", linestyle="--", alpha=0.6)
axes[0].legend(loc="upper left", fontsize="small")
axes[0].tick_params(axis='x', labelrotation=45)


axes[1].bar(x - 1.5*bar_width, count_clusters(ds, "llama-3b", 1.0), width=bar_width, label="LLaMA-3.2-3B")
axes[1].bar(x - 0.5*bar_width, count_clusters(ds, "llama-8b", 1.0), width=bar_width, label="LLaMA-3.1-8B")
axes[1].bar(x + 0.5*bar_width, count_clusters(ds, "qwen-3b", 1.0), width=bar_width, label="Qwen-2.5-3B")
axes[1].bar(x + 1.5*bar_width, count_clusters(ds, "qwen-14b", 1.0), width=bar_width, label="Qwen-2.5-14B")
axes[1].bar(x + 2*bar_width, count_clusters(ds, "gpt", 1.0), width=bar_width, label="GPT-4o-mini")
axes[1].set_title("t=1.0")
axes[1].set_xlabel("Certainty Bin")
axes[1].set_xticks(x)
axes[1].set_xticklabels(probability_ranges)
axes[1].grid(axis="y", linestyle="--", alpha=0.6)
axes[1].legend(loc="upper left", fontsize="small")
axes[1].tick_params(axis='x', labelrotation=45)


axes[2].bar(x - 1.5*bar_width, count_clusters(ds, "llama-3b", 2.0), width=bar_width, label="LLaMA-3.2-3B")
axes[2].bar(x - 0.5*bar_width, count_clusters(ds, "llama-8b", 2.0), width=bar_width, label="LLaMA-3.1-8B")
axes[2].bar(x + 0.5*bar_width, count_clusters(ds, "qwen-3b", 2.0), width=bar_width, label="Qwen-2.5-3B")
axes[2].bar(x + 1.5*bar_width, count_clusters(ds, "qwen-14b", 2.0), width=bar_width, label="Qwen-2.5-14B")
axes[2].bar(x + 2*bar_width, count_clusters(ds, "gpt", 2.0), width=bar_width, label="GPT-4o-mini")
axes[2].set_title("t=2.0")
axes[2].set_xticks(x)
axes[2].set_xticklabels(probability_ranges)
axes[2].grid(axis="y", linestyle="--", alpha=0.6)
axes[2].legend(loc="upper left", fontsize="small")
axes[2].tick_params(axis='x', labelrotation=45)

plt.tight_layout(rect=[0, 0, 1, 1])
plt.show()

plt.savefig(f"plots/temp/temp_{ds}_certainties.pdf")

