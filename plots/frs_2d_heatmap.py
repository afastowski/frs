import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

models = ["llama-3b", "llama-8b", "qwen-3b", "qwen-14b", "gpt"]
dataset = "squad"

models_correct = {"llama-3b": "LLaMA-3b", "llama-8b": "LLaMA-8b", "qwen-3b": "Qwen-3b", "qwen-14b": "Qwen-14b", "gpt": "GPT-4o-mini"}
datasets_correct = {"squad": "SQuAD", "triviaqa": "TriviaQA", "hotpotqa": "HotpotQA"}

d=1

def frs(entropy, break_temp, d=1):
    base = (1 - entropy)**d * (break_temp + 1) - (entropy / (break_temp + 1))
    scaled_frs = (base + 1) / (base + 2)
    return scaled_frs

fig, axes = plt.subplots(1, 5, figsize=(30, 6))

t_b_bins = np.linspace(0, 2.0, 12)
t_b_bin_centers = (t_b_bins[:-1] + t_b_bins[1:]) / 2
H_bins = np.linspace(0, 1, len(t_b_bins))


for i, model in enumerate(models):
    ax = axes[i]

    H_values = []
    t_b_values = []
    frs_scores = []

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
                    frs_x = frs(h, t_b, d)
                
                H_values.append(h)
                t_b_values.append(t_b)
                frs_scores.append(frs_x)

        H_values = np.array(H_values)
        t_b_values = np.array(t_b_values)
        frs_scores = np.array(frs_scores)

        heatmap, xedges, yedges = np.histogram2d(H_values, t_b_values, bins=[H_bins, t_b_bins], weights=frs_scores)
        counts, _, _ = np.histogram2d(H_values, t_b_values, bins=[H_bins, t_b_bins])
        
        heatmap = np.divide(heatmap, counts, out=np.zeros_like(heatmap), where=counts != 0)
        
        heatmap = np.ma.masked_where(counts == 0, heatmap)
        
        cax = ax.imshow(heatmap.T, origin='lower', aspect='auto', 
                        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]], 
                        cmap="viridis", norm=mcolors.Normalize(vmin=0, vmax=1))
        
        ax.set_xlabel(r"$H$", fontsize=20)
        ax.set_ylabel(r"$t_b$", fontsize=20)
        ax.set_title(models_correct[model], fontsize=20)
        ax.set_yticks(t_b_bin_centers, fontsize=16)
        ax.set_yticklabels([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0], fontsize=16)
        ax.tick_params(axis='x', labelsize=16)
    
    except FileNotFoundError:
        ax.set_title(models_correct[model] + " (No Data)")
        print(f"Warning: File for {model} on {dataset} not found. Skipping.")

fig.subplots_adjust(left=0.05, right=0.95, bottom=0.15, top=0.85)
cbar_ax = fig.add_axes([0.96, 0.2, 0.01, 0.6])
cbar = fig.colorbar(cax, cax=cbar_ax)
cbar.set_label("FRS", fontsize=18)
cbar.ax.tick_params(labelsize=16)

fig.suptitle(f"{datasets_correct[dataset]}, $d={d}$", fontsize=22)

plt.savefig(f"plots/frs/frs_2d_d{d}_{dataset}.pdf")
