import json
import matplotlib.pyplot as plt
import numpy as np
import os
from scipy.stats import pearsonr

models = ["llama-3b", "llama-8b", "qwen-3b", "qwen-14b", "gpt"]
datasets = ["squad", "triviaqa", "hotpotqa"]

models_correct = {
    "llama-3b": "LLaMA-3b",
    "llama-8b": "LLaMA-8b",
    "qwen-3b": "Qwen-3b",
    "qwen-14b": "Qwen-14b",
    "gpt": "GPT-4o-mini"
}
datasets_correct = {
    "squad": "SQuAD",
    "triviaqa": "TriviaQA",
    "hotpotqa": "HotpotQA"
}

model_data = {dataset: {model: {} for model in models} for dataset in datasets}

def generate_plot():
    for dataset in datasets:
        for model in models:
            file_path = f"model_answers/{dataset}/{model}/breaking_temps_0.5_new.json"

            if not os.path.exists(file_path):
                print(f"Warning: File not found for {model} in {dataset}")
                continue

            with open(file_path, "r") as file:
                data = json.load(file)

            breaking_t_values = {}
            for entry in data:
                bt = entry["breaking_t"]
                entropy = entry["raw_entropy"]

                if bt == "inf":
                    continue
                breaking_t_values.setdefault(bt, []).append(entropy)

            model_data[dataset][model]["bt_keys"] = sorted(breaking_t_values.keys())
            model_data[dataset][model]["avg_entropies"] = [
                np.mean(breaking_t_values[bt]) for bt in model_data[dataset][model]["bt_keys"]
            ]

    # Marker styles
    markers = {
        'llama-3b': 'o',
        'llama-8b': 's',
        'qwen-3b': 'd',
        'qwen-14b': '^',
        'gpt': 'v'
    }

    fig, axes = plt.subplots(3, 2, figsize=(8, 8), sharey='row')

    for i, dataset in enumerate(datasets):
        ax = axes[i][0]
        x_labels = sorted(set(bt for model in model_data[dataset].values() for bt in model.get("bt_keys", [])))
        x_positions = np.arange(len(x_labels))

        for model in models:
            if "bt_keys" in model_data[dataset][model]:
                x_pos_model = [x_labels.index(bt) for bt in model_data[dataset][model]["bt_keys"]]
                y_vals = model_data[dataset][model]["avg_entropies"]

                ax.plot(
                    x_pos_model,
                    y_vals,
                    marker=markers[model],
                    linewidth=2,
                    label=models_correct[model],
                )

        ax.set_title(f"{datasets_correct[dataset]}", fontsize=12)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(x_labels)
        ax.grid(axis="y", linestyle="--", alpha=0.6)

    axes[0][0].set_ylabel("Average Initial Entropy")
    axes[1][0].set_ylabel("Average Initial Entropy")
    axes[2][0].set_ylabel("Average Initial Entropy")
    axes[2][0].set_xlabel("$t_b$", fontsize=12)
    axes[0][0].legend(loc="upper right", fontsize="small")

    for i in range(3):
        axes[i][1].axis("off")

    plt.tight_layout()
    plt.savefig("plots/frs/entropy_vs_break_temp_lines_only.pdf")


def generate_correlation_latex_tables(ds="squad"):
    base_path="model_answers"
    latex_tables = {}

    for dataset in datasets:
        rows = []
        for model in models:
            file_path = f"{base_path}/{dataset}/{model}/breaking_temps_0.5_new.json"
            if not os.path.exists(file_path):
                corr_str = "N/A"
            else:
                with open(file_path, "r") as file:
                    data = json.load(file)
                bts = []
                entropies = []
                for entry in data:
                    bt = entry["breaking_t"]
                    if bt == "inf":
                        continue
                    bts.append(float(bt))
                    entropies.append(entry["raw_entropy"])
                if len(bts) > 1:
                    corr, _ = pearsonr(entropies, bts)
                    corr_str = f"{corr:.3f}"
                else:
                    corr_str = "N/A"
            rows.append(f"{models_correct[model]} & {corr_str} \\\\")

        latex_code = f"""
            \\begin{{table}}[h]
            \\centering
            \\tiny
            \\begin{{tabular}}{{lr}}
            \\toprule
            \\textbf{{Model}} & \\textbf{{Pearson $r$}} \\\\
            \\midrule
            {chr(10).join(rows)}
            \\end{{tabular}}
            \\caption{{Pearson correlation between initial entropy and breaking temperature for {datasets_correct[dataset]}.}}
            \\label{{tab:entropy_correlation_{dataset}}}
            \\end{{table}}
            """.strip()
        latex_tables[dataset] = latex_code

    return latex_tables[ds]

generate_plot()
#print(generate_correlation_latex_tables("hotpotqa"))