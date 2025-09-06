import matplotlib.pyplot as plt
import numpy as np

temperatures = np.linspace(0.0, 2.0, 11)

data = {
    'SQuAD': {
        'LLaMA 3b':     [1.000, 0.939, 0.867, 0.796, 0.715, 0.638, 0.550, 0.468, 0.411, 0.339, 0.299],
        'LLaMA-8b':     [1.000, 0.953, 0.904, 0.840, 0.781, 0.703, 0.629, 0.548, 0.483, 0.415, 0.367],
        'Qwen-3b':      [1.000, 0.952, 0.907, 0.855, 0.804, 0.753, 0.703, 0.648, 0.606, 0.546, 0.514],
        'Qwen-14b':     [1.000, 0.978, 0.950, 0.906, 0.894, 0.863, 0.828, 0.797, 0.759, 0.729, 0.676],
        'GPT-4o-mini':  [1.000, 0.934, 0.924, 0.917, 0.909, 0.899, 0.884, 0.854, 0.838, 0.762, 0.699],
    },

        'TriviaQA': {
        'LLaMA 3b':     [1.000, 0.969, 0.934, 0.894, 0.832, 0.755, 0.664, 0.587, 0.505, 0.426, 0.347],
        'LLaMA-8b':     [1.000, 0.986, 0.962, 0.931, 0.897, 0.843, 0.791, 0.714, 0.641, 0.568, 0.489],
        'Qwen-3b':      [1.000, 0.971, 0.939, 0.898, 0.854, 0.798, 0.749, 0.699, 0.638, 0.590, 0.550],
        'Qwen-14b':     [1.000, 0.991, 0.981, 0.972, 0.957, 0.942, 0.927, 0.905, 0.883, 0.858, 0.821],
        'GPT-4o-mini':  [1.000, 0.974, 0.968, 0.961, 0.953, 0.941, 0.924, 0.908, 0.878, 0.823, 0.758],
    }, 
    'HotpotQA': {
        'LLaMA 3b':     [1.000, 0.938, 0.866, 0.784, 0.701, 0.597, 0.509, 0.430, 0.343, 0.284, 0.231],
        'LLaMA-8b':     [1.000, 0.951, 0.904, 0.836, 0.763, 0.686, 0.603, 0.521, 0.447, 0.374, 0.312],
        'Qwen-3b':      [1.000, 0.956, 0.911, 0.857, 0.800, 0.750, 0.693, 0.634, 0.582, 0.526, 0.481],
        'Qwen-14b':     [1.000, 0.988, 0.967, 0.939, 0.900, 0.879, 0.851, 0.818, 0.774, 0.740, 0.703],
        'GPT-4o-mini':  [1.000, 0.911, 0.899, 0.884, 0.874, 0.858, 0.832, 0.804, 0.770, 0.716, 0.644],
    },
}


markers = {
    'LLaMA 3b': 'o',
    'LLaMA-8b': 's',
    'Qwen-3b': 'd',
    'Qwen-14b': '^',
    'GPT-4o-mini': 'v'
}

fig, axes = plt.subplots(1, 3, figsize=(12, 2.5), sharey=True)

for i, (dataset, ax) in enumerate(zip(data, axes)):
    for model in data[dataset]:
        ax.plot(
            temperatures,
            data[dataset][model],
            label=model if i == 0 else None,  # Only show legend once
            #color=colors[model],
            marker=markers[model],
            linewidth=1.5,
            markersize=4
        )
    ax.set_title(dataset)
    if i == 1:
        ax.set_xlabel("Temperature $t$")
    if i == 0:
        ax.set_ylabel("Accuracy")
        ax.legend(loc="lower left", fontsize=9)
    ax.grid(True)

plt.tight_layout()
plt.savefig("plots/temp/temp_vs_acc_all.pdf")
