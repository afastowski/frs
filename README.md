## From Confidence to Collapse in LLM Factual Robustness

This repository contains code from the paper ["From Confidence to Collapse in LLM Factual Robustness"](https://arxiv.org/pdf/2508.16267), accepted at [EMNLP Findings, 2025](https://2025.emnlp.org).

### About

We introduce a principled approach to measure LLMs' **factual robustness** from the perspective of the generation process by analyzing token distribution **entropy** in combination with **temperature scaling sensitivity**. These two factors build the **Factual Robustness Score (FRS)**, a novel metric which quantifies the stability of a fact against perturbations in decoding conditions, given its initial uncertainty.

![FRS](frs_plot.png)

### Setup

Our experiments include the models GPT-4o-mini, LLaMA-3.2-3B, LLaMA-3.1-8B, Qwen-2.5-3B and Qwen-2.5-14B. For using the GPT model, you will need an OpenAI API key. For LLaMA and Qwen, you will need a huggingface account.

Before running the code, you need to set the following environment variables:

- ```OPENAI_ORG``` (OpenAI organization token)
- ```OPENAI_KEY``` (OpenAI API key)
- ```HF_TOKEN``` (huggingface account token)

### How to run

- ```get_correct_answers.py```: Gets initial correct 1000 answers per model and dataset, at t=0. Files are saved into ```/model_answers``` as ```correctly_answered_t0.json```.

- ```compute_entropy.py```: Computes the entropies of correct answers per model and dataset. Files are saved into ```/model_answers``` as ```raw_logit_entropy.json```.

- ```modify_temp.py```: Evaluates models at different temperature levels, using previously correctly answered questions. Can also be run with ```temp_scale.sh```. Files are saved into ```/model_answers``` as ```temp_{args.temp}.json```.

- ```get_breaking_temps.py```: Calculates breaking temperatures $t_b$ for all models and datasets.  FIles are saved into ```/model_answers``` as ```breaking_temps_{t_b_threshold}.json```.

- ```frs_scores.py```: Computes FRS for all models and datasets. Files are saved into ```/frs```as ```frs_scores.json```.

- ```average_frs.py```: Computes average FRS per model, for varying values of $d$ (see Table 1).

- ```question_classifier.py```: Fine-tunes DistilBERT on the TREC dataset to classify question types (see section 5.3). Saves the model into ```/fact_analysis/classifier```. We could not release the trained model publicly due to GitHub's file size limitations.

- ```fact_analysis.py```: Uses the fine-tuned model to provide an analysis over robust question types (see Fig. 5).

- Code for all plots can be found in ```/plots```.

### Citation

If you find our work useful, please cite our paper:

```
@inproceedings{
fastowski2025from,
title={From Confidence to Collapse in {LLM} Factual Robustness},
author={Alina Fastowski and Bardh Prenkaj and Gjergji Kasneci},
booktitle={The 2025 Conference on Empirical Methods in Natural Language Processing},
year={2025},
url={https://openreview.net/forum?id=r17fkWB2QM}
}
```