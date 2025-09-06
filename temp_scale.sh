#!/bin/bash

MODELS=("llama-3b" "llama-8b" "qwen-3b" "qwen-14b" "gpt")
TEMPS=(0.2 0.4 0.6 0.8 1.0 1.2 1.4 1.6 1.8 2.0)
DATASETS=("squad" "triviaqa" "hotpotqa")

# Loop over models and temperatures
for MODEL in "${MODELS[@]}"; do
    for DS in "${DATASETS[@]}"; do
        for TEMP in "${TEMPS[@]}"; do
            echo "Running: python3 modify_temp.py -m $MODEL -d $DS -t $TEMP -g 2"
            python3 modify_temp.py -m "$MODEL" -d "$DS" -t "$TEMP" -g 2
        done
    done
done