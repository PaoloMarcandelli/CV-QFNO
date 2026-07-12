#!/bin/bash
# Runs FNO, QFNO, CV-QFNO for Burgers' and heat equation across 4 seeds.

SEEDS=(0 11 22 33)
MODELS=(classical qubit cv)
PROBLEMS=(--burger --heat)

for problem in "${PROBLEMS[@]}"; do
    for model in "${MODELS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            echo "========================================"
            echo "Problem: $problem | Model: $model | Seed: $seed"
            echo "========================================"
            python FNO_train.py --model "$model" "$problem" --seed "$seed"
        done
    done
done

echo "All runs completed."
