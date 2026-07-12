#!/bin/bash
# Runs FNO, Q-FNO, CV-FNO on 2D tasks across 4 seeds.
# Usage:
#   bash run_multiseed_2d.sh                        # navierstokes only
#   bash run_multiseed_2d.sh navierstokes darcyflow  # both tasks

SEEDS=(0 11 22 33)
MODELS=(classical qubit cv)
TASKS=("${@:-navierstokes}")

# Parametri Navier-Stokes (identici ai run precedenti: ntrain=25, sub=4 → 64x64)
NS_NTRAIN=25
NS_NTEST=5
NS_EPOCHS=100
NS_WIDTH=20
NS_MODES=12
NS_BSIZE=5      # batch_size=5, 5 batch/epoca

# Parametri Darcy flow (identici ai run precedenti: ntrain=400, bsize=5→batch=5, sub=5 su s=421→85×85)
# IMPORTANTE: bsize=5 con ntrain=400 → 80 batch/epoca (come nel run originale)
# NON usare bsize=20 (darebbe solo 20 batch/epoca → 4x meno step di gradiente)
DARCY_NTRAIN=400
DARCY_NTEST=50
DARCY_EPOCHS=150
DARCY_WIDTH=40
DARCY_MODES=12
DARCY_BSIZE=5   # batch_size=5 (default originale!) → 80 batch/epoca su ntrain=400
DARCY_SUB=5     # darcy_2d_N500_s421.mat con sub=5 → 85×85 (identico al run originale)
                # NECESSARIO: sub=5 permette di testare la resolution invariance 85→421

for task in "${TASKS[@]}"; do
    for model in "${MODELS[@]}"; do
        for seed in "${SEEDS[@]}"; do
            echo "========================================"
            echo "Task: $task | Model: $model | Seed: $seed"
            echo "========================================"
            if [ "$task" = "navierstokes" ]; then
                python train2d_FNO.py "$model" --task "$task" --seed "$seed" \
                    --ntrain $NS_NTRAIN --ntest $NS_NTEST --epochs $NS_EPOCHS \
                    --width $NS_WIDTH   --modes $NS_MODES  --bsize $NS_BSIZE
            else
                python train2d_FNO.py "$model" --task "$task" --seed "$seed" \
                    --ntrain $DARCY_NTRAIN --ntest $DARCY_NTEST --epochs $DARCY_EPOCHS \
                    --width $DARCY_WIDTH   --modes $DARCY_MODES  --bsize $DARCY_BSIZE \
                    --sub   $DARCY_SUB
            fi
        done
    done
done

echo "All runs completed."
