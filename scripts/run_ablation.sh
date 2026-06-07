#!/bin/bash
patience=10
gpu=0

# ==========================================
# Ablation Study
# ==========================================

# Models:
# --model ManiDF              # Full model
# --model ManiDF_wo_Step      # w/o Distortion Embedding (Stage 1)
# --model ManiDF_wo_Var       # w/o Distortion-weighted Aggregation (Stage 3)
# --model ManiDF_wo_Step_wo_Var  # w/o Both (Stage 1 + Stage 3)

for model in ManiDF_wo_Step ManiDF_wo_Var ManiDF_wo_Step_wo_Var
do
  for seed in 1 2 3
  do
    # PhysioNet
    python run.py \
    --dataset physionet --state 'def' --history 24 \
    --patience $patience --batch_size 32 --lr 1e-3 \
    --patch_size 8 --stride 8 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model $model

    # USHCN
    python run.py \
    --dataset ushcn --state 'def' --history 24 \
    --patience $patience --batch_size 32 --lr 1e-3 \
    --patch_size 24 --stride 24 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model $model

    # MIMIC
    python run.py \
    --dataset mimic --state 'def' --history 24 \
    --patience $patience --batch_size 32 --lr 5e-3 \
    --patch_size 8 --stride 8 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model $model

    # Activity
    python run.py \
    --dataset activity --state 'def' --history 3000 \
    --patience $patience --batch_size 32 --lr 5e-3 \
    --patch_size 300 --stride 300 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 32 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model $model
  done
done
