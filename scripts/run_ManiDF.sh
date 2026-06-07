#!/bin/bash
patience=10
gpu=0

# ==========================================
# ManiDF - Full Model
# ==========================================

# PhysioNet
for seed in 1 2 3
do
    python run.py \
    --dataset physionet --state 'def' --history 24 \
    --patience $patience --batch_size 32 --lr 1e-3 \
    --patch_size 8 --stride 8 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model ManiDF
done

# USHCN
for seed in 1 2 3
do
    python run.py \
    --dataset ushcn --state 'def' --history 24 \
    --patience $patience --batch_size 32 --lr 1e-3 \
    --patch_size 24 --stride 24 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model ManiDF
done

# MIMIC
for seed in 1 2 3
do
    python run.py \
    --dataset mimic --state 'def' --history 24 \
    --patience $patience --batch_size 32 --lr 5e-3 \
    --patch_size 8 --stride 8 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model ManiDF
done

# Activity
for seed in 1 2 3
do
    python run.py \
    --dataset activity --state 'def' --history 3000 \
    --patience $patience --batch_size 32 --lr 5e-3 \
    --patch_size 300 --stride 300 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 32 \
    --outlayer Linear --seed $seed --gpu $gpu \
    --model ManiDF
done
