# ManiDF: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting

## Overview

ManiDF is a deep learning model for forecasting **irregular multivariate time series (IMTS)**. It addresses the challenge of distortion caused by missing values and irregular sampling intervals through a distortion-aware architecture.

## Architecture

![architecture](visualization/figures/ManiDF_architecture.png)

ManiDF consists of four key stages:

1. **Distortion-aware Embedding**: Computes point-level distortion (missing rate + time delta) and fuses it with time/value embeddings to make the model aware of data quality at each time step.

2. **Spatio-Temporal Encoder**: A multi-layer backbone that alternates between:
   - Feature refinement (intra-variable)
   - Transformer (temporal modeling via self-attention)
   - GNN with dynamic adjacency (inter-variable spatial modeling)

3. **Distortion-weighted Aggregation**: Computes series-level weight distortion (interval irregularity + local density fluctuation) to perform quality-aware weighted aggregation from sequence to variable representations.

4. **Variable Relationship Modeling + Decoder**: A post-aggregation GCN captures cross-variable dependencies, followed by an MLP decoder for prediction.

## Project Structure

```
ManiDF/
├── model/
│   ├── ManiDF.py                  # Full model
│   ├── ManiDF_wo_Step.py          # Ablation: w/o Distortion Embedding
│   ├── ManiDF_wo_Var.py           # Ablation: w/o Distortion-weighted Aggregation
│   ├── ManiDF_wo_Step_wo_Var.py   # Ablation: w/o Both
│   └── embed.py                   # Embedding components
├── lib/
│   ├── evaluation.py              # Loss computation and evaluation metrics
│   ├── parse_datasets.py          # Dataset loading and preprocessing
│   ├── utils.py                   # Utility functions
│   ├── physionet.py / mimic.py / ushcn.py / person_activity.py
├── visualization/
│   ├── plot_dual_axis.py          # Density window sensitivity analysis
│   ├── plot_hidden_dim.py         # Hidden dimension sensitivity analysis
│   ├── plot_hidden_dim_lollipop.py
│   ├── plot_hidden_dim_radar.py
│   ├── plot_psr_*.py              # Phase Space Reconstruction visualizations
│   └── figures/                   # Generated figure images
├── scripts/
│   ├── run_ManiDF.sh              # Run full model on all datasets
│   └── run_ablation.sh            # Run ablation experiments
├── data/                          # Datasets (physionet, mimic, ushcn, activity)
├── predictions/                   # Saved prediction results (.npz)
├── run.py                         # Training entry point
└── requirements.txt
```

## Requirements

```bash
pip install -r requirements.txt
```

- Python >= 3.8
- PyTorch >= 2.0.0
- NumPy, Pandas, SciPy, scikit-learn

## Datasets

We evaluate on four real-world irregular time series datasets:

| Dataset | Variables | Domain |
|---------|-----------|--------|
| PhysioNet | 41 | ICU clinical |
| MIMIC-III | 96 | ICU clinical |
| USHCN | 5 | Climate |
| Activity | 12 | Human activity |

Data is stored in `data/`. PhysioNet and Activity can be auto-downloaded; MIMIC and USHCN require manual setup.

## Training

### Run full model:

```bash
cd ManiDF
bash scripts/run_ManiDF.sh
```

### Run a single experiment:

```bash
python run.py \
    --dataset physionet --history 24 \
    --patience 10 --batch_size 32 --lr 1e-3 \
    --patch_size 8 --stride 8 --nhead 1 --tf_layer 1 --nlayer 1 \
    --te_dim 10 --node_dim 10 --hid_dim 64 \
    --outlayer Linear --seed 1 --gpu 0 \
    --model ManiDF
```

### Ablation study:

```bash
bash scripts/run_ablation.sh
```

Available models: `ManiDF`, `ManiDF_wo_Step`, `ManiDF_wo_Var`, `ManiDF_wo_Step_wo_Var`

## Ablation Study

| Model | Stage 1 (Distortion Embedding) | Stage 3 (Distortion-weighted Aggregation) |
|-------|:---:|:---:|
| ManiDF (Full) | ✓ | ✓ |
| ManiDF_wo_Step | ✗ | ✓ |
| ManiDF_wo_Var | ✓ | ✗ |
| ManiDF_wo_Step_wo_Var | ✗ | ✗ |

## Visualization

Visualization scripts are in `visualization/`. To generate plots:

```bash
cd visualization
python plot_dual_axis.py           # Density window sensitivity
python plot_hidden_dim.py          # Hidden dimension sensitivity
python plot_psr_multi_dataset.py   # Phase Space Reconstruction comparison
```

Generated figures are saved in `visualization/figures/`.

## Key Hyperparameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--hid_dim` | Hidden dimension | 64 |
| `--nlayer` | Number of encoder layers | 1 |
| `--nhead` | Number of attention heads | 1 |
| `--node_dim` | Node vector dimension for GNN | 10 |
| `--lr` | Learning rate | 1e-3 |
| `--patience` | Early stopping patience | 10 |
