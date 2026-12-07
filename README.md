# ManiDF: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting

**AAAI 2027** · Weijie Zhu, Bin Xu, Zezhi Shao, Chengqing Yu, Yongjun Xu, and Fei Wang

🎉 **Our paper has been accepted to AAAI 2027! Congratulations to the team!**

## Motivation

In irregular multivariate time series, variables are observed at different times. Aligning them to a shared time grid can introduce apparent observations that distort the geometry of a trajectory.

![Diagram comparing distortion-aware restoration with alignment to a shared time grid](visualization/figures/intro_manifold_distortion_restoration.png)

*Figure 1. The paper illustrates how temporal representation construction (TRC) can distort a trajectory and how ManiDF uses the irregular observations to guide restoration.*

![Phase-space trajectories and density contours for ground truth, APN, and ManiDF on two datasets](visualization/figures/intro_phase_space_mimic_ushcn.jpg)

*Figure 2. Phase-space reconstructions (top) and density contours (bottom) for ground truth, APN, and ManiDF on MIMIC-III (left) and USHCN (right).*

## Model

ManiDF constructs a **Manifold Distortion Field** from the irregular observations. **Step-level distortion** guides the embedding at each time step. **Variable-level distortion** weights observations when aggregating each variable's history for forecasting. [Model implementation](model/ManiDF.py)

![ManiDF architecture showing step-level distortion in the encoder and variable-level distortion in aggregation](visualization/figures/ManiDF_architecture.png)

## Run a first experiment

From the repository root, create a Python 3.10 environment and install the training dependencies. The requirements specify PyTorch 2.0.0 and torchvision 0.15.1.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
SEEDS=1 EPOCHS=1 bash scripts/run_ManiDF.sh physionet
```

The first run downloads and processes PhysioNet if its cache is missing. Training uses CUDA when available and falls back to CPU. A completed run writes its log and test predictions under `logs/seed_1/` and `predictions/seed_1/`.

## Prepare the data

By default the training script reads `../data` relative to the repository root. Set `DATA_ROOT` to use another location, for example `DATA_ROOT="$PWD/data" bash scripts/run_ManiDF.sh activity`. For a direct `python run.py` invocation, pass `--data-root /path/to/data`. Each dataset has its own directory inside that root.

| Dataset | Variables | Forecast task | Data setup |
| --- | ---: | --- | --- |
| PhysioNet 2012 | 41 | Observe the first 24 hours and predict observations up to hour 48 | The loader downloads sets A, B and C into `physionet/`. [PhysioNet Challenge 2012](https://physionet.org/content/challenge-2012/1.0.0/) |
| MIMIC-III | 96 | Observe the first 24 hours and predict observations up to hour 48 | Obtain access to the prepared dataset and place `full_dataset.csv` in `mimic/raw/`. [MIMIC-III benchmark on PhysioNet](https://physionet.org/content/mimic-iii-ext-tpatchgnn/1.0.0/) |
| USHCN | 5 | Observe 24 months and predict the next month | Place `small_chunked_sporadic.csv` in `ushcn/raw/`, or use the prepared `ushcn/processed/ushcn.pt`. [USHCN benchmark files](https://github.com/usail-hkust/t-PatchGNN/tree/main/data/ushcn) |
| Human Activity | 12 | Observe 3 seconds and predict the next second | The loader downloads the localization records into `activity/`. [UCI dataset](https://doi.org/10.24432/C57G8X) |

## Train and evaluate

```bash
bash scripts/run_ManiDF.sh physionet                # Train on PhysioNet
bash scripts/run_ManiDF.sh                          # Train on all four datasets
```

The training script uses seeds 1–5, a batch size of 32, up to 200 epochs, and early stopping after 20 epochs without a lower validation MSE. The learning rate is 0.001 for PhysioNet and USHCN and 0.005 for MIMIC-III and Activity. The hidden dimension is 64 except on Activity, where it is 32. Override the run settings with `SEEDS`, `EPOCHS`, `PATIENCE`, or `GPU`. For example, `GPU=1 SEEDS="2 3" bash scripts/run_ManiDF.sh ushcn` runs two seeds on GPU 1.

Each run selects the epoch with the lowest validation MSE. For test MSE and MAE, the evaluator averages errors over observed targets for each variable, then averages over variables with test observations. The log contains the test scores. Each prediction archive contains `predictions`, `ground_truth`, `masks`, and `tp_to_predict`. Use the masks to identify observed targets. The paper reports the mean and standard deviation across the five runs.

The dataset splits and loaders are in [lib/parse_datasets.py](lib/parse_datasets.py). The loss and evaluation metrics are in [lib/evaluation.py](lib/evaluation.py). For sensitivity plots and phase-space reconstructions, see the [visualization guide](visualization/README.md).

## Citation

```bibtex
@inproceedings{zhu2027manidf,
  title     = {{ManiDF}: A Manifold Distortion Field for Irregular Multivariate Time Series Forecasting},
  author    = {Zhu, Weijie and Xu, Bin and Shao, Zezhi and Yu, Chengqing and Xu, Yongjun and Wang, Fei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
