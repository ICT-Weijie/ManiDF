# ManiDF visualizations

Install Matplotlib in the Python environment used for ManiDF. The scripts also use NumPy, scikit-learn and SciPy from the project requirements. Start in the repository root for the commands below.

```bash
python -m pip install matplotlib
```

## Plot a saved forecast

`run.py` saves test predictions under `predictions/seed_<n>/`. Pass one `.npz` file to compare the ground truth and the prediction for the same variable. For example, after running the full model on PhysioNet with seed 1:

```bash
python visualization/plot_psr_manifold.py \
  predictions/seed_1/physionet_ManiDF_def_8.0patch_8.0stride_1layer_0.001lr_predictions.npz \
  --var-idx 0
```

`--var-idx` is zero-based and defaults to 1. To plot one sample, add `--start-sample 7 --num-samples 1`. By default the script concatenates all samples in archive order. Within the selected range it keeps only points with `masks > 0`, fits the standardization on their ground truth, and applies it to both series. Three observed points give one 3D delay coordinate with the default lag of 1. Select four or more to see a trajectory. This plots consecutive **observed** values, including across sample boundaries when multiple samples are selected.

To find a sample and variable with enough observations, replace the filename in this example with your prediction archive:

```bash
python - predictions/seed_1/physionet_ManiDF_def_8.0patch_8.0stride_1layer_0.001lr_predictions.npz <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1]) as archive:
    counts = (archive['masks'] > 0).sum(axis=1)  # (samples, variables)
sample, variable = np.unravel_index(counts.argmax(), counts.shape)
print(f'{counts[sample, variable]} valid points: --start-sample {sample} --num-samples 1 --var-idx {variable}')
PY
```

The side-by-side and overlay PNGs are saved next to the input archive. Their names start with the archive stem, variable index and sample range. `samples7-8` means sample 7 only.

## Sensitivity figures

The four scripts plot the experiment summaries already recorded in their source. They write to `visualization/figures/` and replace the corresponding PNGs there when rerun.

| Command | Outputs in `visualization/figures/` |
| --- | --- |
| `python visualization/plot_dual_axis.py` | `*_dual_axis.png` for density-window size |
| `python visualization/plot_hidden_dim.py` | `*_hidden_dim.png` for hidden dimension |
| `python visualization/plot_hidden_dim_lollipop.py` | `*_hidden_dim_lollipop.png` |
| `python visualization/plot_hidden_dim_radar.py` | `hidden_dim_radar_MSE.png` and `hidden_dim_radar_MAE.png` |

## Paper comparison plots

The comparison scripts read the paths in the configuration at the top of each file. Run them from `visualization/`. The `manidf` path defaults to the seed-1 prediction archive written by `bash scripts/run_ManiDF.sh` for that dataset. Change it to select another run. Set the `apn` path to an external APN archive and, for `plot_psr_multi_dataset.py`, the `baseline` path to an independently generated baseline archive. The compared archives must use matching test samples, variable order and masks. This repository provides the ManiDF training code.

| Script | Required input | Outputs in the repository's `predictions/` directory |
| --- | --- | --- |
| `plot_psr_multi_dataset.py` | Baseline, APN and ManiDF archives for Activity, PhysioNet, USHCN and MIMIC | `psr_4row_comparison_with_outliers.png`, `psr_4row_comparison_no_outliers.png` |
| `plot_psr_activity_ushcn.py` | APN and ManiDF archives for Activity and USHCN | `psr_activity_selected.png`, `psr_ushcn_selected.png` |
| `plot_psr_physionet.py` | PhysioNet APN and ManiDF archives | `psr_physionet_selected.png` |
| `plot_psr_mimic_selected.py` | MIMIC APN and ManiDF archives | `psr_mimic_selected.png` |
| `plot_psr_from_raw.py` | Processed Activity tensor at `../data/activity/processed/data.pt`, relative to `visualization/`. Set `RAW_DATA_PATH` for another data root. | `psr_raw_subject0_var0.png` with the default indices |

The archived `figures/psr_multi_dataset_comparison.png` uses the label `DSM`. The camera-ready Figure 2 compares ground truth, APN and ManiDF on MIMIC and USHCN. [Figure 2](figures/intro_phase_space_mimic_ushcn.jpg)

For example, after setting the paths in `plot_psr_physionet.py`:

```bash
cd visualization
mkdir -p ../predictions
python plot_psr_physionet.py
```

`visual.py` displays a simulated Lorenz-attractor example without reading a prediction archive or saving a file.
