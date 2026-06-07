# 可视化脚本说明

本目录包含论文中所有图表的绘制脚本。

## 超参数敏感性分析

| 脚本 | 说明 | 输出 |
|------|------|------|
| `plot_dual_axis.py` | 密度窗口大小敏感性分析（MSE & MAE 双轴图） | `figures/*_dual_axis.png` |
| `plot_hidden_dim.py` | 隐藏维度敏感性分析（折线图） | `figures/*_hidden_dim.png` |
| `plot_hidden_dim_lollipop.py` | 隐藏维度敏感性分析（棒棒糖图） | `figures/*_hidden_dim_lollipop.png` |
| `plot_hidden_dim_radar.py` | 隐藏维度敏感性分析（雷达图） | `figures/hidden_dim_radar_*.png` |

## 相空间重构 (PSR) 可视化

| 脚本 | 说明 | 输出 |
|------|------|------|
| `plot_psr_multi_dataset.py` | 多数据集 PSR 对比图（GT vs Baseline vs APN vs Ours） | `figures/psr_4row_comparison*.png` |
| `plot_psr_activity_ushcn.py` | Activity 和 USHCN 数据集的 PSR 可视化 | `figures/psr_activity_selected.png`、`figures/psr_ushcn_selected.png` |
| `plot_psr_physionet.py` | PhysioNet 数据集的 PSR 可视化 | `figures/psr_physionet_selected.png` |
| `plot_psr_mimic_selected.py` | MIMIC 数据集的 PSR 可视化 | `figures/psr_mimic_selected.png` |
| `plot_psr_from_raw.py` | 基于原始 Activity 数据的 PSR（展示流形畸变效果） | `figures/psr_raw_*.png` |
| `plot_psr_manifold.py` | 预测值与真实值的 PSR 叠加对比 | `figures/psr_overlay_*.png` |
| `visual.py` | Lorenz 吸引子 PSR 概念示意图 | — |

## 运行方式

```bash
cd visualization

# 超参数敏感性分析（数据已内置，可直接运行）
python plot_dual_axis.py
python plot_hidden_dim.py
python plot_hidden_dim_lollipop.py
python plot_hidden_dim_radar.py

# PSR 对比图（需要 ../predictions/ 下的预测文件）
python plot_psr_multi_dataset.py
python plot_psr_activity_ushcn.py
python plot_psr_physionet.py
python plot_psr_mimic_selected.py
```

## 备注

- 敏感性分析脚本（`plot_dual_axis.py`、`plot_hidden_dim*.py`）的实验数据已硬编码在脚本中，可以直接运行。
- PSR 相关脚本需要 `../predictions/` 目录下的 `.npz` 预测文件，这些文件通过运行模型训练脚本（`run.py`）生成。
- 所有生成的图片保存在 `figures/` 子目录下。
