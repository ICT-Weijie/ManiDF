"""
不规则时序预测结果的相空间重构(PSR) 3D可视化
对比预测值与真实值的流形结构

由于单条序列点数较少，采用拼接多个样本的策略来获取足够的点做PSR
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.preprocessing import StandardScaler

# ===== 调参区域 (调整这些参数让流形更明显) =====
TAU = 1                      # 延迟步长 [推荐尝试: 30, 50, 100, 150]
ELEV = 30                     # 仰角 [推荐: 15-45]
AZIM = 45                     # 方位角 [推荐: 30-60, 或 120-150]
LIMIT = 3.0                   # 坐标轴范围 [2.0-4.0]
# ==============================================

PLOT_COLOR_GT = "#1838AB"     # 真实值深蓝色 (论文同款)
PLOT_COLOR_PRED = "#E74C3C"   # 预测值红色
ALPHA = 0.7                   # 透明度 [0.5-0.9]
LINEWIDTH = 0.5               # 线宽 [0.3-1.5]

def load_npz_concatenated(path, var_idx, start_sample, num_samples):
    """Concatenate observed points of one variable in the archive's sample order."""
    with np.load(path, allow_pickle=False) as archive:
        predictions = archive['predictions']
        ground_truth = archive['ground_truth']
        masks = archive['masks']
    if predictions.ndim != 3 or predictions.shape != ground_truth.shape or predictions.shape != masks.shape:
        raise ValueError('predictions, ground_truth and masks must have the same (samples, length, variables) shape')
    total_samples, _, variables = predictions.shape
    if not 0 <= var_idx < variables:
        raise ValueError(f'--var-idx must be between 0 and {variables - 1}')
    if not 0 <= start_sample < total_samples:
        raise ValueError(f'--start-sample must be between 0 and {total_samples - 1}')
    if num_samples is not None and num_samples <= 0:
        raise ValueError('--num-samples must be positive')
    stop = total_samples if num_samples is None else min(start_sample + num_samples, total_samples)
    rows = slice(start_sample, stop)
    valid = masks[rows, :, var_idx] > 0
    gt = ground_truth[rows, :, var_idx][valid]
    pred = predictions[rows, :, var_idx][valid]
    if len(gt) < 3:
        raise ValueError(f'Variable {var_idx} has {len(gt)} observed points in samples [{start_sample}, {stop}); '
                         'choose another variable or a longer sample range (at least three points are required)')
    print(f'Samples [{start_sample}, {stop}), variable {var_idx}: {len(gt)} observed points')
    scaler = StandardScaler()
    gt_std = scaler.fit_transform(gt.reshape(-1, 1)).ravel()
    pred_std = scaler.transform(pred.reshape(-1, 1)).ravel()
    return pred_std, gt_std, stop


def plot_pure_manifold(x, tau, ax, color):
    """
    绘制相空间重构的3D流形图
    """
    # 确保tau不会太大
    if len(x) <= 2 * tau:
        tau = max(1, len(x) // 5)

    # PSR 重构坐标
    X = x[:-2*tau]
    Y = x[tau:-tau]
    Z = x[2*tau:]

    # 绘制流形轨迹
    ax.plot3D(X, Y, Z, color=color, linewidth=LINEWIDTH, alpha=ALPHA)

    # 去除标题
    ax.set_title("")

    # 坐标范围与视角控制 (使用全局配置)
    ax.set_xlim([-LIMIT, LIMIT])
    ax.set_ylim([-LIMIT, LIMIT])
    ax.set_zlim([-LIMIT, LIMIT])
    ax.view_init(elev=ELEV, azim=AZIM)

def main():
    parser = argparse.ArgumentParser(description='Plot ground truth and predictions in delay coordinates.')
    parser.add_argument('predictions', type=Path, help='NPZ file written by run.py')
    parser.add_argument('--var-idx', type=int, default=1, help='Zero-based variable index (default: 1)')
    parser.add_argument('--start-sample', type=int, default=0, help='First sample index (default: 0)')
    parser.add_argument('--num-samples', type=int, help='Number of consecutive samples (default: all remaining)')
    args = parser.parse_args()
    try:
        pred_series, gt_series, stop = load_npz_concatenated(
            args.predictions, args.var_idx, args.start_sample, args.num_samples
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    output_prefix = f'{args.predictions.stem}_var{args.var_idx}_samples{args.start_sample}-{stop}'

    # 使用指定的tau
    max_tau = len(gt_series) // 3
    effective_tau = min(TAU, max_tau)
    if effective_tau != TAU:
        print(f"Warning: TAU={TAU} too large, reduced to {effective_tau}")
    print(f"Using tau={effective_tau}, elev={ELEV}, azim={AZIM}, limit={LIMIT}")

    # ========== 图1: 并排对比 Ground Truth vs Prediction ==========
    fig1 = plt.figure(figsize=(14, 6))

    # 左图: 真实值 Ground Truth
    ax1 = fig1.add_subplot(1, 2, 1, projection='3d')
    plot_pure_manifold(gt_series, effective_tau, ax1, PLOT_COLOR_GT)
    ax1.set_title("Ground Truth", fontsize=14)

    # 右图: 预测值 Prediction
    ax2 = fig1.add_subplot(1, 2, 2, projection='3d')
    plot_pure_manifold(pred_series, effective_tau, ax2, PLOT_COLOR_PRED)
    ax2.set_title("Prediction", fontsize=14)

    plt.tight_layout()

    # 保存图片
    save_path1 = args.predictions.with_name(f"{output_prefix}_gt_vs_pred.png")
    fig1.savefig(save_path1, dpi=150, bbox_inches='tight')
    print(f"\nFigure 1 (Side by Side) saved to: {save_path1}")

    # ========== 图2: 叠加对比 (同一坐标系) ==========
    fig2 = plt.figure(figsize=(10, 8))
    ax3 = fig2.add_subplot(1, 1, 1, projection='3d')

    # 绘制两条流形
    plot_pure_manifold(gt_series, effective_tau, ax3, PLOT_COLOR_GT)
    plot_pure_manifold(pred_series, effective_tau, ax3, PLOT_COLOR_PRED)

    # 添加图例
    legend_elements = [
        Line2D([0], [0], color=PLOT_COLOR_GT, linewidth=2, label='Ground Truth'),
        Line2D([0], [0], color=PLOT_COLOR_PRED, linewidth=2, label='Prediction')
    ]
    ax3.legend(handles=legend_elements, loc='upper right', fontsize=12)
    ax3.set_title("PSR: Ground Truth vs Prediction (Overlay)", fontsize=14)

    plt.tight_layout()

    save_path2 = args.predictions.with_name(f"{output_prefix}_overlay.png")
    fig2.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"Figure 2 (Overlay) saved to: {save_path2}")

    plt.close(fig1)
    plt.close(fig2)


if __name__ == '__main__':
    main()
