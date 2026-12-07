"""
多数据集的相空间重构(PSR) 3D可视化
四行布局：Ground Truth vs Baseline vs APN vs ManiDF
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

# ============ 1) 核心配置 ============
# 按数据集组织，每个数据集包含 baseline、apn 和 manidf 的路径
DATASETS = {
    "Activity": {
        "baseline": "../predictions/activity_baseline_def_300.0patch_300.0stride_1layer_0.001lr_predictions.npz",
        "apn": "../predictions/activity_APN_def_300.0patch_300.0stride_1layer_0.001lr_predictions.npz",
        "manidf": "../predictions/seed_1/activity_ManiDF_def_300.0patch_300.0stride_1layer_0.005lr_predictions.npz",
        "var_idx": 0,
    },
    "PhysioNet": {
        "baseline": "../predictions/physionet_baseline_def_8.0patch_8.0stride_1layer_0.001lr_predictions.npz",
        "apn": "../predictions/physionet_APN_def_8.0patch_8.0stride_2layer_0.01lr_predictions.npz",
        "manidf": "../predictions/seed_1/physionet_ManiDF_def_8.0patch_8.0stride_1layer_0.001lr_predictions.npz",
        "var_idx": 21,
    },
    "USHCN": {
        "baseline": "../predictions/ushcn_baseline_def_24.0patch_24.0stride_1layer_0.001lr_predictions.npz",
        "apn": "../predictions/ushcn_APN_def_24.0patch_24.0stride_2layer_0.01lr_predictions.npz",
        "manidf": "../predictions/seed_1/ushcn_ManiDF_def_24.0patch_24.0stride_1layer_0.001lr_predictions.npz",
        "var_idx": 4,
    },
    "MIMIC": {
        "baseline": "../predictions/mimic_baseline_def_8.0patch_8.0stride_1layer_0.005lr_predictions.npz",
        "apn": "../predictions/mimic_APN_def_8.0patch_8.0stride_2layer_0.01lr_predictions.npz",
        "manidf": "../predictions/seed_1/mimic_ManiDF_def_8.0patch_8.0stride_1layer_0.005lr_predictions.npz",
        "var_idx": 42,
    },
}

# ===== 调参区域 =====
TAU = 50                      # 延迟步长
ELEV = 30                     # 仰角
AZIM = 45                     # 方位角
LIMIT = 2.0                   # 坐标轴范围
# ===================

PLOT_COLOR_GT = "#1838AB"       # Ground Truth 深蓝色
PLOT_COLOR_BASELINE = "#2ECC71" # Baseline 绿色
PLOT_COLOR_APN = "#9B59B6"      # APN 紫色
PLOT_COLOR_MANIDF = "#E74C3C"     # ManiDF 红色
ALPHA = 0.7
LINEWIDTH = 0.8

def load_npz_raw(path, var_idx, num_samples=None):
    """从npz文件加载并拼接原始数据（不标准化）"""
    data = np.load(path, allow_pickle=True)
    predictions = data['predictions']
    ground_truth = data['ground_truth']
    masks = data['masks']
    
    total_samples = predictions.shape[0]
    if num_samples is None:
        num_samples = total_samples
    num_samples = min(num_samples, total_samples)
    
    pred_list, gt_list = [], []
    
    for s in range(num_samples):
        pred = predictions[s, :, var_idx]
        gt = ground_truth[s, :, var_idx]
        mask = masks[s, :, var_idx]
        
        valid_idx = np.where(mask > 0)[0]
        if len(valid_idx) > 0:
            pred_list.append(pred[valid_idx])
            gt_list.append(gt[valid_idx])
    
    pred_concat = np.concatenate(pred_list)
    gt_concat = np.concatenate(gt_list)
    
    return pred_concat, gt_concat

def remove_outliers_iqr(data, k=1.5):
    """使用IQR方法去除异常值"""
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    valid_mask = (data >= lower_bound) & (data <= upper_bound)
    return data[valid_mask]

def standardize_with_clip(data, scaler, limit):
    """使用给定的scaler标准化数据，并clip到[-limit, limit]范围"""
    standardized = scaler.transform(data.reshape(-1, 1)).flatten()
    return np.clip(standardized, -limit, limit)

def process_and_plot(remove_outliers=False):
    """处理数据并绘图，remove_outliers控制是否去除异常值"""
    n_datasets = len(DATASETS)
    
    # 创建 4行 x n_datasets列 的布局 (GT / Baseline / APN / ManiDF)
    fig = plt.figure(figsize=(6 * n_datasets, 20))
    
    mode_str = "去除异常值" if remove_outliers else "原始数据"
    print(f"\n{'='*50}")
    print(f"绘图模式: {mode_str}")
    print(f"{'='*50}")
    
    for col, (dataset_name, config) in enumerate(DATASETS.items()):
        print(f"\nLoading {dataset_name}...")
        
        # 加载原始数据（不标准化）
        pred_baseline_raw, gt_raw = load_npz_raw(config["baseline"], config["var_idx"])
        pred_apn_raw, _ = load_npz_raw(config["apn"], config["var_idx"])
        pred_manidf_raw, _ = load_npz_raw(config["manidf"], config["var_idx"])
        
        n_points_raw = len(gt_raw)
        
        if remove_outliers:
            # 去除异常值
            gt_data = remove_outliers_iqr(gt_raw)
            pred_baseline_data = remove_outliers_iqr(pred_baseline_raw)
            pred_apn_data = remove_outliers_iqr(pred_apn_raw)
            pred_manidf_data = remove_outliers_iqr(pred_manidf_raw)
        else:
            gt_data = gt_raw
            pred_baseline_data = pred_baseline_raw
            pred_apn_data = pred_apn_raw
            pred_manidf_data = pred_manidf_raw
        
        n_points_clean = len(gt_data)
        
        # 使用 GT 来 fit scaler，然后统一 transform 所有数据
        scaler = StandardScaler()
        scaler.fit(gt_data.reshape(-1, 1))
        
        # 统一标准化 + clip 到 [-LIMIT, LIMIT]
        gt = standardize_with_clip(gt_data, scaler, LIMIT)
        pred_baseline = standardize_with_clip(pred_baseline_data, scaler, LIMIT)
        pred_apn = standardize_with_clip(pred_apn_data, scaler, LIMIT)
        pred_manidf = standardize_with_clip(pred_manidf_data, scaler, LIMIT)
        
        max_tau = len(gt) // 3
        effective_tau = min(TAU, max_tau)
        
        if remove_outliers:
            print(f"  原始{n_points_raw}点 -> 去异常值后{n_points_clean}点, tau={effective_tau}")
        else:
            print(f"  {n_points_raw}点, tau={effective_tau}")
        
        # 第一行: Ground Truth
        ax1 = fig.add_subplot(4, n_datasets, col + 1, projection='3d')
        plot_psr(gt, effective_tau, ax1, PLOT_COLOR_GT)
        ax1.set_title(f"{dataset_name}\nGround Truth", fontsize=14)
        
        # 第二行: Baseline
        ax2 = fig.add_subplot(4, n_datasets, n_datasets + col + 1, projection='3d')
        plot_psr(pred_baseline, effective_tau, ax2, PLOT_COLOR_BASELINE)
        ax2.set_title(f"Baseline", fontsize=14)
        
        # 第三行: APN
        ax3 = fig.add_subplot(4, n_datasets, 2 * n_datasets + col + 1, projection='3d')
        plot_psr(pred_apn, effective_tau, ax3, PLOT_COLOR_APN)
        ax3.set_title(f"APN", fontsize=14)
        
        # 第四行: ManiDF
        ax4 = fig.add_subplot(4, n_datasets, 3 * n_datasets + col + 1, projection='3d')
        plot_psr(pred_manidf, effective_tau, ax4, PLOT_COLOR_MANIDF)
        ax4.set_title("ManiDF", fontsize=14)
    
    plt.tight_layout()
    
    suffix = "_no_outliers" if remove_outliers else "_with_outliers"
    save_path = f"../predictions/psr_4row_comparison{suffix}.png"
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to: {save_path}")
    
    return fig

def make_density_cmap(base_color):
    """根据基础颜色创建从浅到深的colormap"""
    import matplotlib.colors as mcolors
    # 解析基础颜色
    rgb = mcolors.to_rgb(base_color)
    # 创建从浅色（白色混合）到深色的渐变
    light = tuple(min(1.0, c + 0.6) for c in rgb)  # 更浅的颜色
    dark = tuple(max(0.0, c * 0.5) for c in rgb)   # 更深的颜色
    return LinearSegmentedColormap.from_list('density', [light, base_color, dark])

def plot_psr(x, tau, ax, color):
    """绘制PSR流形，重叠部分颜色加深"""
    if len(x) <= 2 * tau:
        tau = max(1, len(x) // 5)
    
    X = x[:-2*tau]
    Y = x[tau:-tau]
    Z = x[2*tau:]
    
    # 组合成点云
    points = np.vstack([X, Y, Z])
    
    # 计算每个点的密度（使用KDE）
    try:
        # 为了加速，对大数据进行采样估计密度
        if len(X) > 5000:
            sample_idx = np.random.choice(len(X), 5000, replace=False)
            kde = gaussian_kde(points[:, sample_idx])
            density = kde(points)
        else:
            kde = gaussian_kde(points)
            density = kde(points)
        
        # 归一化密度到 [0, 1]
        density = (density - density.min()) / (density.max() - density.min() + 1e-10)
    except:
        # KDE失败时使用均匀密度
        density = np.ones(len(X)) * 0.5
    
    # 创建基于基础颜色的密度colormap
    cmap = make_density_cmap(color)
    
    # 使用scatter3D绘制，颜色根据密度变化
    ax.scatter3D(X, Y, Z, c=density, cmap=cmap, s=0.5, alpha=ALPHA)
    
    ax.set_xlim([-LIMIT, LIMIT])
    ax.set_ylim([-LIMIT, LIMIT])
    ax.set_zlim([-LIMIT, LIMIT])
    ax.view_init(elev=ELEV, azim=AZIM)

# ============ 2) 执行绘图 ============
try:
    # 图1: 不去除异常值
    fig1 = process_and_plot(remove_outliers=False)
    
    # 图2: 去除异常值
    fig2 = process_and_plot(remove_outliers=True)
    
    plt.show()

except Exception as e:
    print(f"绘图过程中出错: {e}")
    import traceback
    traceback.print_exc()
