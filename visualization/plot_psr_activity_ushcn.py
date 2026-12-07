"""
Activity 和 USHCN 数据集的相空间重构(PSR) 3D可视化
每个数据集单独一张图：GT + APN + ManiDF (含异常值)
无标签版本
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

# ============ 配置 ============
DATASETS = {
    "Activity": {
        "baseline": "../predictions/activity_baseline_def_300.0patch_300.0stride_1layer_0.001lr_predictions.npz",
        "apn": "../predictions/activity_APN_def_300.0patch_300.0stride_2layer_0.01lr_predictions.npz",
        "manidf": "../predictions/seed_1/activity_ManiDF_def_300.0patch_300.0stride_1layer_0.005lr_predictions.npz",
        "var_idx": 1,
    },
    "USHCN": {
        "baseline": "../predictions/ushcn_baseline_def_24.0patch_24.0stride_1layer_0.001lr_predictions.npz",
        "apn": "../predictions/ushcn_APN_def_24.0patch_24.0stride_2layer_0.01lr_predictions.npz",
        "manidf": "../predictions/seed_1/ushcn_ManiDF_def_24.0patch_24.0stride_1layer_0.001lr_predictions.npz",
        "var_idx": 4,
    },
}

TAU = 50
ELEV = 30
AZIM = 45
LIMIT = 2.0

PLOT_COLOR_GT = "#1838AB"
PLOT_COLOR_APN = "#008B8B"
PLOT_COLOR_MANIDF = "#E74C3C"
ALPHA = 0.7

# ============ 函数 ============
def load_npz_raw(path, var_idx, num_samples=None):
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

def standardize_with_clip(data, scaler, limit):
    standardized = scaler.transform(data.reshape(-1, 1)).flatten()
    return np.clip(standardized, -limit, limit)

def make_density_cmap(base_color):
    import matplotlib.colors as mcolors
    rgb = mcolors.to_rgb(base_color)
    light = tuple(min(1.0, c + 0.6) for c in rgb)
    dark = tuple(max(0.0, c * 0.5) for c in rgb)
    return LinearSegmentedColormap.from_list('density', [light, base_color, dark])

def plot_psr(x, tau, ax, color):
    if len(x) <= 2 * tau:
        tau = max(1, len(x) // 5)
    
    X = x[:-2*tau]
    Y = x[tau:-tau]
    Z = x[2*tau:]
    
    points = np.vstack([X, Y, Z])
    
    try:
        if len(X) > 5000:
            sample_idx = np.random.choice(len(X), 5000, replace=False)
            kde = gaussian_kde(points[:, sample_idx])
            density = kde(points)
        else:
            kde = gaussian_kde(points)
            density = kde(points)
        
        density = (density - density.min()) / (density.max() - density.min() + 1e-10)
    except:
        density = np.ones(len(X)) * 0.5
    
    cmap = make_density_cmap(color)
    ax.scatter3D(X, Y, Z, c=density, cmap=cmap, s=0.5, alpha=ALPHA)
    
    ax.set_xlim([-LIMIT, LIMIT])
    ax.set_ylim([-LIMIT, LIMIT])
    ax.set_zlim([-LIMIT, LIMIT])
    ax.view_init(elev=ELEV, azim=AZIM)
    
    # 保留网格和刻度，但隐藏轴标签文字
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_zlabel('')
    ax.tick_params(axis='both', labelsize=8)

def plot_dataset(dataset_name, config):
    """为单个数据集生成图片"""
    print(f"\n{'='*50}")
    print(f"Processing {dataset_name}...")
    print(f"{'='*50}")
    
    # 加载原始数据（含异常值）
    pred_apn_raw, gt_raw = load_npz_raw(config["apn"], config["var_idx"])
    pred_manidf_raw, _ = load_npz_raw(config["manidf"], config["var_idx"])
    
    # 使用GT fit scaler，统一标准化
    scaler = StandardScaler()
    scaler.fit(gt_raw.reshape(-1, 1))
    
    gt = standardize_with_clip(gt_raw, scaler, LIMIT)
    apn = standardize_with_clip(pred_apn_raw, scaler, LIMIT)
    manidf = standardize_with_clip(pred_manidf_raw, scaler, LIMIT)
    
    print(f"  GT: {len(gt)} 点")
    print(f"  APN: {len(apn)} 点")
    print(f"  ManiDF: {len(manidf)} 点")
    
    max_tau = min(len(gt), len(apn), len(manidf)) // 3
    effective_tau = min(TAU, max_tau)
    print(f"  tau={effective_tau}")
    
    # 创建 1行3列 的布局
    fig = plt.figure(figsize=(18, 6))
    
    # 图1: GT
    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    plot_psr(gt, effective_tau, ax1, PLOT_COLOR_GT)
    
    # 图2: APN
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    plot_psr(apn, effective_tau, ax2, PLOT_COLOR_APN)
    
    # 图3: ManiDF
    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    plot_psr(manidf, effective_tau, ax3, PLOT_COLOR_MANIDF)
    
    plt.tight_layout()
    
    save_path = f"../predictions/psr_{dataset_name.lower()}_selected.png"
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Figure saved to: {save_path}")
    
    return fig

# ============ 执行绘图 ============
try:
    # Activity 数据集
    fig1 = plot_dataset("Activity", DATASETS["Activity"])
    
    # USHCN 数据集
    fig2 = plot_dataset("USHCN", DATASETS["USHCN"])
    
    plt.show()

except Exception as e:
    print(f"绘图过程中出错: {e}")
    import traceback
    traceback.print_exc()
