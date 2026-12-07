"""
MIMIC数据集的相空间重构(PSR) 3D可视化
只绘制3个图：GT(含异常值) + APN(含异常值) + ManiDF(去异常值)
无标签版本
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import gaussian_kde

# ============ 配置 ============
MIMIC_CONFIG = {
    "baseline": "../predictions/mimic_baseline_def_8.0patch_8.0stride_1layer_0.005lr_predictions.npz",
    "apn": "../predictions/mimic_APN_def_8.0patch_8.0stride_2layer_0.01lr_predictions.npz",
    "manidf": "../predictions/seed_1/mimic_ManiDF_def_8.0patch_8.0stride_1layer_0.005lr_predictions.npz",
    "var_idx": 42,
}

TAU = 10000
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

def remove_outliers_iqr(data, k=1.5):
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    valid_mask = (data >= lower_bound) & (data <= upper_bound)
    return data[valid_mask]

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

# ============ 执行绘图 ============
try:
    print("Loading MIMIC data...")
    
    # 加载原始数据
    pred_apn_raw, gt_raw = load_npz_raw(MIMIC_CONFIG["apn"], MIMIC_CONFIG["var_idx"])
    pred_manidf_raw, _ = load_npz_raw(MIMIC_CONFIG["manidf"], MIMIC_CONFIG["var_idx"])
    
    # GT和APN：不去异常值
    scaler_with_outliers = StandardScaler()
    scaler_with_outliers.fit(gt_raw.reshape(-1, 1))
    gt_with_outliers = standardize_with_clip(gt_raw, scaler_with_outliers, LIMIT)
    apn_with_outliers = standardize_with_clip(pred_apn_raw, scaler_with_outliers, LIMIT)
    
    # ManiDF：去异常值
    pred_manidf_clean = remove_outliers_iqr(pred_manidf_raw)
    scaler_no_outliers = StandardScaler()
    scaler_no_outliers.fit(pred_manidf_clean.reshape(-1, 1))
    manidf_no_outliers = standardize_with_clip(pred_manidf_clean, scaler_no_outliers, LIMIT)
    
    print(f"  GT (含异常值): {len(gt_with_outliers)} 点")
    print(f"  APN (含异常值): {len(apn_with_outliers)} 点")
    print(f"  ManiDF (去异常值): {len(manidf_no_outliers)} 点")
    
    max_tau = min(len(gt_with_outliers), len(apn_with_outliers), len(manidf_no_outliers)) // 3
    effective_tau = min(TAU, max_tau)
    print(f"  tau={effective_tau}")
    
    # 创建 1行3列 的布局
    fig = plt.figure(figsize=(18, 6))
    
    # 图1: GT (含异常值)
    ax1 = fig.add_subplot(1, 3, 1, projection='3d')
    plot_psr(gt_with_outliers, effective_tau, ax1, PLOT_COLOR_GT)
    
    # 图2: APN (含异常值)
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    plot_psr(apn_with_outliers, effective_tau, ax2, PLOT_COLOR_APN)
    
    # 图3: ManiDF (去异常值)
    ax3 = fig.add_subplot(1, 3, 3, projection='3d')
    plot_psr(manidf_no_outliers, effective_tau, ax3, PLOT_COLOR_MANIDF)
    
    plt.tight_layout()
    
    save_path = "../predictions/psr_mimic_selected.png"
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nFigure saved to: {save_path}")
    
    plt.show()

except Exception as e:
    print(f"绘图过程中出错: {e}")
    import traceback
    traceback.print_exc()
