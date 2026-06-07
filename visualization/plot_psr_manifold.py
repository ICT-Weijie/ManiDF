"""
不规则时序预测结果的相空间重构(PSR) 3D可视化
对比预测值与真实值的流形结构

由于单条序列点数较少，采用拼接多个样本的策略来获取足够的点做PSR
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ============ 1) 核心配置 ============
FILE_PATH = "../predictions/activity_MDF_Net_def_300.0patch_300.0stride_1layer_0.001lr_predictions.npz"
VAR_IDX = 1                   # 选择第几个变量 (0-11)
NUM_SAMPLES = None            # 拼接多少个样本 (设为None则使用全部)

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

def load_npz_concatenated(path, var_idx, num_samples=None):
    """
    从npz文件加载数据，将多个样本的同一变量拼接成长序列
    """
    data = np.load(path, allow_pickle=True)
    predictions = data['predictions']   # (samples, L, N)
    ground_truth = data['ground_truth'] # (samples, L, N)
    masks = data['masks']               # (samples, L, N)
    
    total_samples = predictions.shape[0]
    if num_samples is None:
        num_samples = total_samples
    num_samples = min(num_samples, total_samples)
    
    print(f"Data shape: predictions={predictions.shape}, ground_truth={ground_truth.shape}")
    print(f"Concatenating {num_samples} samples for variable {var_idx}...")
    
    pred_list = []
    gt_list = []
    
    for s in range(num_samples):
        pred = predictions[s, :, var_idx]  # (L,)
        gt = ground_truth[s, :, var_idx]   # (L,)
        mask = masks[s, :, var_idx]        # (L,)
        
        # 只保留有效点 (mask > 0)
        valid_idx = np.where(mask > 0)[0]
        if len(valid_idx) > 0:
            pred_list.append(pred[valid_idx])
            gt_list.append(gt[valid_idx])
    
    # 拼接所有有效点
    pred_concat = np.concatenate(pred_list)
    gt_concat = np.concatenate(gt_list)
    
    print(f"Total concatenated points: {len(gt_concat)}")
    
    # 使用相同的scaler进行标准化，确保可比性
    scaler = StandardScaler()
    gt_std = scaler.fit_transform(gt_concat.reshape(-1, 1)).flatten()
    pred_std = scaler.transform(pred_concat.reshape(-1, 1)).flatten()  # 用GT的scaler
    
    return pred_std, gt_std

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

# ============ 2) 执行绘图 ============
try:
    # 加载数据 (拼接全部样本)
    pred_series, gt_series = load_npz_concatenated(FILE_PATH, VAR_IDX, NUM_SAMPLES)
    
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
    save_path1 = f"../predictions/psr_gt_vs_pred_var{VAR_IDX}.png"
    fig1.savefig(save_path1, dpi=150, bbox_inches='tight')
    print(f"\nFigure 1 (Side by Side) saved to: {save_path1}")
    
    # ========== 图2: 叠加对比 (同一坐标系) ==========
    fig2 = plt.figure(figsize=(10, 8))
    ax3 = fig2.add_subplot(1, 1, 1, projection='3d')
    
    # 绘制两条流形
    plot_pure_manifold(gt_series, effective_tau, ax3, PLOT_COLOR_GT)
    plot_pure_manifold(pred_series, effective_tau, ax3, PLOT_COLOR_PRED)
    
    # 添加图例
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=PLOT_COLOR_GT, linewidth=2, label='Ground Truth'),
        Line2D([0], [0], color=PLOT_COLOR_PRED, linewidth=2, label='Prediction')
    ]
    ax3.legend(handles=legend_elements, loc='upper right', fontsize=12)
    ax3.set_title("PSR: Ground Truth vs Prediction (Overlay)", fontsize=14)
    
    plt.tight_layout()
    
    save_path2 = f"../predictions/psr_overlay_var{VAR_IDX}.png"
    fig2.savefig(save_path2, dpi=150, bbox_inches='tight')
    print(f"Figure 2 (Overlay) saved to: {save_path2}")
    
    plt.show()

except Exception as e:
    print(f"绘图过程中出错: {e}")
    import traceback
    traceback.print_exc()