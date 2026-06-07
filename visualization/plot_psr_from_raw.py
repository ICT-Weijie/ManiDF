"""
从原始activity数据做相空间重构(PSR) 3D可视化
展示不规则采样导致的流形扭曲
"""
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ============ 1) 核心配置 ============
RAW_DATA_PATH = "../data/activity/processed/data.pt"
SUBJECT_IDX = 0       # 选择第几个subject (0-24)
VAR_IDX = 0           # 选择第几个变量 (0-11)
TAU = 16              # 延迟步长
WINDOW_SIZE = 3000    # 取多少个点 (原始有5829点)
START_IDX = 1000      # 从哪个点开始取
PLOT_COLOR = "#1838AB"  # 论文同款深蓝色
ALPHA = 0.6
LINEWIDTH = 0.8

def load_raw_activity_data(path, subject_idx, var_idx, start, window):
    """
    从原始data.pt加载单条连续序列
    data.pt结构: list of 25 tuples, each tuple = (label, time_points, values, mask)
    - time_points: (T,)
    - values: (T, 12) 
    - mask: (T, 12)
    """
    data = torch.load(path, weights_only=False)
    print(f"Loaded {len(data)} subjects from {path}")
    
    label, time_points, values, mask = data[subject_idx]
    print(f"Subject {subject_idx} ({label}): T={len(time_points)}, vars=12")
    
    # 提取指定变量的序列 (确保在CPU上)
    series = values[start : start + window, var_idx].cpu().numpy()  # (window,)
    m = mask[start : start + window, var_idx].cpu().numpy()         # (window,)
    
    # 只保留mask=1的有效点
    valid_idx = np.where(m > 0)[0]
    valid_series = series[valid_idx]
    
    print(f"Window [{start}:{start+window}], Var {var_idx}: {len(valid_series)} valid points")
    
    # 标准化
    series_std = StandardScaler().fit_transform(valid_series.reshape(-1, 1)).flatten()
    
    return series_std

def plot_pure_manifold(x, drop_ratio, tau, ax):
    """
    绘制相空间重构的3D流形图
    drop_ratio: 模拟不规则采样的丢弃比例
    """
    # 模拟不规则采样
    if drop_ratio > 0:
        rng = np.random.default_rng(42)
        n_keep = int(len(x) * (1 - drop_ratio))
        idx = np.sort(rng.choice(len(x), size=n_keep, replace=False))
        x_obs = x[idx]
    else:
        x_obs = x
    
    # 确保tau不会太大
    if len(x_obs) <= 2 * tau:
        tau = max(1, len(x_obs) // 5)
    
    # PSR 重构坐标
    X = x_obs[:-2*tau]
    Y = x_obs[tau:-tau]
    Z = x_obs[2*tau:]
    
    # 绘制流形轨迹
    ax.plot3D(X, Y, Z, color=PLOT_COLOR, linewidth=LINEWIDTH, alpha=ALPHA)
    
    # 去除标题
    ax.set_title("")
    
    # 坐标范围与视角控制
    limit = 2.5
    ax.set_xlim([-limit, limit])
    ax.set_ylim([-limit, limit])
    ax.set_zlim([-limit, limit])
    ax.view_init(elev=25, azim=45)

# ============ 2) 执行绘图 ============
try:
    # 加载原始长序列
    x_sub = load_raw_activity_data(RAW_DATA_PATH, SUBJECT_IDX, VAR_IDX, START_IDX, WINDOW_SIZE)
    
    print(f"\nUsing tau={TAU}")
    
    # 创建 2x2 的独立子图布局
    fig = plt.figure(figsize=(14, 12))
    rates = [0.0, 0.3, 0.6, 0.9]
    titles = ["0% Drop (Full)", "30% Drop", "60% Drop", "90% Drop"]

    for i, r in enumerate(rates):
        ax = fig.add_subplot(2, 2, i+1, projection='3d')
        plot_pure_manifold(x_sub, r, TAU, ax)
        ax.set_title(titles[i], fontsize=14, pad=10)

    plt.tight_layout()
    
    # 保存图片
    save_path = f"../predictions/psr_raw_subject{SUBJECT_IDX}_var{VAR_IDX}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nFigure saved to: {save_path}")
    
    plt.show()

except Exception as e:
    print(f"绘图过程中出错: {e}")
    import traceback
    traceback.print_exc()