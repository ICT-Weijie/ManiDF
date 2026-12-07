from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from math import pi

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# 隐藏层维度数据
hidden_dims = ['16', '32', '64', '128', '256']

# 原始数据（按维度 16, 32, 64, 128, 256 顺序）
datasets = {
    'USHCN': {
        'MSE': [0.52749, 0.53962, 0.52882, 0.498, 0.52264],
        'MAE': [0.32561, 0.32495, 0.32914, 0.309, 0.31622]
    },
    'PhysioNet': {
        'MSE': [0.00562, 0.00548, 0.00498, 0.00527, 0.0054],
        'MAE': [0.03918, 0.03836, 0.0371, 0.03737, 0.03922]
    },
    'MIMIC': {
        'MSE': [0.01777, 0.0186, 0.01721, 0.01773, 0.03356],
        'MAE': [0.07342, 0.07456, 0.0721, 0.07315, 0.11486]
    },
    'Activity': {
        'MSE': [0.00267, 0.00257, 0.00277, 0.00287, 0.0027],
        'MAE': [0.03215, 0.031, 0.03199, 0.03364, 0.03193]
    }
}

# 好看的配色方案
colors = {
    'USHCN': '#3498db',      # 蓝色
    'PhysioNet': '#e74c3c',  # 红色
    'MIMIC': '#2ecc71',      # 绿色
    'Activity': '#9b59b6'    # 紫色
}

def normalize_data(data_dict, metric):
    """对数据进行min-max标准化，使各数据集可比较"""
    all_values = []
    for dataset in data_dict.values():
        all_values.extend(dataset[metric])
    min_val, max_val = min(all_values), max(all_values)
    
    normalized = {}
    for name, dataset in data_dict.items():
        # 反向标准化：值越小越好，标准化后越大（靠近外圈）
        normalized[name] = [(max_val - v) / (max_val - min_val) * 0.8 + 0.2 for v in dataset[metric]]
    return normalized

def draw_radar(metric, filename):
    # 标准化数据
    norm_data = normalize_data(datasets, metric)
    
    # 雷达图设置
    num_vars = len(hidden_dims)
    angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]
    angles += angles[:1]  # 闭合
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
    
    # 绘制每个数据集
    for name, values in norm_data.items():
        values_closed = values + values[:1]  # 闭合数据
        ax.plot(angles, values_closed, 'o-', linewidth=2.5, 
                label=name, color=colors[name], markersize=8)
        ax.fill(angles, values_closed, alpha=0.15, color=colors[name])
    
    # 设置雷达图标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(hidden_dims, fontsize=14, fontweight='bold')
    
    # 设置径向标签
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['', '', '', '', ''], fontsize=10)
    
    # 添加标题和图例
    ax.set_title(f'{metric} Comparison\n(outer = better)', fontsize=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=12, frameon=True)
    
    # 网格样式
    ax.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'{metric} 雷达图已保存')

# 生成两个雷达图
draw_radar('MSE', 'hidden_dim_radar_MSE.png')
draw_radar('MAE', 'hidden_dim_radar_MAE.png')

print('\n两个雷达图已生成完成！')
