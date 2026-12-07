from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# 数据
windows = [5, 10, 20, 30, 40, 50]

datasets = {
    'USHCN': {
        'MSE': [0.52445, 0.498, 0.52182, 0.52382, 0.52579, 0.52307],
        'MAE': [0.31327, 0.30849, 0.309, 0.31763, 0.3187, 0.31622]
    },
    'PhysioNet': {
        'MSE': [0.00513, 0.00498, 0.00519, 0.00524, 0.00525, 0.00528],
        'MAE': [0.03761, 0.0371, 0.03724, 0.03768, 0.03778, 0.03757]
    },
    'MIMIC': {
        'MSE': [0.01809, 0.0172, 0.01771, 0.01815, 0.01797, 0.01783],
        'MAE': [0.07753, 0.0721, 0.07317, 0.07526, 0.07838, 0.07434]
    },
    'Activity': {
        'MSE': [0.00262, 0.00257, 0.00264, 0.00265, 0.00267, 0.00262],
        'MAE': [0.03155, 0.031, 0.0312, 0.0314, 0.0315, 0.0314]
    }
}

def get_exponent(values):
    """根据数据范围计算合适的指数"""
    max_val = max(abs(v) for v in values)
    if max_val == 0:
        return 0
    return int(np.floor(np.log10(max_val)))

def make_mantissa_formatter(exponent, precision=2):
    """创建只显示尾数的格式化器"""
    def formatter(x, pos):
        if x == 0:
            return '0'
        mantissa = x / (10 ** exponent)
        return f'{mantissa:.{precision}f}'
    return FuncFormatter(formatter)

# 为每个数据集创建图
for dataset_name, data in datasets.items():
    fig, ax1 = plt.subplots(figsize=(10, 3))
    
    # 计算y轴范围，扩大来减少波动感
    mse_min, mse_max = min(data['MSE']), max(data['MSE'])
    mae_min, mae_max = min(data['MAE']), max(data['MAE'])
    
    mse_range = mse_max - mse_min
    mae_range = mae_max - mae_min
    
    # 扩大y轴范围
    mse_margin = mse_range * 3
    mae_margin = mae_range * 3
    
    # 计算指数
    mse_exp = get_exponent(data['MSE'])
    mae_exp = get_exponent(data['MAE'])
    
    # 左Y轴 - MSE
    color1 = '#1f77b4'  # 蓝色
    # ax1.set_xlabel('Window Size', fontsize=12)
    ax1.set_ylabel(f'MSE (×$10^{{{mse_exp}}}$)', color=color1, fontsize=16)
    line1 = ax1.plot(windows, data['MSE'], 'o-', color=color1, linewidth=2, 
                     markersize=10, label='MSE')
    ax1.tick_params(axis='y', labelcolor=color1, labelsize=14)
    ax1.tick_params(axis='x', labelsize=16)
    
    # 设置MSE轴范围和格式化 - 下方多留空间，曲线偏上
    ax1.set_ylim(mse_min - mse_margin * 1.15, mse_max + mse_margin * 1.15)
    ax1.yaxis.set_major_formatter(make_mantissa_formatter(mse_exp, precision=2))
    
    # 右Y轴 - MAE
    ax2 = ax1.twinx()
    color2 = '#d62728'  # 红色
    ax2.set_ylabel(f'MAE (×$10^{{{mae_exp}}}$)', color=color2, fontsize=16)
    line2 = ax2.plot(windows, data['MAE'], 's--', color=color2, linewidth=2, 
                     markersize=10, label='MAE')
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=14)
    
    # 设置MAE轴范围和格式化 - 上方多留空间，曲线偏下
    ax2.set_ylim(mae_min - mae_margin * 0.5, mae_max + mae_margin * 2)
    ax2.yaxis.set_major_formatter(make_mantissa_formatter(mae_exp, precision=2))
    
    # 设置X轴
    ax1.set_xticks(windows)
    ax1.set_xticklabels(windows)
    
    # # 添加标题
    # plt.title(f'{dataset_name} - MSE & MAE vs Window Size', fontsize=14, fontweight='bold')
    
    # 合并图例
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='upper right', fontsize=16)
    
    # 添加网格
    ax1.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(FIGURES_DIR / f'{dataset_name}_dual_axis.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f'{dataset_name} 图已保存')

print('\n所有图表已生成完成！')
