from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

# 隐藏层维度数据
hidden_dims = [16, 32, 64, 128, 256]  # 排序后的维度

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

# 为每个数据集创建柱状图
for dataset_name, data in datasets.items():
    fig, ax1 = plt.subplots(figsize=(10, 3))
    
    x = np.arange(len(hidden_dims))
    width = 0.35  # 柱宽
    
    # 计算指数
    mse_exp = get_exponent(data['MSE'])
    mae_exp = get_exponent(data['MAE'])
    
    # 左Y轴 - MSE柱状图
    color1 = '#1f77b4'  # 蓝色
    ax1.set_ylabel(f'MSE (×$10^{{{mse_exp}}}$)', color=color1, fontsize=16)
    bars1 = ax1.bar(x - width/2, data['MSE'], width, color=color1, alpha=0.8, label='MSE')
    ax1.tick_params(axis='y', labelcolor=color1, labelsize=14)
    ax1.tick_params(axis='x', labelsize=16)
    
    # 设置MSE轴范围和格式化
    mse_max = max(data['MSE'])
    ax1.set_ylim(0, mse_max * 1.3)
    ax1.yaxis.set_major_formatter(make_mantissa_formatter(mse_exp, precision=2))
    
    # 右Y轴 - MAE柱状图
    ax2 = ax1.twinx()
    color2 = '#d62728'  # 红色
    ax2.set_ylabel(f'MAE (×$10^{{{mae_exp}}}$)', color=color2, fontsize=16)
    bars2 = ax2.bar(x + width/2, data['MAE'], width, color=color2, alpha=0.8, label='MAE')
    ax2.tick_params(axis='y', labelcolor=color2, labelsize=14)
    
    # 设置MAE轴范围和格式化
    mae_max = max(data['MAE'])
    ax2.set_ylim(0, mae_max * 1.3)
    ax2.yaxis.set_major_formatter(make_mantissa_formatter(mae_exp, precision=2))
    
    # 设置X轴
    ax1.set_xticks(x)
    ax1.set_xticklabels(hidden_dims)
    
    # 合并图例
    ax1.legend([bars1, bars2], ['MSE', 'MAE'], loc='upper right', fontsize=16)
    
    # 添加网格
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(FIGURES_DIR / f'{dataset_name}_hidden_dim.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f'{dataset_name} 隐藏层维度图已保存')

print('\n所有柱状图已生成完成！')
