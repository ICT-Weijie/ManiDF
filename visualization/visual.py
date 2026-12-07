import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# 定义 Lorenz 系统，用于演示延迟坐标重构。
def lorenz(state, t, sigma, rho, beta):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

# Lorenz 系统的经典混沌参数
sigma = 10.0
rho = 28.0
beta = 8.0 / 3.0
initial_state = [1.0, 1.0, 1.0]
t = np.linspace(0, 50, 5000)

# 解方程得到三维轨迹
states = odeint(lorenz, initial_state, t, args=(sigma, rho, beta))
x_signal = states[:, 0]  # 取一个坐标作为可观测信号

# 用同一信号在不同延迟下的取值重构相空间
# 设置延迟 tau 和 嵌入维度 m (这里为了画图设为 3)
tau = 10 
m = 3

# 构建重构坐标 
u = []
for i in range((m - 1) * tau, len(x_signal)):
    # 这里的公式对应论文公式 (5): u_i = (z_{i-(m-1)tau}, ..., z_i)
    point = [x_signal[i - 2*tau], x_signal[i - tau], x_signal[i]]
    u.append(point)
u = np.array(u)

# 3. 绘图可视化
fig = plt.figure(figsize=(12, 5))

# 左图：原始的一维时间序列
ax1 = fig.add_subplot(121)
ax1.plot(t[:1000], x_signal[:1000])
ax1.set_title("Original 1D Time Series (Signal)")
ax1.set_xlabel("Time")

# 右图：延迟坐标重构的三维轨迹
ax2 = fig.add_subplot(122, projection='3d')
ax2.plot(u[:, 0], u[:, 1], u[:, 2], lw=0.5, color='tab:blue')
ax2.set_title("Reconstructed Phase Space (Attractor)")
ax2.set_xlabel("Lag 2")
ax2.set_ylabel("Lag 1")
ax2.set_zlabel("Current")

plt.tight_layout()
plt.show()
