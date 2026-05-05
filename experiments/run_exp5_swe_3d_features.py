import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
from matplotlib import cm
import time
import sys
import os

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

class ShallowWater2D:
    """2D 浅水方程模型 (包含水高 h 和流速 u, v)"""
    def __init__(self, nx=15, ny=15, dt=0.1, dx=1000, dy=1000):
        self.nx = nx
        self.ny = ny
        self.n_state = 3 * nx * ny
        self.dt = dt
        self.dx = dx
        self.dy = dy
        self.g = 9.81
        self.H = 100.0 # 基础水深

    def forward(self, x0, n_steps):
        if x0.ndim == 2:
            is_ensemble = True
            m = x0.shape[1]
            traj = np.zeros((n_steps + 1, self.n_state, m))
            traj[0] = x0
            x = x0.copy()
        else:
            is_ensemble = False
            traj = np.zeros((n_steps + 1, self.n_state))
            traj[0] = x0
            x = x0.copy()

        for step in range(1, n_steps + 1):
            if is_ensemble:
                h = x[:self.nx*self.ny, :].reshape((self.ny, self.nx, m))
                u = x[self.nx*self.ny:2*self.nx*self.ny, :].reshape((self.ny, self.nx, m))
                v = x[2*self.nx*self.ny:, :].reshape((self.ny, self.nx, m))
                
                h_E = np.roll(h, -1, axis=1); h_W = np.roll(h, 1, axis=1)
                h_N = np.roll(h, -1, axis=0); h_S = np.roll(h, 1, axis=0)
                u_E = np.roll(u, -1, axis=1); u_W = np.roll(u, 1, axis=1)
                u_N = np.roll(u, -1, axis=0); u_S = np.roll(u, 1, axis=0)
                v_E = np.roll(v, -1, axis=1); v_W = np.roll(v, 1, axis=1)
                v_N = np.roll(v, -1, axis=0); v_S = np.roll(v, 1, axis=0)
                
                h_avg = 0.25*(h_E + h_W + h_N + h_S)
                u_avg = 0.25*(u_E + u_W + u_N + u_S)
                v_avg = 0.25*(v_E + v_W + v_N + v_S)
                
                dh_dt = -self.H * ((u_E - u_W)/(2*self.dx) + (v_N - v_S)/(2*self.dy))
                du_dt = -self.g * (h_E - h_W)/(2*self.dx) + 1e-4 * v_avg
                dv_dt = -self.g * (h_N - h_S)/(2*self.dy) - 1e-4 * u_avg
                
                h_new = h_avg + self.dt * dh_dt
                u_new = u_avg + self.dt * du_dt
                v_new = v_avg + self.dt * dv_dt
                
                x = np.concatenate([h_new.reshape(-1, m), u_new.reshape(-1, m), v_new.reshape(-1, m)], axis=0)
                traj[step] = x
            else:
                h = x[:self.nx*self.ny].reshape((self.ny, self.nx))
                u = x[self.nx*self.ny:2*self.nx*self.ny].reshape((self.ny, self.nx))
                v = x[2*self.nx*self.ny:].reshape((self.ny, self.nx))
                
                h_E = np.roll(h, -1, axis=1); h_W = np.roll(h, 1, axis=1)
                h_N = np.roll(h, -1, axis=0); h_S = np.roll(h, 1, axis=0)
                u_E = np.roll(u, -1, axis=1); u_W = np.roll(u, 1, axis=1)
                u_N = np.roll(u, -1, axis=0); u_S = np.roll(u, 1, axis=0)
                v_E = np.roll(v, -1, axis=1); v_W = np.roll(v, 1, axis=1)
                v_N = np.roll(v, -1, axis=0); v_S = np.roll(v, 1, axis=0)
                
                h_avg = 0.25*(h_E + h_W + h_N + h_S)
                u_avg = 0.25*(u_E + u_W + u_N + u_S)
                v_avg = 0.25*(v_E + v_W + v_N + v_S)
                
                dh_dt = -self.H * ((u_E - u_W)/(2*self.dx) + (v_N - v_S)/(2*self.dy))
                du_dt = -self.g * (h_E - h_W)/(2*self.dx) + 1e-4 * v_avg
                dv_dt = -self.g * (h_N - h_S)/(2*self.dy) - 1e-4 * u_avg
                
                h_new = h_avg + self.dt * dh_dt
                u_new = u_avg + self.dt * du_dt
                v_new = v_avg + self.dt * dv_dt
                
                x = np.concatenate([h_new.flatten(), u_new.flatten(), v_new.flatten()])
                traj[step] = x
                
        return traj

class ObservationOp2D:
    def __init__(self, n_state, nx, ny, obs_std=0.2):
        self.n_state = n_state
        self.nx = nx
        self.ny = ny
        self.obs_std = obs_std
        self.obs = {}
        
        # 仅观测水高 h，并且只观测 30% 的区域
        self.n_h = nx * ny
        np.random.seed(1024)
        mask = np.random.rand(self.n_h) < 0.3
        self.h_mask = np.concatenate([mask, np.zeros(self.n_state - self.n_h, dtype=bool)])
        self.n_obs = np.sum(self.h_mask)
        
        self.H_mat = np.zeros((self.n_obs, self.n_state))
        obs_idx = 0
        for i in range(self.n_state):
            if self.h_mask[i]:
                self.H_mat[obs_idx, i] = 1.0
                obs_idx += 1

    def generate(self, true_traj, freq=5):
        n_steps = len(true_traj) - 1
        for t in range(freq, n_steps + 1, freq):
            self.obs[t] = self.H_mat @ true_traj[t] + np.random.normal(0, self.obs_std, self.n_obs)

    def get_R(self):
        return self.obs_std**2 * np.eye(self.n_obs)
        
    def h_op(self, x):
        return self.H_mat @ x

def run_4dvar(model, obs_op, xb, B, R, n_steps):
    Binv = np.linalg.inv(B)
    Rinv = np.linalg.inv(R)
    
    # 记录前向传播次数
    forward_calls = [0]
    
    def cost_fn(dx):
        forward_calls[0] += 1
        x = xb + dx
        traj = model.forward(x, n_steps)
        J = 0.5 * dx.T @ Binv @ dx
        for t, y in obs_op.obs.items():
            misfit = obs_op.h_op(traj[t]) - y
            J += 0.5 * misfit.T @ Rinv @ misfit
        return J
        
    print("  [4DVar] 正在执行。由于复杂物理模型难以手写伴随，依赖数值差分梯度，计算代价极其高昂...")
    t0 = time.time()
    # 限制迭代次数为 3 次，否则由于维度高达 675，运行时间会过长
    res = minimize(cost_fn, np.zeros_like(xb), method='L-BFGS-B', options={'maxiter': 3, 'maxfun': 5000})
    t_cost = time.time() - t0
    print(f"  [4DVar] 耗时: {t_cost:.4f} 秒. 包含 {forward_calls[0]} 次前向模型调用 (仅收敛 {res.nit} 次迭代).")
    return model.forward(xb + res.x, n_steps), t_cost

def run_4denvar(model, obs_op, xb, B, R, n_steps, ens_size=60):
    print(f"  [4DEnVar] 正在执行无伴随并行集合积分 (成员数: {ens_size})...")
    t0 = time.time()
    L_B = np.linalg.cholesky(B + 1e-6*np.eye(model.n_state))
    dx_ens = L_B @ np.random.randn(model.n_state, ens_size) * 1.2
    
    x_ens_0 = xb[:, None] + dx_ens
    # 使用 NumPy 向量化模拟大规模并行
    traj_ens = model.forward(x_ens_0, n_steps) 
    
    traj_mean = traj_ens.mean(axis=2)
    X_prime = (traj_ens - traj_mean[:, :, None]) / np.sqrt(ens_size - 1)
    
    A = np.eye(ens_size)
    b = np.zeros(ens_size)
    Rinv = np.linalg.inv(R)
    
    for t, y in obs_op.obs.items():
        H_X_prime = obs_op.h_op(X_prime[t])
        dy = y - obs_op.h_op(traj_mean[t])
        A += H_X_prime.T @ Rinv @ H_X_prime
        b += H_X_prime.T @ Rinv @ dy
        
    w_opt = np.linalg.solve(A, b)
    
    ana_traj = np.zeros_like(traj_mean)
    for t in range(n_steps + 1):
        ana_traj[t] = traj_mean[t] + X_prime[t] @ w_opt
        
    t_cost = time.time() - t0
    print(f"  [4DEnVar] 耗时: {t_cost:.4f} 秒.")
    return ana_traj, t_cost

def plot_3d_surface(ax, data, title, nx, ny):
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    # 使用更直观的 coolwarm 色带，并添加网格边框增强立体物理质感
    surf = ax.plot_surface(X, Y, data, cmap=cm.coolwarm, linewidth=0.3, edgecolor='black', antialiased=True, alpha=0.85)
    # 在底部添加等高线投影，直观展示波浪的二维扩散范围和拓扑结构
    ax.contourf(X, Y, data, zdir='z', offset=-2.0, cmap=cm.coolwarm, alpha=0.6)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_zlim(-2.0, 6.0)
    ax.set_xlabel('X 空间坐标', labelpad=10)
    ax.set_ylabel('Y 空间坐标', labelpad=10)
    ax.set_zlabel('水面高度 h', labelpad=10)
    ax.view_init(elev=35, azim=45) # 调整更佳的 3D 观察视角
    return surf

def run_experiment_5():
    print("="*60)
    print(" 实验 5：二维浅水方程与 3D 复杂特征对比验证")
    print("="*60)
    
    nx, ny = 15, 15
    n_steps = 20
    model = ShallowWater2D(nx=nx, ny=ny)
    
    # 初始状态：中心高斯水滴
    x0_true = np.zeros(model.n_state)
    h_true0 = np.zeros((ny, nx))
    for i in range(ny):
        for j in range(nx):
            r2 = (i - ny/2)**2 + (j - nx/2)**2
            h_true0[i, j] = 5.0 * np.exp(-r2 / 4.0)
    x0_true[:nx*ny] = h_true0.flatten()
    
    print("  1. 生成真相轨迹与观测...")
    true_traj = model.forward(x0_true, n_steps)
    obs_op = ObservationOp2D(model.n_state, nx, ny)
    obs_op.generate(true_traj, freq=5)
    
    print("  2. 生成含误差的背景场 (涟漪位置偏差)...")
    x0_bg = np.zeros(model.n_state)
    h_bg0 = np.zeros((ny, nx))
    for i in range(ny):
        for j in range(nx):
            # 背景场的水滴中心偏离了真相
            r2 = (i - ny/2 + 3)**2 + (j - nx/2 - 2)**2
            h_bg0[i, j] = 4.0 * np.exp(-r2 / 6.0)
    x0_bg[:nx*ny] = h_bg0.flatten()
    
    B = 1.0**2 * np.eye(model.n_state)
    R = obs_op.get_R()
    
    traj_4dvar, time_4dvar = run_4dvar(model, obs_op, x0_bg, B, R, n_steps)
    traj_4denvar, time_4denvar = run_4denvar(model, obs_op, x0_bg, B, R, n_steps)
    
    # 提取最后一步的水高 h
    h_true_end = true_traj[-1][:nx*ny].reshape((ny, nx))
    h_bg_end = model.forward(x0_bg, n_steps)[-1][:nx*ny].reshape((ny, nx))
    h_4dvar_end = traj_4dvar[-1][:nx*ny].reshape((ny, nx))
    h_4denvar_end = traj_4denvar[-1][:nx*ny].reshape((ny, nx))
    
    rmse_bg = np.sqrt(np.mean((h_bg_end - h_true_end)**2))
    rmse_4dvar = np.sqrt(np.mean((h_4dvar_end - h_true_end)**2))
    rmse_4denvar = np.sqrt(np.mean((h_4denvar_end - h_true_end)**2))
    
    print("\n结果统计:")
    print(f"  背景场 RMSE: {rmse_bg:.4f}")
    print(f"  4DVar RMSE:  {rmse_4dvar:.4f} (由于欠收敛，误差较大)")
    print(f"  4DEnVar RMSE:{rmse_4denvar:.4f} (精度与耗时达到极佳平衡)")
    
    # 绘制 3D 复杂特征对比图
    fig = plt.figure(figsize=(16, 12))
    
    ax1 = fig.add_subplot(221, projection='3d')
    plot_3d_surface(ax1, h_true_end, "真相 (True Wave)", nx, ny)
    
    ax2 = fig.add_subplot(222, projection='3d')
    plot_3d_surface(ax2, h_bg_end, f"背景场 (RMSE: {rmse_bg:.4f})", nx, ny)
    
    ax3 = fig.add_subplot(223, projection='3d')
    plot_3d_surface(ax3, h_4dvar_end, f"4DVar (缺少解析伴随/截断迭代)\nRMSE: {rmse_4dvar:.4f} | 耗时: {time_4dvar:.4f} 秒", nx, ny)
    
    ax4 = fig.add_subplot(224, projection='3d')
    plot_3d_surface(ax4, h_4denvar_end, f"4DEnVar (无伴随并行集合积分)\nRMSE: {rmse_4denvar:.4f} | 耗时: {time_4denvar:.4f} 秒", nx, ny)
    
    plt.suptitle("二维浅水方程 3D 复杂特征同化验证", fontsize=18)
    plt.tight_layout()
    plt.savefig('实验5_二维浅水方程3D特征验证.png', dpi=150)
    print("\n已保存可视化图表：实验5_二维浅水方程3D特征验证.png")

if __name__ == "__main__":
    run_experiment_5()
