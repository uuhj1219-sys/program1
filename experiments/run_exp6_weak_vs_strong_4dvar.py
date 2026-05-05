import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Robust path handling: add project root to sys.path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from thesis_core.model import Lorenz96
from thesis_core.observation import ObservationOp
from thesis_core.assimilation import Adjoint4DVar

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def run_experiment_6():
    print("="*60)
    print(" 实验 6：强约束 4DVAR 与 弱约束 4DVAR 的核心对比 (模型误差)")
    print("="*60)
    
    n_state = 40
    n_steps = 100 
    dt = 0.01
    np.random.seed(42)
    
    # 1. 真实世界 (包含结构误差: 阻尼 + 周期性波动)
    model_true = Lorenz96(n_state=n_state, structural_error=True)
    x0_true = np.ones(n_state) * 8.0 + np.random.normal(0, 0.1, n_state)
    true_traj = model_true.forward(x0_true, n_steps)
    
    # 2. 同化模型 (完美假设, 无结构误差)
    model_assm = Lorenz96(n_state=n_state, structural_error=False)
    
    # 3. 观测算子
    obs_op = ObservationOp(n_state, obs_std=0.5)
    obs_op.generate(true_traj, freq=5)
    
    # 4. 背景场与协方差矩阵
    xb = x0_true + np.random.normal(0, 0.8, n_state)
    B = 0.8**2 * np.eye(n_state)
    R = obs_op.get_R()
    
    # 关键参数：模型误差协方差矩阵 Q
    # 强约束 4DVAR: 假设 Q=0 (不存在模型误差)
    # 弱约束 4DVAR: 允许存在模型误差，通过 Q 约束误差范围
    Q = 0.15**2 * np.eye(n_state)
    
    # 5. 强约束 4DVAR (SC-4DVAR)
    print("  [SC-4DVAR] 正在运行强约束 4DVAR (假设模型完美)...")
    var_strong = Adjoint4DVar(model_assm, obs_op, B, R) # 不传入 Q
    ana_strong = var_strong.optimize(xb, n_steps, max_iter=60)
    
    # 6. 弱约束 4DVAR (WC-4DVAR)
    print("  [WC-4DVAR] 正在运行弱约束 4DVAR (联合优化初始场 x0 与模型误差 eta)...")
    var_weak = Adjoint4DVar(model_assm, obs_op, B, R, Q) # 传入 Q
    ana_weak = var_weak.optimize(xb, n_steps, max_iter=100)
    
    # 7. 计算真实的模型误差 eta
    true_etas = np.zeros((n_steps, n_state))
    for t in range(n_steps):
        x = true_traj[t]
        time = t * dt
        # 真实的每步物理误差 = 真实模型积分结果 - 完美模型积分结果
        true_etas[t] = model_true.step_rk4(x, time) - model_assm.step_rk4(x, time)
        
    estimated_etas = var_weak.etas_opt # 提取弱约束 4DVAR 估计的模型误差
    
    # ================= 绘制对比图 =================
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # 子图 1：状态轨迹对比
    ax1 = axes[0]
    node = 15 # 选取中间某个网格点展示
    time_axis = np.arange(n_steps + 1) * dt
    
    obs_times = sorted(list(obs_op.obs.keys()))
    obs_values = [obs_op.obs[t][node] for t in obs_times]
    obs_time_axis = [t * dt for t in obs_times]
    
    ax1.plot(time_axis, true_traj[:, node], 'k-', linewidth=2, label='真相 (True Trajectory)')
    ax1.plot(obs_time_axis, obs_values, 'k*', markersize=8, label='观测 (Observations)')
    ax1.plot(time_axis, ana_strong[:, node], 'r--', linewidth=2, label=f'强约束 SC-4DVAR (RMSE: {np.mean(np.linalg.norm(ana_strong-true_traj, axis=1)):.3f})')
    ax1.plot(time_axis, ana_weak[:, node], 'b-', linewidth=2, label=f'弱约束 WC-4DVAR (RMSE: {np.mean(np.linalg.norm(ana_weak-true_traj, axis=1)):.3f})')
    
    ax1.set_title('图(a): 状态轨迹追踪对比 (节点 15)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('状态值 $x$', fontsize=12)
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # 子图 2：模型误差 (eta) 估计对比
    ax2 = axes[1]
    time_axis_eta = np.arange(1, n_steps + 1) * dt
    
    ax2.plot(time_axis_eta, true_etas[:, node], 'k-', linewidth=2, label=r'真实物理模型误差 $\eta_{true}$')
    ax2.plot(time_axis_eta, estimated_etas[:, node], 'b--', linewidth=2, label=r'弱约束 4DVAR 估计误差 $\eta_{est}$')
    ax2.axhline(0, color='gray', linestyle=':')
    
    ax2.set_title(r'图(b): 弱约束 4DVAR 对物理模型未知误差 $\eta$ 的反演能力', fontsize=14, fontweight='bold')
    ax2.set_xlabel('时间 (s)', fontsize=12)
    ax2.set_ylabel(r'模型误差强迫项 $\eta$', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('实验6_强弱约束4DVAR对比与误差反演.png', dpi=150)
    print("\n实验 6 成功！这完美契合了【带弱约束的4DVAR同化算法的研究】这一毕设主题。")
    print("图表已保存至：实验6_强弱约束4DVAR对比与误差反演.png")

if __name__ == "__main__":
    run_experiment_6()
