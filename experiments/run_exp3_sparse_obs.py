import numpy as np
import matplotlib.pyplot as plt
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

try:
    from thesis_core.model import Lorenz96
    from thesis_core.observation import ObservationOp
    from thesis_core.assimilation import Adjoint4DVar, Weak4DEnVar
except ImportError as e:
    print(f"Import Error: {e}")
    sys.exit(1)

def run_experiment_3():
    print("Running Experiment 3: Sparse Observation Test...")
    try:
        n_state = 40
        n_steps = 150 
        dt = 0.01
        
        model = Lorenz96(n_state=n_state)
        x0_true = np.ones(n_state) * 8.0
        x0_true[0] += 1.0
        true_traj = model.forward(x0_true, n_steps)
        
        # Sparse Mask (0-19 observed)
        mask = np.zeros(n_state, dtype=bool)
        mask[0:20] = True
        obs_op = ObservationOp(n_state, obs_std=0.4, mask=mask)
        obs_op.generate(true_traj, freq=5)
        
        xb = x0_true + np.random.normal(0, 0.5, n_state)
        B = 0.5**2 * np.eye(n_state)
        R = obs_op.get_R()
        Q = 0.05**2 * np.eye(n_state)
        
        var = Adjoint4DVar(model, obs_op, B, R)
        ana_4dvar = var.optimize(xb, n_steps, max_iter=30)
        
        envar = Weak4DEnVar(model, obs_op, B, R, Q, ens_size=60, loc_radius=6.0)
        ana_envar = envar.solve(xb, n_steps)
        
        err_4dvar = np.abs(ana_4dvar - true_traj)
        err_envar = np.abs(ana_envar - true_traj)
        
        # 解决中文显示问题
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        im1 = ax1.imshow(err_4dvar, aspect='auto', cmap='Reds', origin='lower')
        ax1.axvline(19.5, color='black', linestyle='--', alpha=0.5)
        ax1.set_title('4DVar 误差分布 (稀疏观测: 0-19) - 模型：Lorenz-96')
        ax1.set_xlabel('网格点'); ax1.set_ylabel('时间步')
        plt.colorbar(im1, ax=ax1, label='绝对误差')
        
        im2 = ax2.imshow(err_envar, aspect='auto', cmap='Reds', origin='lower')
        ax2.axvline(19.5, color='black', linestyle='--', alpha=0.5)
        ax2.set_title('4DEnVar 误差分布 (稀疏观测: 0-19) - 模型：Lorenz-96')
        ax2.set_xlabel('网格点'); ax2.set_ylabel('时间步')
        plt.colorbar(im2, ax=ax2, label='绝对误差')
        
        plt.tight_layout()
        plt.savefig('实验3_稀疏观测盲区修复对比.png', dpi=150)
        print("实验 3 完成。已保存：实验3_稀疏观测盲区修复对比.png")
    except Exception as e:
        print(f"Runtime Error in Exp 3: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_experiment_3()
