import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Robust path handling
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

def run_experiment_2():
    print("Running Experiment 2: Structural Error Test...")
    try:
        n_state = 40
        n_steps = 100 
        dt = 0.01
        
        # 1. Truth: Imperfect Physics
        model_true = Lorenz96(n_state=n_state, structural_error=True)
        x0_true = np.ones(n_state) * 8.0
        x0_true[0] += 1.0
        true_traj = model_true.forward(x0_true, n_steps)
        
        # 2. Assimilation Model: Simplified Physics
        model_assm = Lorenz96(n_state=n_state, structural_error=False)
        
        # 3. Observations
        obs_op = ObservationOp(n_state, obs_std=0.5)
        obs_op.generate(true_traj, freq=5)
        
        # 4. Background
        xb = x0_true + np.random.normal(0, 0.5, n_state)
        B = 0.5**2 * np.eye(n_state)
        R = obs_op.get_R()
        Q_weak = 0.1**2 * np.eye(n_state)
        
        # 5. Run Assimilations
        var_strong = Adjoint4DVar(model_assm, obs_op, B, R)
        ana_4dvar = var_strong.optimize(xb, n_steps, max_iter=30)
        
        envar_weak = Weak4DEnVar(model_assm, obs_op, B, R, Q_weak, ens_size=60)
        ana_envar = envar_weak.solve(xb, n_steps, inflation=1.2)
        
        rmse_4d = np.linalg.norm(ana_4dvar - true_traj, axis=1)
        rmse_en = np.linalg.norm(ana_envar - true_traj, axis=1)
        
        # 解决中文显示问题
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(true_traj[:, 0], 'k-', label='真实轨迹 (含结构误差)')
        plt.plot(ana_4dvar[:, 0], 'r--', label='4DVar (强约束)')
        plt.plot(ana_envar[:, 0], 'b-', label='4DEnVar (弱约束)')
        plt.title('状态变量轨迹 (节点 0) - 模型：Lorenz-96')
        plt.xlabel('时间步'); plt.ylabel('状态值')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(rmse_4d, 'r--', label='4DVar 误差 (RMSE)')
        plt.plot(rmse_en, 'b-', label='4DEnVar 误差 (RMSE)')
        plt.title('随时间演化的 RMSE')
        plt.xlabel('时间步'); plt.ylabel('RMSE')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('实验2_结构误差鲁棒性测试.png', dpi=150)
        print("实验 2 完成。已保存：实验2_结构误差鲁棒性测试.png")
    except Exception as e:
        print(f"Runtime Error in Exp 2: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_experiment_2()
