import numpy as np
import matplotlib.pyplot as plt
import sys
import os
import time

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

def run_experiment_4():
    print("Running Experiment 4: Efficiency Test...")
    try:
        n_state = 60 # Reduced from 100 for stability
        n_steps = 80
        dt = 0.01
        
        model = Lorenz96(n_state=n_state)
        x0_true = np.ones(n_state) * 8.0
        x0_true[0] += 1.0
        true_traj = model.forward(x0_true, n_steps)
        
        obs_op = ObservationOp(n_state, obs_std=0.5)
        obs_op.generate(true_traj, freq=5)
        
        xb = x0_true + np.random.normal(0, 0.8, n_state)
        B = 0.8**2 * np.eye(n_state)
        R = obs_op.get_R()
        Q = 0.1**2 * np.eye(n_state)
        
        times_4d, rmses_4d = [], []
        times_en, rmses_en = [], []
        
        for iters in [5, 10, 20]:
            print(f"  Testing 4DVar (iter={iters})...")
            var = Adjoint4DVar(model, obs_op, B, R)
            t_start = time.time()
            ana = var.optimize(xb, n_steps, max_iter=iters)
            times_4d.append(time.time() - t_start)
            rmses_4d.append(np.mean(np.linalg.norm(ana - true_traj, axis=1)))
            
        for m in [20, 40, 80]:
            print(f"  Testing 4DEnVar (M={m})...")
            envar = Weak4DEnVar(model, obs_op, B, R, Q, ens_size=m)
            t_start = time.time()
            ana = envar.solve(xb, n_steps)
            times_en.append(time.time() - t_start)
            rmses_en.append(np.mean(np.linalg.norm(ana - true_traj, axis=1)))
            
        # 解决中文显示问题
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False

        plt.figure(figsize=(10, 6))
        plt.plot(times_4d, rmses_4d, 'ro--', label='4DVar (伴随)')
        plt.plot(times_en, rmses_en, 'bs-', label='4DEnVar (集合)')
        plt.xlabel('计算时间 (s)'); plt.ylabel('均方根误差 (RMSE)')
        plt.title('实验 4：精度与效率的折衷 (模型：Lorenz-96)')
        plt.grid(True, alpha=0.3); plt.legend()
        plt.savefig('实验4_精度与效率对比图.png', dpi=150)
        print("实验 4 完成。已保存：实验4_精度与效率对比图.png")
    except Exception as e:
        print(f"Runtime Error in Exp 4: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_experiment_4()
