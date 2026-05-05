# Lorenz-96 Data Assimilation Comparison Project

本项目包含 Lorenz-96 模型的两种数据同化算法实现及其对比分析。

## 项目结构

- **`lorenz_4Dvar-main/`**: 弱约束 4D-Var (Adjoint-based) 算法实现。
- **`lorenz_4DEnvar-main/`**: 弱约束 4DEnVar (Ensemble-based) 算法实现，已使用 Numba 和 Joblib 加速。
- **`comparison_suite/`**: 综合对比实验脚本。
  - `compare_methods.py`: 核心对比脚本，分析两种算法在非线性、效率等维度的表现。

## 快速开始

### 1. 安装依赖
确保已安装 `numpy`, `scipy`, `matplotlib`, `numba`, `joblib`。

### 2. 运行对比实验
```bash
python comparison_suite/compare_methods.py
```

## 性能优化说明
1. **Numba 加速**：Lorenz 模型积分环节通过 `@njit` 提升了约 23 倍的速度。
2. **多线程并行**：
   - 4DEnVar 的集合成员积分已通过 `joblib` 实现多核并行。
   - 对比实验中的多组参数测试已实现并行化，显著缩短了实验运行时间。
