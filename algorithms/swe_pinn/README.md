# SWE-PINN：浅水方程约束的潮流场重建与路径规划

基于物理信息神经网络 (PINN) 和线性化浅水方程 (SWE) 约束，从稀疏浮标/DVL 观测中重建完整潮流场，并将其集成到 AUV 路径规划中。

## 当前状态说明

本目录已经完成从历史 `gym_ocean.pinn` 依赖到 `algorithms/swe_pinn/` 可维护源码的重构，但当前仍属于“部分闭环已打通、完整论文实验待补齐”的状态。

**当前已实现：**
- `TidalCurrentGenerator` 解析潮流场生成
- `SparseBuoySampler` 稀疏观测采样
- `TidalPINN` / `SWECompositeLoss` / `TidalPINNTrainer`
- `TidalPredictor` / `PINNCurrentObserver`
- 公平时序分割重建评估：`Zero`、`Climatology`、`fair Linear Interp`、`Harmonic + Spatial Interp`、`GP (spatiotemp)`
- `TimeExpandedAStar` 规划器（`time/energy` 双代价模式 + `speed_levels` 多档对水速度）
- 真实规划对比脚本：`Baseline-Straight`、`DVL-Reactive`、`SWE-PINN + A*`、`Oracle + A*`

**当前尚未补齐：**
- 多种子统计版 `Pure NN / PINN / Harmonic / GP` 主表
- 激活后的海岸线边界损失与开边界损失
- 规划层多 seed 主表与 regret 统计

## 目录结构

```
swe_pinn/
├── models/                     # PINN 网络与物理损失
│   ├── tidal_pinn.py           # TidalPINN 网络：分潮傅里叶编码 + Tanh MLP → (u, v, η)
│   └── swe_losses.py           # SWECompositeLoss：线性化 SWE 残差 + 数据拟合 + 边界条件
│
├── data/                       # 数据生成与采样
│   ├── tidal_generator.py      # TidalCurrentGenerator：解析潮流场生成器（多分潮叠加 + 空间调制）
│   └── sparse_sampler.py       # SparseBuoySampler：稀疏观测数据管理（浮标批量 + DVL 在线增量）
│
├── training/                   # 训练器
│   └── tidal_trainer.py        # TidalPINNTrainer：两阶段训练（Adam 粗优化 → L-BFGS 精化）+ 在线数据同化
│
├── tidal_predictor.py          # TidalPredictor：训练后推理接口（单点/批量/网格预测 + 预计算缓存 + 在线同化）
├── pinn_current_observer.py    # PINNCurrentObserver：机载 PINN 洋流感知器（加载权重 → DVL 缓冲 → 周期微调）
├── planner_astar.py            # TimeExpandedAStar：时间扩展 A* 全局路径规划器
│
├── train_tidal_pinn.py         # 训练脚本：构建数据 → 训练 PINN → 评估内插/外推精度
├── evaluate_pinn.py            # 评估脚本：PINN vs 多种重建基线公平时序分割对比
├── run_tidal_nav_comparison.py # DRL 对比实验：TidalNavEnv 下 Omniscient/PINN/Blind 三模式 PPO 训练与评估
└── run_optimal_planning_comparison.py  # A* 规划对比实验：直线盲飞 vs SWE-PINN+A* vs Oracle+A*
```

## 核心模块说明

### 模型层 (`models/`)

| 文件 | 类 | 说明 |
|------|------|------|
| `tidal_pinn.py` | `TidalPINN` | 输入 (x,y,t) 归一化坐标，通过分潮傅里叶编码捕获周期信号，MLP 输出 (u,v,η)。支持 `compute_derivatives()` 自动微分计算 SWE 所需的偏导数。 |
| `swe_losses.py` | `SWECompositeLoss` | 线性化 SWE 残差损失（动量方程 + 连续性方程），加权组合数据拟合损失和边界条件损失。自动处理归一化坐标到物理量的转换。 |

### 数据层 (`data/`)

| 文件 | 类 | 说明 |
|------|------|------|
| `tidal_generator.py` | `TidalCurrentGenerator` | 基于调和常数的解析潮流场，支持 M2/S2/K1/O1 多分潮叠加和抛物线空间调制。`TidalRegionConfig.make_strait_scenario()` 快速创建海峡测试场景。 |
| `sparse_sampler.py` | `SparseBuoySampler` | 管理浮标和 DVL 观测数据，提供归一化张量输出和配置点（collocation points）随机采样。 |

### 训练与推理

| 文件 | 类 | 说明 |
|------|------|------|
| `tidal_trainer.py` | `TidalPINNTrainer` | 两阶段训练：Adam 快速收敛 → L-BFGS 精细化。每步采样配置点计算 SWE 残差 + 稀疏数据拟合。支持在线微调（数据同化）。 |
| `tidal_predictor.py` | `TidalPredictor` | 训练后的统一推理接口。支持单点/批量/网格预测、预计算流场序列缓存（供 DRL 查表）、在线 DVL 同化。 |
| `pinn_current_observer.py` | `PINNCurrentObserver` | 封装 AUV 机载 PINN 的完整逻辑：加载权重 → DVL 测量缓冲 → 周期性在线微调 → 单点流速预测。供 `TidalNavEnv` 调用。 |

### 规划器

| 文件 | 类 | 说明 |
|------|------|------|
| `planner_astar.py` | `TimeExpandedAStar` | 在 (x, y, t) 三维时空图上的 A* 搜索，显式支持 `time/energy` 双模式；当启用 `speed_levels` 时可得到真正不同的能量最优策略，并已支持可选 `wait` 动作。 |

## 快速开始

```bash
# 训练 PINN（快速测试）
conda run -n auv python -m algorithms.swe_pinn.train_tidal_pinn --quick_test

# 完整训练（2000 Adam + 300 L-BFGS）
conda run -n auv python -m algorithms.swe_pinn.train_tidal_pinn \
    --n_epochs_adam 2000 --n_epochs_lbfgs 300 \
    --hidden_dim 128 --num_layers 4 \
    --train_hours 40 --total_hours 50

# 评估 PINN vs 基线
conda run -n auv python -m algorithms.swe_pinn.evaluate_pinn \
    --model algorithms/swe_pinn/output/checkpoints/tidal_pinn_final.pt

# 运行规划对比（真实 SWE-PINN + A*）
conda run -n auv python -m algorithms.swe_pinn.run_optimal_planning_comparison \
    --model algorithms/swe_pinn/output/checkpoints/round5_B_pinn_fixed_timeenc/tidal_pinn_final.pt

# 运行时间/能量双模式规划对比（第二轮 smoke）
conda run -n auv python -m algorithms.swe_pinn.run_optimal_planning_comparison \
    --model algorithms/swe_pinn/output/checkpoints/round5_B_pinn_fixed_timeenc/tidal_pinn_final.pt \
    --grid_resolution 500 --time_step_h 0.2 --max_expansions 12000 \
    --energy_speed_levels 1.0,1.5,2.0 \
    --output_dir algorithms/swe_pinn/result/planning_round2_energy_smoke

# 运行中心线穿越任务（更能区分 DVL-Reactive 与前瞻 A*）
conda run -n auv python -m algorithms.swe_pinn.run_optimal_planning_comparison \
    --model algorithms/swe_pinn/output/checkpoints/round5_B_pinn_fixed_timeenc/tidal_pinn_final.pt \
    --start_x 2000 --start_y 5000 --goal_x 18000 --goal_y 5000 \
    --start_t_h 0.0 --grid_resolution 500 --time_step_h 0.2 --max_expansions 12000 \
    --output_dir algorithms/swe_pinn/result/planning_round6_centerline_nowait_start0

# 当前推荐的强流多任务统计配置（有效口径）
conda run -n auv python -m algorithms.swe_pinn.run_planning_task_suite \
    --model algorithms/swe_pinn/output/checkpoints/round5_B_pinn_fixed_timeenc/tidal_pinn_final.pt \
    --tasks centerline,south_lane,north_lane \
    --phases 0,3,6,9 \
    --seeds 42 \
    --max_velocity 1.8 \
    --grid_resolution 500 --time_step_h 0.2 --max_expansions 12000 \
    --energy_speed_levels 1.0,1.5,2.0 \
    --output_dir algorithms/swe_pinn/result/planning_task_suite_stronger_flow_seed42

# 注意：若要做 generator 多 seed 主表，必须为每个 seed 提供对应重训的 PINN checkpoint；
# 不能直接拿单个 seed=42 模型去跨 seed 扫描，然后把 SWE-PINN 结果当正式统计。

# DRL 三模式对比（冒烟测试）
conda run -n auv python -m algorithms.swe_pinn.run_tidal_nav_comparison --mode smoke

# DRL 训练（omniscient / pinn / blind）
conda run -n auv python -m algorithms.swe_pinn.run_tidal_nav_comparison \
    --mode train --agent pinn --timesteps 1000000
```

## 使用建议

如果你要推进第一阶段闭环，建议按这个顺序：

1. `train_tidal_pinn.py`：先跑通训练
2. `evaluate_pinn.py`：固化当前 `PINN / Harmonic / GP / Linear Interp / Climatology` 结果
3. 继续补多 seed 的 `Pure NN` vs `PINN` 稳定性对比
4. 使用 `run_optimal_planning_comparison.py` 跑真实 `SWE-PINN + A*` 与 `Oracle + A*`
5. 基于已补齐的 `DVL-Reactive`，优先用 `run_planning_task_suite.py` 固化 `seed=42` 下的强流多任务、多时相结果
6. 若要继续做多 seed，先补“每个 generator seed 对应一个重训 checkpoint”的训练与评估流水线
