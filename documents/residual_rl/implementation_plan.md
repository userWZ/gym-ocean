---
title: 残差强化学习 (Residual RL) 实施方案
version: 2.0.0
created: 2026-02-28
updated: 2026-04-13
author: Wang Zihao
status: published
---

# 残差强化学习 (Residual RL) 实施方案

## 一、研究概述

### 1.1 核心思想

传统 RL 从零学习 AUV 控制策略 `u = π_RL(s)`，面临高训练成本和安全风险。残差 RL 将控制分解为：

```
u = π_base(s) + Δπ_RL(s)
```

其中 `π_base` 是经典 PID/LOS 控制器（已验证、安全），`Δπ_RL` 是 RL 学到的残差修正量（有限幅度）。即使 RL 完全失效（输出零），系统仍由 PID 兜底。

### 1.2 双技术路线

| 模式 | 融合公式 | 适用 |
|------|---------|------|
| Additive (Res-PPO) | `u = u_PID + α × Δu_RL` | 固定幅度修正 |
| Adaptive (AR-PPO) | `u = g(s) × u_RL + (1-g(s)) × u_PID` | 状态条件融合 |

### 1.3 与现有代码的关系

| 组件 | 代码路径 | 状态 |
|------|---------|------|
| PID 控制器 (PathFollowing) | `algorithms/baseline/classical/path_following/pid.py` | ✅ 已实现 |
| PID 控制器 (TerrainFollowing) | `algorithms/baseline/classical/terrain_following/pid.py` | ✅ 已实现 |
| PID 控制器 (Hover) | `algorithms/baseline/classical/hover/pid.py` | ✅ 已实现 |
| LQR 控制器 (Hover) | `algorithms/baseline/classical/hover/lqr.py` | ✅ 已实现 |
| PD 控制器 (TrajectoryTracking) | `algorithms/baseline/classical/trajectory_tracking/pd.py` | ✅ 已实现 |
| Docking PID | `algorithms/baseline/classical/docking/pid.py` | ✅ 已实现 |
| ResidualRLWrapper | `gym_ocean/envs/wrappers/residual/wrapper.py` | ✅ 已实现 |
| AdaptiveResidualRLWrapper | `gym_ocean/envs/wrappers/residual/wrapper.py` | ✅ 已实现 |
| GatingNetwork | `gym_ocean/envs/wrappers/residual/gating.py` | ✅ 已实现 |
| AdaptiveResidualExtractor | `gym_ocean/envs/wrappers/residual/gating.py` | ✅ 已实现 |
| 基线适配器 (6 个) | `gym_ocean/envs/wrappers/residual/baseline_adapters.py` | ✅ 已实现 |
| 训练脚本 | `algorithms/residual_rl/train_residual.py` | ✅ 已修复 adaptive |
| 综合评估脚本 | `algorithms/residual_rl/evaluate.py` | ✅ 已重写 |
| 论文实验编排 | `algorithms/residual_rl/run_paper_experiments.py` | ✅ 已实现 |

---

## 二、系统架构

### 2.1 整体数据流

```
 RL Agent (PPO/SAC)                    ResidualRLWrapper
      │                     ┌─────────────────────────────────────────┐
      │ Δu ∈ [-1,1]^d      │                                         │
      ▼                     │  ┌──────────────┐                       │
  ┌────────┐               │  │  Baseline     │  u_base              │
  │Residual│───────────────►│  │  Controller   ├────────┐             │
  │ Action │               │  │  (PID/LOS)    │        │             │
  └────────┘               │  └──────┬────────┘   ┌────▼────┐        │
                            │         │            │ Action  │ u_final│   ┌───────────┐
                            │         │            │ Combiner├───────►│──►│BaseAUVEnv │
                            │         │ obs        │ clip()  │        │   │ (6-DOF)   │
      ┌────────┐           │         ▼            └─────────┘        │   └─────┬─────┘
      │Augmented│◄──────────│  ┌────────────┐                         │         │
      │  Obs    │           │  │  Obs Space  │◄── env.obs + u_base    │         │
      └────────┘           │  │  Augmentor  │                         │    obs, r, done
                            │  └────────────┘                         │
                            └─────────────────────────────────────────┘
```

### 2.2 动作组合策略

**Additive 模式**：RL agent 输出归一化残差 `Δu ∈ [-1, 1]`：

```python
residual_scaled = residual_action * residual_scale * action_range
u_final = np.clip(u_base + residual_scaled, action_low, action_high)
```

**Adaptive 模式**：RL agent 输出完整动作 `u_RL`，由门控网络决定融合权重：

```python
g = gating_network.get_gate_value(obs)   # g ∈ [0, 1]
u_final = g * u_RL + (1 - g) * u_base
```

### 2.3 观测空间增强

原始观测 + 基线动作拼接：

```python
augmented_obs = np.concatenate([original_obs, u_base])
```

增强的意义：让 RL agent 知道"基线打算做什么"，从而学习更有针对性的修正。

### 2.4 基线控制器适配器

6 个控制器适配器通过统一的 `BaselineController` 接口封装，由 `create_baseline_controller()` 工厂创建：

| 名称 | 任务 | 控制器源码 |
|------|------|-----------|
| `pid` | PathFollowing | `algorithms/baseline/classical/path_following/pid.py` |
| `los_pid` | TerrainFollowing | `algorithms/baseline/classical/terrain_following/pid.py` |
| `hover_pid` | Hover | `algorithms/baseline/classical/hover/pid.py` |
| `hover_lqr` | Hover | `algorithms/baseline/classical/hover/lqr.py` |
| `trajectory_tracking` | TrajectoryTracking | `algorithms/baseline/classical/trajectory_tracking/pd.py` |
| `docking_pid` | Docking | `algorithms/baseline/classical/docking/pid.py` |

---

## 三、训练管线

### 3.1 Stage I: Offline 数据收集

使用 `algorithms/residual_rl/collect_pid_data.py` 收集 PID 运行轨迹数据。

### 3.2 Stage II: 行为克隆预训练

使用 `algorithms/residual_rl/pretrain_bc.py` 进行 BC 预训练，让策略网络初始输出接近零残差。

### 3.3 Stage III: Online 残差 RL 训练

使用 `algorithms/residual_rl/train_residual.py` 进行在线训练。

**关键修复（2026-04-13）**：`--mode adaptive` 现在正确接入 `AdaptiveResidualExtractor`，门控参数参与梯度更新：

```python
if args.mode == 'adaptive':
    policy_kwargs = dict(
        features_extractor_class=AdaptiveResidualExtractor,
        features_extractor_kwargs=dict(
            baseline_action_dim=action_dim,
            hidden_dim=64, feature_dim=64,
            init_beta=args.gate_init_beta,
        ),
        net_arch=dict(pi=[256, 256], vf=[256, 256]),
    )
```

---

## 四、评估系统

综合评估脚本 `algorithms/residual_rl/evaluate.py` 收集以下指标：

### 4.1 通用指标

| 指标 | 说明 |
|------|------|
| Return (mean ± std) | episode 累计回报 |
| Success Rate | 成功完成率 |
| Episode Length | 平均步数 |
| Termination Breakdown | 终止原因分布（success / collision / timeout / deviation 等） |

### 4.2 任务级 KPI

| 任务 | KPI |
|------|-----|
| PathFollowing | `cross_track_error` RMSE, `heading_error` RMSE, `progress_pct`, `reached_goal` |
| Hover | `position_error` RMSE, `max_stable_steps`, `stability_progress` |
| TrajectoryTracking | `position_error_norm` RMSE, `time_progress`, `trajectory_complete` |
| TerrainFollowing | `clearance_error` RMSE, `cross_track_error` RMSE, `progress_pct` |

### 4.3 残差分析指标

| 指标 | 说明 |
|------|------|
| Mean Residual Norm | 残差平均强度 |
| Residual Active Ratio | RL 实际介入的时间步占比 |
| Mean Gate Value (adaptive) | 门控均值（0=纯 PID，1=纯 RL） |

---

## 五、实验矩阵

### E1 核心对比（3 任务 × 3 方法 × 3 难度 × 3 seeds）

| 任务 | 方法 | 难度 | 训练步数 |
|------|------|------|---------|
| PathFollowing | PID / Pure PPO / Res-PPO (α=0.3) | calm / moderate / rough | PF: 500K |
| Hover | PID / Pure PPO / Res-PPO (α=0.3) | calm / moderate / rough | Hover: 1M |
| TrajectoryTracking | PD / Pure PPO / Res-PPO (α=0.3) | calm / moderate / rough | TT: 500K |

### E2 消融

scale={0.1, 0.2, 0.3, 0.5} 在 PathFollowing moderate 上。

### E3 Adaptive vs Additive

AR-PPO vs Res-PPO 在 PathFollowing calm/moderate 上。

### E4 TerrainFollowing

PID / Res-PPO 在 tf_calm / tf_moderate 上。

### 执行脚本

```bash
python algorithms/residual_rl/run_paper_experiments.py --all
python algorithms/residual_rl/evaluate.py --task path_following --config residual_rl/pf_calm
```

---

## 六、文件结构

```
gym_ocean/envs/wrappers/residual/
├── __init__.py                     # 公开接口
├── wrapper.py                      # ResidualRLWrapper + AdaptiveResidualRLWrapper
├── gating.py                       # GatingNetwork + AdaptiveResidualExtractor
└── baseline_adapters.py            # 6 个控制器适配器 + 工厂函数

algorithms/residual_rl/
├── train.py                        # 入口
├── train_residual.py               # 主训练脚本（支持 additive/adaptive）
├── evaluate.py                     # 综合评估系统
├── run_paper_experiments.py        # 论文实验编排
├── collect_pid_data.py             # Offline 数据收集
├── pretrain_bc.py                  # 行为克隆预训练
├── run_ablation.py                 # 消融实验
├── analyze_results.py              # 结果分析
├── analyze_gating.py               # 门控分析
├── visualize_results.py            # 可视化
├── render_comparison.py            # 渲染对比
├── validate_envs.py                # 环境验证
├── validate_adaptive.py            # Adaptive 验证
├── deploy_gpu.sh                   # GPU 部署
├── run_parallel_3gpu.sh            # 多 GPU 并行
├── output/                         # 训练产物
└── result/                         # 评估结果

gym_ocean/config/residual_rl/       # 环境配置预设
├── pf_calm.yaml / pf_moderate.yaml / pf_rough.yaml
├── hover_calm.yaml / hover_moderate.yaml / hover_strong.yaml
├── tt_calm.yaml / tt_moderate.yaml / tt_rough.yaml
├── tf_calm.yaml / tf_moderate.yaml
└── dock_calm.yaml / dock_moderate.yaml / dock_rough.yaml

tests/unit/envs/test_residual_rl.py  # 单元测试（28 项）
documents/residual_rl/               # 研究文档
```

---

## 七、参考文献

| # | 论文 | 发表 | 在本项目中的角色 |
|---|------|------|----------------|
| 1 | Johannink et al., *Residual RL for Robot Control* | ICRA 2019 | 核心方法论 |
| 2 | Silver et al., *Residual Policy Learning* | arXiv 2018 | 理论分析 |
| 3 | Han et al., *DR-MPC* | IEEE RA-L 2025 | Adaptive Blending 灵感来源 |
| 4 | Li et al., *Data-Informed Residual RL* | IEEE/ASME Trans. Mech. 2025 | 高维残差架构参考 |
| 5 | Ben Hazem et al., *Hybrid TD3+PID for 5-DOF Robotic Arm* | MDPI Automation 2025 | PID+RL 实验设计参考 |
| 6 | Nakamoto et al., *Cal-QL* | NeurIPS 2023 | Offline 预训练方案 |
