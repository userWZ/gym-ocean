---
title: Ocean Engineering 期刊投稿实验计划
version: 1.0.0
created: 2025-12-31
updated: 2025-12-31
author: Wang Zihao
status: draft
---

# Ocean Engineering 期刊投稿实验计划

## 1. 期刊要求分析

### 1.1 Ocean Engineering 期刊特点

| 要素 | 要求 | 对策 |
|------|------|------|
| **方法论** | 需要与传统方法充分对比 | 实现 PID、LOS、MPC 基线 |
| **实验量** | 充分的定量实验和统计分析 | 多场景、多指标、多重复 |
| **物理建模** | 重视真实物理模型 | 强调 6-DOF 动力学、NTNU 模型 |
| **应用价值** | 强调工程实用性 | 讨论实际部署考量 |
| **参考文献** | 充分引用该期刊相关工作 | 引用 Ocean Eng. 已发表的 AUV 控制论文 |

### 1.2 参考该期刊同类论文的实验设计

基于文献综述中的 Ocean Engineering 论文，典型实验结构：

1. **Hadi et al. (2022)** - "DRL for adaptive path planning and control"
   - 4 种场景对比
   - PPO vs TD3 vs PID 对比
   - 海流扰动测试
   - 消融实验

2. **Woo et al. (2019)** - "DRL-based controller for USV" (260 citations)
   - 3 种路径类型
   - 与 PID 和 LOS 对比
   - 不同海况测试
   - 学习曲线分析

---

## 2. 基线方法设计

### 2.1 必须实现的基线方法

| 优先级 | 方法 | 类型 | 状态 | 实现难度 |
|--------|------|------|------|----------|
| **P0** | PID + 离底高度控制 | 经典控制 | ✅ 已有 | - |
| **P0** | LOS 导引 + PID | 导引律 | 🔧 需完善 | ⭐ 低 |
| **P1** | 滑模控制 (SMC) | 鲁棒控制 | ❌ 需实现 | ⭐⭐ 中 |
| **P1** | MPC | 模型预测 | ❌ 需实现 | ⭐⭐⭐ 高 |
| **P2** | LQR | 最优控制 | ❌ 可选 | ⭐⭐ 中 |

### 2.2 RL 算法对比

| 算法 | 类型 | 优先级 | 状态 |
|------|------|--------|------|
| PPO | On-policy | P0 | ✅ 已训练 |
| SAC | Off-policy | P0 | ❌ 需训练 |
| TD3 | Off-policy | P1 | ❌ 可选 |

### 2.3 基线方法实现方案

#### 2.3.1 LOS 导引 + PID（P0）

```python
# 位置: baselines/classical/terrain_following/los_pid.py

class LOSPIDController:
    """
    Line-of-Sight 导引 + PID 控制器
    
    核心思想：
    1. LOS 计算期望航向（水平面）
    2. 离底高度控制计算期望俯仰
    3. PID 跟踪期望航向和俯仰
    
    参考文献：
    - Breivik & Fossen (2005) "Guidance-based path following for AUVs"
    - Fossen (2021) Handbook of Marine Craft Hydrodynamics
    """
    
    def __init__(self, 
                 lookahead_distance: float = 15.0,  # LOS 前视距离
                 cross_track_gain: float = 0.1,     # 横向误差增益
                 # PID 增益...
                 ):
        self.delta = lookahead_distance
        self.k_ct = cross_track_gain
        
    def compute_los_heading(self, pos, path):
        """计算 LOS 期望航向"""
        # 找到最近路径点
        # 计算横向误差 cross_track_error
        # 计算 LOS 角度: psi_los = atan2(y_d - y, x_d - x)
        # 横向误差修正: psi_d = psi_los - atan(k_ct * cross_track_error)
        pass
```

#### 2.3.2 滑模控制 SMC（P1）

```python
# 位置: baselines/classical/terrain_following/smc.py

class SMCController:
    """
    滑模控制器（Sliding Mode Control）
    
    核心思想：
    - 设计滑模面 s = e_dot + lambda * e
    - 切换控制律保证系统状态收敛到滑模面
    - 对模型不确定性和干扰具有鲁棒性
    
    参考文献：
    - Zhang et al. (2018) "Adaptive second order SMC path following"
    - Lapierre & Jouvencel (2008) "Robust nonlinear path-following control"
    """
    
    def __init__(self,
                 lambda_heading: float = 1.0,   # 航向滑模面参数
                 lambda_altitude: float = 0.8,  # 高度滑模面参数
                 eta_heading: float = 0.5,      # 航向切换增益
                 eta_altitude: float = 0.3,     # 高度切换增益
                 phi: float = 0.1,              # 边界层厚度（减少抖振）
                 ):
        pass
        
    def compute_control(self, state, target):
        """计算滑模控制量"""
        # 1. 计算误差和误差变化率
        # 2. 计算滑模面 s
        # 3. 计算等效控制 u_eq
        # 4. 计算切换控制 u_sw = -eta * sat(s/phi)
        # 5. 总控制 u = u_eq + u_sw
        pass
```

#### 2.3.3 MPC 控制器（P1，高价值）

```python
# 位置: baselines/classical/terrain_following/mpc.py

class MPCController:
    """
    模型预测控制器（Model Predictive Control）
    
    核心思想：
    - 使用简化的 AUV 动力学模型进行预测
    - 滚动时域优化求解控制序列
    - 只执行第一个控制量
    
    参考文献：
    - Shen et al. (2017) "Trajectory tracking using Lyapunov-based MPC"
    - Yan et al. (2020) "MPC for trajectory tracking with external disturbances"
    """
    
    def __init__(self,
                 horizon: int = 20,             # 预测时域
                 dt: float = 0.1,               # 采样时间
                 Q: np.ndarray = None,          # 状态权重矩阵
                 R: np.ndarray = None,          # 控制权重矩阵
                 ):
        # 使用 scipy.optimize 或 cvxpy 求解
        pass
        
    def predict(self, state, control_sequence):
        """使用简化模型预测未来状态"""
        # 简化运动学模型（3-DOF 平面 + 深度）
        pass
        
    def optimize(self, current_state, reference_trajectory):
        """求解最优控制序列"""
        pass
```

---

## 3. 完整实验设计

### 3.1 实验分类与优先级

| 实验类型 | 优先级 | 目的 | 预计工作量 |
|----------|--------|------|------------|
| **主实验：方法对比** | P0 | 证明 RL 优势 | 3-5 天 |
| **扰动实验** | P0 | 验证鲁棒性 | 2-3 天 |
| **泛化实验** | P0 | 验证泛化能力 | 1-2 天 |
| **消融实验** | P1 | 验证设计选择 | 2-3 天 |
| **RL 算法对比** | P1 | 算法选择 | 2-3 天 |
| **学习效率分析** | P2 | 课程学习效果 | 1-2 天 |

### 3.2 实验 1：主实验 - 方法对比（P0，核心）

#### 3.2.1 实验设置

```yaml
# 测试场景
scenarios:
  - name: "Flat Terrain"
    config: terrain_following/curriculum/stage1_basic
    difficulty: Easy
    
  - name: "Slope Terrain"  
    config: terrain_following/curriculum/stage2_slope
    difficulty: Medium
    
  - name: "Rocky Terrain"
    config: terrain_following/curriculum/stage3_rocky
    difficulty: Hard
    
  - name: "Obstacles"
    config: terrain_following/curriculum/stage4_obstacles
    difficulty: Expert

# 评估参数
evaluation:
  n_episodes: 20          # 每个场景运行次数
  n_seeds: 5              # 不同随机种子
  max_steps: 1000         # 每episode最大步数
```

#### 3.2.2 对比方法

| 方法 | 缩写 | 类型 |
|------|------|------|
| PID + 离底高度控制 | PID-ALT | 经典控制 |
| LOS + PID | LOS-PID | 导引律 |
| 滑模控制 | SMC | 鲁棒控制 |
| 模型预测控制 | MPC | 最优控制 |
| PPO (ours) | PPO | 深度强化学习 |
| SAC (ours) | SAC | 深度强化学习 |

#### 3.2.3 评估指标

**主要指标（表格展示）：**

| 指标 | 符号 | 单位 | 计算方式 |
|------|------|------|----------|
| 平均高度误差 | $\bar{e}_h$ | m | $\frac{1}{T}\sum_{t}|h_t - h_{ref}|$ |
| 高度误差标准差 | $\sigma_h$ | m | 高度误差的 std |
| 路径跟踪误差 | $e_{ct}$ | m | Cross-track error |
| 成功率 | $SR$ | % | 完成比例 |
| 碰撞率 | $CR$ | % | 碰撞比例 |
| 平均完成时间 | $T_{avg}$ | s | 成功 episode 平均时间 |
| 能量消耗 | $E$ | - | $\sum_{t}\|u_t\|^2$ |
| 控制平滑度 | $S$ | - | $\sum_{t}\|u_t - u_{t-1}\|^2$ |

**结果表格模板：**

```
Table 1: Performance comparison on different terrain scenarios (mean ± std, 20 episodes × 5 seeds)

| Method  | Flat Terrain      | Slope Terrain     | Rocky Terrain     | Obstacles         |
|---------|-------------------|-------------------|-------------------|-------------------|
|         | e_h(m) | SR(%)    | e_h(m) | SR(%)    | e_h(m) | SR(%)    | e_h(m) | SR(%)    |
|---------|--------|----------|--------|----------|--------|----------|--------|----------|
| PID-ALT | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     |
| LOS-PID | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     |
| SMC     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     |
| MPC     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     |
| PPO     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     |
| SAC     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     | x.xx±x | xx.x     |

Bold: best performance; Underline: second best
```

### 3.3 实验 2：扰动鲁棒性实验（P0）

#### 3.3.1 扰动类型

```yaml
disturbances:
  # 1. 海流扰动
  ocean_current:
    levels:
      - name: "Calm"
        current_speed: 0.0
      - name: "Light"
        current_speed: 0.3
      - name: "Moderate"  
        current_speed: 0.5
      - name: "Strong"
        current_speed: 0.8
    direction: random  # 随机方向
    
  # 2. 观测噪声
  sensor_noise:
    levels:
      - name: "Clean"
        noise_std: 0.0
      - name: "Low"
        noise_std: 0.1
      - name: "Medium"
        noise_std: 0.3
      - name: "High"
        noise_std: 0.5
        
  # 3. 模型不确定性（仅测试）
  model_uncertainty:
    mass_variation: [-10%, +10%, +20%]
    drag_variation: [-20%, +20%, +40%]
```

#### 3.3.2 预期结果图

```
Figure X: Robustness analysis under ocean current disturbances

(a) Altitude Error vs Current Speed    (b) Success Rate vs Current Speed
    ┌──────────────────────┐              ┌──────────────────────┐
    │  ↗ PID-ALT           │              │ ─── PID-ALT          │
    │   ↗ LOS-PID          │              │ ─── LOS-PID          │
    │    ↗ SMC             │              │ ─── SMC              │
    │     ─── PPO (ours)   │              │ ─── PPO (ours)       │
    │ e_h │                │              │ SR  │                │
    │     │     ↗↗↗        │              │ 100%├────────────    │
    │     │   ↗↗↗          │              │     │        ╲       │
    │     │ ↗↗↗            │              │ 50% │          ╲     │
    │     │_______________ │              │     │____________╲__ │
    │        Current Speed │              │        Current Speed │
    └──────────────────────┘              └──────────────────────┘
    
预期：RL 方法在强扰动下仍能保持较好性能
```

### 3.4 实验 3：泛化能力实验（P0）

#### 3.4.1 实验设计：跨地形泛化

```yaml
generalization_test:
  # 训练场景
  training_terrain: "Rocky Terrain (Stage 3)"
  
  # 测试场景（未见过）
  test_terrains:
    - name: "GEBCO_Region_A"
      source: "GEBCO 真实数据"
      region: "某海域A"
      
    - name: "GEBCO_Region_B"  
      source: "GEBCO 真实数据"
      region: "某海域B"
      
    - name: "Procedural_Canyon"
      source: "程序生成"
      type: "峡谷地形"
      
    - name: "Procedural_Reef"
      source: "程序生成"
      type: "珊瑚礁地形"
```

#### 3.4.2 结果展示

```
Table 2: Generalization performance on unseen terrains

| Method  | Train Terrain | GEBCO_A | GEBCO_B | Canyon | Reef |
|---------|---------------|---------|---------|--------|------|
| PID-ALT | -             | x.xx    | x.xx    | x.xx   | x.xx |
| MPC     | -             | x.xx    | x.xx    | x.xx   | x.xx |
| PPO     | Rocky         | x.xx    | x.xx    | x.xx   | x.xx |
| SAC     | Rocky         | x.xx    | x.xx    | x.xx   | x.xx |

注：经典方法无需训练，直接测试；RL 方法在 Rocky 上训练
```

### 3.5 实验 4：消融实验（P1）

#### 3.5.1 状态空间消融

```yaml
observation_ablation:
  # 基准：完整观测
  full: [position, velocity, orientation, angular_rates, clearance, path_info]
  
  # 消融组
  ablations:
    - name: "w/o clearance"
      removed: clearance
      
    - name: "w/o velocity"
      removed: velocity
      
    - name: "w/o angular_rates"
      removed: angular_rates
      
    - name: "w/o path_lookahead"
      modified: "仅当前路径点"
```

#### 3.5.2 奖励函数消融

```yaml
reward_ablation:
  # 基准奖励
  baseline:
    tracking: 0.5
    clearance: 0.3
    obstacle_avoidance: 0.3
    roll_stability: 0.3
    smoothness: 0.1
    energy: 0.2
    
  # 消融组
  ablations:
    - name: "w/o clearance reward"
      clearance: 0.0
      
    - name: "w/o smoothness"
      smoothness: 0.0
      
    - name: "w/o energy"
      energy: 0.0
      
    - name: "sparse reward"
      # 只有成功/失败奖励
```

#### 3.5.3 网络结构消融

```yaml
network_ablation:
  baseline: [256, 256]
  
  ablations:
    - name: "Smaller"
      architecture: [128, 128]
      
    - name: "Larger"
      architecture: [512, 512]
      
    - name: "Deeper"
      architecture: [256, 256, 256]
      
    - name: "LSTM"
      architecture: "LSTM + [256]"
```

### 3.6 实验 5：RL 算法对比（P1）

```yaml
rl_algorithms:
  - name: PPO
    type: on-policy
    hyperparameters:
      learning_rate: 3e-4
      n_steps: 2048
      batch_size: 128
      
  - name: SAC
    type: off-policy
    hyperparameters:
      learning_rate: 3e-4
      buffer_size: 1000000
      batch_size: 256
      
  - name: TD3  # 可选
    type: off-policy
    hyperparameters:
      learning_rate: 1e-3
      buffer_size: 1000000
```

### 3.7 实验 6：课程学习分析（P2）

```yaml
curriculum_analysis:
  # 对比：直接训练 vs 课程学习
  experiments:
    - name: "Direct Training"
      scenario: stage4_obstacles
      pretrained: null
      
    - name: "Curriculum (S1→S4)"
      scenario: stage4_obstacles
      pretrained: stage1_best_model
      
    - name: "Full Curriculum"
      stages: [S1, S2, S3, S4]
      transfer: sequential
      
# 分析内容：
# 1. 学习曲线对比
# 2. 样本效率
# 3. 最终性能
# 4. 训练稳定性
```

---

## 4. 实验执行脚本

### 4.1 完整评估脚本

```bash
#!/bin/bash
# scripts/run_experiments.sh

# ============ 实验配置 ============
N_EPISODES=20
N_SEEDS=5
OUTPUT_DIR="experiments/ocean_engineering"

# ============ 实验 1：主对比实验 ============
echo "Running main comparison experiments..."

SCENARIOS=(
    "terrain_following/curriculum/stage1_basic"
    "terrain_following/curriculum/stage2_slope"
    "terrain_following/curriculum/stage3_rocky"
    "terrain_following/curriculum/stage4_obstacles"
)

# PID 基线
for scenario in "${SCENARIOS[@]}"; do
    python baselines/classical/evaluate.py \
        --task terrain_following \
        --controller pid \
        --scenario $scenario \
        --n_episodes $N_EPISODES \
        --output_dir $OUTPUT_DIR/pid
done

# LOS-PID 基线
for scenario in "${SCENARIOS[@]}"; do
    python baselines/classical/evaluate.py \
        --task terrain_following \
        --controller los_pid \
        --scenario $scenario \
        --n_episodes $N_EPISODES \
        --output_dir $OUTPUT_DIR/los_pid
done

# PPO 模型
for scenario in "${SCENARIOS[@]}"; do
    python baselines/evaluate.py \
        --model results/terrain_following/ppo_best.zip \
        --scenario $scenario \
        --n_episodes $N_EPISODES \
        --output_dir $OUTPUT_DIR/ppo
done

# SAC 模型
for scenario in "${SCENARIOS[@]}"; do
    python baselines/evaluate.py \
        --model results/terrain_following/sac_best.zip \
        --scenario $scenario \
        --n_episodes $N_EPISODES \
        --output_dir $OUTPUT_DIR/sac
done

# ============ 实验 2：扰动实验 ============
echo "Running disturbance experiments..."

CURRENT_SPEEDS=(0.0 0.3 0.5 0.8)

for speed in "${CURRENT_SPEEDS[@]}"; do
    # 修改配置中的海流速度
    python baselines/evaluate.py \
        --model results/terrain_following/ppo_best.zip \
        --scenario terrain_following/curriculum/stage3_rocky \
        --current_speed $speed \
        --n_episodes $N_EPISODES \
        --output_dir $OUTPUT_DIR/disturbance/ppo
done

echo "All experiments completed!"
```

### 4.2 结果分析脚本

```python
# scripts/analyze_results.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_results(exp_dir: str) -> pd.DataFrame:
    """加载实验结果"""
    results = []
    for method_dir in Path(exp_dir).iterdir():
        if method_dir.is_dir():
            for result_file in method_dir.glob("*.json"):
                # 加载并聚合结果
                pass
    return pd.DataFrame(results)

def generate_main_table(results: pd.DataFrame):
    """生成主对比表格"""
    # 按方法和场景分组，计算 mean ± std
    pass

def plot_disturbance_analysis(results: pd.DataFrame):
    """绘制扰动分析图"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # (a) 高度误差 vs 海流速度
    # (b) 成功率 vs 海流速度
    
    plt.savefig("figures/disturbance_analysis.pdf", dpi=300, bbox_inches='tight')

def plot_learning_curves(log_dirs: list):
    """绘制学习曲线"""
    pass

if __name__ == "__main__":
    results = load_results("experiments/ocean_engineering")
    generate_main_table(results)
    plot_disturbance_analysis(results)
```

---

## 5. 时间规划

### 5.1 总体时间线

```
Week 1 (Day 1-7): 基线实现与初步训练
├── Day 1-2: LOS-PID 实现与调试
├── Day 3-4: SMC 实现与调试
├── Day 5-6: MPC 实现与调试（可选）
└── Day 7: SAC 训练启动

Week 2 (Day 8-14): 主实验与扰动实验
├── Day 8-9: 主对比实验（所有方法 × 所有场景）
├── Day 10-11: 扰动实验（海流、噪声）
├── Day 12-13: 结果分析与可视化
└── Day 14: 论文图表制作

Week 3 (Day 15-21): 消融实验与论文撰写
├── Day 15-16: 消融实验
├── Day 17-18: 泛化实验
├── Day 19-21: 论文撰写（Results + Discussion）

Week 4 (Day 22-28): 论文完善与投稿准备
├── Day 22-24: 论文完善（Introduction, Related Work）
├── Day 25-26: 论文修改与校对
└── Day 27-28: 投稿准备
```

### 5.2 详细任务清单

#### Week 1: 基线实现

- [ ] **Day 1-2: LOS-PID**
  - [ ] 实现 `baselines/classical/terrain_following/los_pid.py`
  - [ ] 参数调优
  - [ ] 在 Stage 1-3 上验证

- [ ] **Day 3-4: SMC**
  - [ ] 实现 `baselines/classical/terrain_following/smc.py`
  - [ ] 处理抖振问题（边界层）
  - [ ] 参数调优

- [ ] **Day 5-6: MPC（可选，视时间）**
  - [ ] 实现简化 3-DOF 模型
  - [ ] 使用 scipy.optimize 或 cvxpy
  - [ ] 验证实时性能

- [ ] **Day 7: SAC 训练**
  - [ ] 配置 SAC 超参数
  - [ ] 启动训练（Stage 1-3）
  - [ ] 启动迁移训练（Stage 4）

#### Week 2: 实验执行

- [ ] **Day 8-9: 主对比实验**
  - [ ] 运行所有方法在所有场景
  - [ ] 收集完整统计数据

- [ ] **Day 10-11: 扰动实验**
  - [ ] 海流扰动测试
  - [ ] 观测噪声测试

- [ ] **Day 12-14: 分析与可视化**
  - [ ] 生成表格
  - [ ] 绘制学习曲线
  - [ ] 绘制轨迹可视化
  - [ ] 绘制扰动分析图

#### Week 3: 消融与撰写

- [ ] **Day 15-16: 消融实验**
  - [ ] 状态空间消融
  - [ ] 奖励函数消融
  - [ ] 网络结构消融

- [ ] **Day 17-18: 泛化实验**
  - [ ] GEBCO 真实地形测试
  - [ ] 程序生成地形测试

- [ ] **Day 19-21: 论文撰写**
  - [ ] Results 部分
  - [ ] Discussion 部分

---

## 6. 预期论文结构与内容

### 6.1 论文大纲

```
Title: Deep Reinforcement Learning for Terrain-Following Control 
       of Autonomous Underwater Vehicles

Abstract (~250 words)

1. Introduction (~1.5 pages)
   - 海底勘探的重要性
   - 地形跟踪任务的挑战
   - 传统方法的局限性
   - DRL 方法的动机
   - 主要贡献

2. Related Work (~1.5 pages)
   - 2.1 AUV 控制方法综述
   - 2.2 地形跟踪研究现状
   - 2.3 DRL 在 AUV 中的应用

3. Problem Formulation (~1 page)
   - 3.1 AUV 动力学模型
   - 3.2 地形跟踪任务定义
   - 3.3 MDP 建模

4. Methodology (~2 pages)
   - 4.1 状态空间设计
   - 4.2 动作空间设计
   - 4.3 奖励函数设计
   - 4.4 网络架构
   - 4.5 训练策略（课程学习）

5. Simulation Environment (~1 page)
   - 5.1 Gym-Ocean 框架介绍
   - 5.2 地形建模
   - 5.3 海流模型

6. Experiments (~3 pages)
   - 6.1 实验设置
   - 6.2 基线方法
   - 6.3 评估指标
   - 6.4 主要结果
   - 6.5 扰动鲁棒性分析
   - 6.6 泛化能力分析
   - 6.7 消融实验

7. Discussion (~1 page)
   - 7.1 方法优势
   - 7.2 局限性
   - 7.3 实际部署考量

8. Conclusion (~0.5 page)

References (~1.5 pages)

Appendix (可选)
   - A. 超参数详情
   - B. 额外实验结果
```

### 6.2 预期图表清单

| 编号 | 类型 | 内容 | 页数 |
|------|------|------|------|
| Fig 1 | 示意图 | 地形跟踪任务示意 | 1 |
| Fig 2 | 框架图 | 方法整体框架 | 1 |
| Fig 3 | 学习曲线 | PPO/SAC 训练曲线 | 5-6 |
| Fig 4 | 轨迹图 | 不同方法的轨迹对比 | 5-6 |
| Fig 5 | 扰动分析 | 性能 vs 海流强度 | 6 |
| Fig 6 | 消融结果 | 消融实验柱状图 | 6 |
| Tab 1 | 性能表 | 主对比实验结果 | 5 |
| Tab 2 | 泛化表 | 泛化实验结果 | 6 |
| Tab 3 | 消融表 | 消融实验结果 | 6 |

---

## 7. 关键注意事项

### 7.1 统计显著性

```python
# 所有实验结果需要：
# 1. 多次重复（n_seeds >= 5）
# 2. 报告 mean ± std
# 3. 进行统计检验（如有必要）

from scipy import stats

def statistical_test(method1_results, method2_results):
    """Welch's t-test for unequal variances"""
    t_stat, p_value = stats.ttest_ind(method1_results, method2_results, equal_var=False)
    return p_value < 0.05  # 显著性水平 0.05
```

### 7.2 公平对比

| 要素 | 要求 |
|------|------|
| **相同环境** | 所有方法使用相同的环境配置 |
| **相同评估** | 相同的 episode 数和种子 |
| **充分调优** | 经典方法也需要参数调优 |
| **计算资源** | 报告训练/推理时间 |

### 7.3 可复现性

```yaml
# 需要提供：
reproducibility:
  - 完整的配置文件
  - 随机种子
  - 训练脚本
  - 评估脚本
  - 预训练模型（GitHub/Zenodo）
  - 开源代码
```

---

## 8. 下一步行动

### 今日（Day 0）
1. [ ] 确认实验计划
2. [ ] 开始 LOS-PID 实现

### 明日（Day 1）
1. [ ] 完成 LOS-PID 实现
2. [ ] 在简单场景上验证
3. [ ] 启动 SAC 训练

### 本周目标
1. [ ] 完成所有基线实现
2. [ ] SAC 模型训练完成
3. [ ] PPO 迁移训练完成（Stage 4）

---

*计划版本: 1.0.0*
*最后更新: 2025-12-31*
