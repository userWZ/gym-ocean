---
title: AUV地形跟踪安全强化学习论文计划
version: 2.1.0
created: 2025-12-31
updated: 2026-01-19
author: Wang Zihao
status: draft
---

# AUV 地形跟踪安全强化学习论文计划

## 1. 研究定位

### 1.1 研究主题

**基于安全约束深度强化学习的自主水下航行器地形跟踪控制**

*Safety-Constrained Deep Reinforcement Learning for Terrain-Following Control of Autonomous Underwater Vehicles*

### 1.2 核心创新点

| 创新点 | 描述 | 技术深度 | 文献支撑 |
|--------|------|----------|----------|
| **安全约束建模** | 将地形跟踪建模为受约束MDP，显式建模最小离底高度约束 | ⭐⭐⭐⭐⭐ | Safe RL在AUV领域首次应用 |
| **约束感知课程学习 (CACRL)** | 双维度课程：地形难度 × 约束严格度同步递进 | ⭐⭐⭐⭐ | 创新的课程设计 |
| **地形感知动态约束** | 基于地形梯度和速度的自适应安全距离 | ⭐⭐⭐⭐ | 问题特定的约束设计 |
| **综合仿真验证** | Gym-Ocean平台 + GEBCO真实地形 | ⭐⭐⭐ | 可复现的实验 |

### 1.3 创新性论证

**为什么 Safe RL 是本质创新而非简单应用迁移？**

| 对比维度 | 普通DRL路径跟踪 | 本文Safe RL地形跟踪 |
|----------|----------------|---------------------|
| 问题本质 | 无约束优化 | 受约束优化 |
| 失败代价 | 偏离路径（可恢复） | 碰撞地形（不可逆） |
| 安全建模 | 奖励惩罚（软约束） | 显式约束（硬约束） |
| 算法选择 | PPO/SAC | Lagrangian PPO/CPO |
| 课程设计 | 单维度难度递增 | 双维度（难度+约束） |

### 1.3 目标期刊

| 期刊 | IF | 周期 | 推荐度 | 理由 |
|------|----|----- |--------|------|
| **Ocean Engineering** | ~5.0 | 3-6月 | ⭐⭐⭐⭐⭐ | 主题契合，接受仿真论文 |
| J. Mar. Sci. Eng. | ~2.9 | 2-3月 | ⭐⭐⭐⭐ | 开源期刊，周期快 |
| IEEE JOE | ~3.5 | 6-12月 | ⭐⭐⭐ | 需更多实验/理论贡献 |

### 1.4 目标期刊

| 期刊 | IF | 周期 | 推荐度 | 理由 |
|------|----|----- |--------|------|
| **Ocean Engineering** | ~5.0 | 3-6月 | ⭐⭐⭐⭐⭐ | 主题契合，接受仿真论文 |
| J. Mar. Sci. Eng. | ~2.9 | 2-3月 | ⭐⭐⭐⭐ | 开源期刊，周期快 |
| IEEE JOE | ~3.5 | 6-12月 | ⭐⭐⭐ | 需更多实验/理论贡献 |

### 1.5 Ocean Engineering 期刊要求

| 要素 | 要求 | 对策 |
|------|------|------|
| **方法论** | 需要与传统方法充分对比 | 实现 PID、LOS、MPC 基线 |
| **技术创新** | 有针对问题的特定设计 | Safe RL + 动态约束设计 |
| **实验量** | 充分的定量实验和统计分析 | 多场景、多指标、约束满足率分析 |
| **物理建模** | 重视真实物理模型 | 强调 6-DOF 动力学、NTNU 模型 |
| **应用价值** | 强调工程实用性 | 安全约束直接对应实际需求 |
| **参考文献** | 充分引用该期刊相关工作 | 引用 Ocean Eng. 已发表的 AUV 控制论文 |

---

## 2. 当前实验状态

### 2.1 已完成实验 ✅

| 实验 | 状态 | 可用于论文 |
|------|------|-----------|
| Stage 1 (平坦地形) 训练 | 收敛，奖励397.76 | ✅ 核心结果 |
| Stage 2 (斜坡地形) 训练 | 收敛，奖励573.14 | ✅ 核心结果 |
| Stage 3 (岩石地形) 训练 | 收敛，奖励552.41 | ✅ 核心结果 |
| 跨场景泛化测试 | 5×5矩阵完成 | ✅ 泛化分析 |
| Stage 4-5 问题诊断 | 已分析原因 | ✅ 讨论章节 |

### 2.2 需补充实验

| 实验 | 优先级 | 预计时间 | 说明 |
|------|--------|----------|------|
| **Safe RL 环境改造** | P0 必须 | 1-2天 | 添加约束成本信号 |
| **Lagrangian PPO 实现** | P0 必须 | 2-3天 | 核心算法 |
| **约束感知课程训练** | P0 必须 | 3-4天 | 双维度课程 |
| **Safe RL vs 普通RL 对比** | P0 必须 | 2-3天 | 核心实验 |
| **PID+LOS 基线对比** | P0 必须 | 2-3天 | 体现RL优势 |
| **约束满足率分析** | P0 必须 | 1-2天 | Safe RL核心指标 |
| **多种子统计** | P1 重要 | 2-3天 | 报告均值±标准差 |
| **SMC 滑模控制** | P1 重要 | 2-3天 | 增加基线对比 |
| **消融实验** | P1 重要 | 2-3天 | 约束设计消融 |
| **MPC 控制器** | P2 可选 | 3-4天 | 高级基线 |

### 2.3 关键文件位置

```
# 已训练模型
baselines/results/terrain_following/curriculum/
├── stage1_basic_ppo_*/
│   ├── best_model.zip      # ← Stage 1 最佳模型（迁移基础）
│   └── logs/evaluations.npz
├── stage2_slope_ppo_*/
├── stage3_rocky_ppo_*/
├── stage4_complex_ppo_*/    # 注意：已从 stage4_obstacles 重命名
└── stage5_full_ppo_*/

# 配置文件
gym_ocean/config/terrain_following/
├── defaults.yaml
└── curriculum/
    ├── stage1_basic.yaml
    ├── stage2_slope.yaml
    ├── stage3_rocky.yaml
    ├── stage4_complex.yaml      # 复杂地形（无独立障碍物）
    └── stage5_full.yaml         # 复杂地形 + 中等海流
```

---

## 3. 论文结构

### 3.1 完整大纲

```
Title: Safety-Constrained Deep Reinforcement Learning for 
       Terrain-Following Control of Autonomous Underwater Vehicles

Abstract (200词)
- 问题：AUV地形跟踪的安全挑战
- 方法：Safe RL + 约束感知课程学习
- 结果：约束满足率、性能对比
- 结论：首次将Safe RL应用于AUV地形跟踪

1. Introduction (1.5页)
   1.1 AUV地形跟踪的应用价值与安全挑战
   1.2 传统控制方法的局限性
   1.3 普通DRL的安全性问题
   1.4 Safe RL的潜力
   1.5 本文贡献（3点）

2. Related Work (1.5页)
   2.1 AUV地形跟踪控制
   2.2 传统控制方法（PID, MPC, LOS）
   2.3 DRL在AUV控制中的应用
   2.4 Safe Reinforcement Learning
   2.5 课程学习

3. Problem Formulation (1页)
   3.1 AUV动力学模型
   3.2 地形跟踪任务定义
   3.3 受约束马尔可夫决策过程 (CMDP) 建模

4. Methodology (2.5页)
   4.1 状态空间与动作空间设计
   4.2 奖励函数设计
   4.3 安全约束设计
       4.3.1 静态安全约束
       4.3.2 地形感知动态约束
       4.3.3 多级约束架构
   4.4 Lagrangian PPO 算法
   4.5 约束感知课程学习框架 (CACRL)
       4.5.1 地形难度课程
       4.5.2 约束严格度课程
       4.5.3 双维度课程设计

5. Experiments (3页)
   5.1 实验设置
       - Gym-Ocean仿真平台
       - GEBCO真实地形数据
   5.2 Safe RL vs 普通RL 对比
   5.3 Safe RL vs 传统方法对比
   5.4 约束满足率分析
   5.5 课程策略消融实验
   5.6 泛化性能测试

6. Discussion (0.5页)
   6.1 Safe RL的优势
   6.2 约束设计的影响
   6.3 局限性与未来工作

7. Conclusion (0.5页)

References (~35篇)
```

### 3.2 Introduction 核心论点

1. **背景重要性与安全挑战**
   - 海底勘探、管线巡检需求
   - 地形跟踪的核心挑战：**安全性**（不能碰撞地形）
   - 失败代价不对称：碰撞是不可逆的灾难性后果
   
2. **传统方法局限**
   - PID：参数整定困难，难以处理复杂地形
   - MPC：依赖精确模型，计算复杂
   - 共同问题：难以保证约束满足

3. **普通DRL的问题**
   - 奖励惩罚（软约束）不能保证安全
   - 训练过程中大量不安全探索
   - 学习效率低，收敛不稳定

4. **Safe RL的优势**
   - 显式建模安全约束
   - 训练过程中保持约束满足
   - 约束与目标解耦，更易调优

5. **本文贡献**（3点）
   - **贡献1**: 首次将受约束DRL (Constrained DRL) 应用于AUV地形跟踪，提出地形感知的动态安全约束机制
   - **贡献2**: 提出约束感知课程学习框架 (CACRL)，同时递进地形复杂度和约束严格度
   - **贡献3**: 在Gym-Ocean平台上进行全面验证，对比传统方法与普通RL

### 3.3 Methodology 核心内容

**状态空间 (约15维)**
```
s = [位置(3), 速度(3), 姿态(3), 
     航向误差(2), 地形净空误差(1), 
     地形梯度(1), 声纳观测(可选)]
```

**动作空间 (2-3维)**
```
a = [俯仰舵δs, 方向舵δr, (推力)]
```

**奖励函数** (只优化性能，不包含安全惩罚)
```
R = w_track × R_tracking 
  + w_smooth × R_smoothness
  + w_energy × R_energy
  + R_completion
```

**安全约束设计** (核心创新)
```python
# CMDP 形式化
max E[Σγ^t r_t]  
s.t. E[Σγ^t c_t] ≤ d  # 约束

# 约束成本函数
def compute_constraint_cost(clearance, terrain_gradient, velocity):
    # 1. 静态约束：最小离底高度
    static_violation = clearance < h_min
    
    # 2. 动态约束：地形感知安全距离
    dynamic_safe_distance = h_min * (1 + k_grad * terrain_gradient)
    velocity_margin = velocity * reaction_time
    dynamic_violation = clearance < dynamic_safe_distance + velocity_margin
    
    # 3. 多级约束
    cost = w_hard * static_violation + w_soft * dynamic_violation
    return cost
```

**约束感知课程学习 (CACRL)** (核心创新)
```
双维度课程设计：

维度1 - 地形难度递增:
  Stage 1: 平坦地形
  Stage 2: 斜坡地形
  Stage 3: 岩石地形
  Stage 4: 复杂地形（高密度岩石）
  Stage 5: 复杂地形 + 海流

维度2 - 约束严格度递增:
  Stage 1: 宽松约束 (h_min = 10m, cost_limit = 0.2)
  Stage 2: 中等约束 (h_min = 7m,  cost_limit = 0.1)
  Stage 3: 严格约束 (h_min = 5m,  cost_limit = 0.05)
  Stage 4: 较严约束 (h_min = 4m,  cost_limit = 0.02)
  Stage 5: 最严约束 (h_min = 3m,  cost_limit = 0.01)
```

**Lagrangian PPO 算法**
```python
# 目标函数
L(π, λ) = J(π) - λ * (C(π) - d)

# 交替优化
1. 固定 λ, 更新策略 π (PPO update)
2. 固定 π, 更新 λ:
   λ = max(0, λ + lr_λ * (C(π) - d))
```

### 3.4 预期图表清单

| 编号 | 类型 | 内容 | 数据来源 |
|------|------|------|----------|
| Fig.1 | 示意图 | 系统架构图（含Safe RL） | 设计 |
| Fig.2 | 流程图 | CACRL双维度课程示意图 | 设计 |
| Fig.3 | 曲线图 | Safe RL vs 普通RL 训练曲线 | **待补充** |
| Fig.4 | 曲线图 | 约束满足率随训练变化 | **待补充** |
| Fig.5 | 对比图 | Safe RL vs 传统方法性能对比 | **待补充** |
| Fig.6 | 热力图 | 泛化矩阵 | 已有数据 |
| Fig.7 | 3D图 | 轨迹可视化（标注安全边界） | **待补充** |
| Table.1 | 结果表 | Safe RL vs 普通RL 对比 | **待补充** |
| Table.2 | 对比表 | Safe RL vs 传统方法定量对比 | **待补充** |
| Table.3 | 消融表 | 约束设计消融实验 | **待补充** |
| Table.4 | 消融表 | 课程策略消融实验 | **待补充** |

---

## 4. 实验设计

### 4.1 实验分类与优先级

| 实验类型 | 优先级 | 目的 | 预计工作量 |
|----------|--------|------|------------|
| **主实验：方法对比** | P0 | 证明 RL 优势 | 3-5 天 |
| **扰动实验** | P0 | 验证鲁棒性 | 2-3 天 |
| **泛化实验** | P0 | 验证泛化能力 | 1-2 天 |
| **消融实验** | P1 | 验证设计选择 | 2-3 天 |
| **RL 算法对比** | P1 | 算法选择 | 2-3 天 |
| **学习效率分析** | P2 | 课程学习效果 | 1-2 天 |

### 4.2 实验 1：主实验 - 方法对比（P0）

#### 4.2.1 测试场景

```yaml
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
    
  - name: "Complex Terrain"
    config: terrain_following/curriculum/stage4_complex
    difficulty: Expert
    
  - name: "Full Challenge"
    config: terrain_following/curriculum/stage5_full
    difficulty: Master

evaluation:
  n_episodes: 20          # 每个场景运行次数
  n_seeds: 5              # 不同随机种子
  max_steps: 1000         # 每episode最大步数
```

#### 4.2.2 对比方法

| 方法 | 缩写 | 类型 | 优先级 |
|------|------|------|--------|
| PID + 离底高度控制 | PID-ALT | 经典控制 | P0 |
| LOS + PID | LOS-PID | 导引律 | P0 |
| 滑模控制 | SMC | 鲁棒控制 | P1 |
| 模型预测控制 | MPC | 最优控制 | P2 |
| PPO (Reward Shaping) | PPO-RS | 无约束RL | P0 |
| **Lagrangian PPO (ours)** | **LPPO** | **受约束RL** | **P0** |
| **LPPO + CACRL (ours)** | **LPPO-C** | **Safe RL + 课程** | **P0** |

#### 4.2.3 评估指标

**性能指标：**

| 指标 | 符号 | 单位 | 计算方式 |
|------|------|------|----------|
| 平均高度误差 | $\bar{e}_h$ | m | $\frac{1}{T}\sum_{t}|h_t - h_{ref}|$ |
| 高度误差标准差 | $\sigma_h$ | m | 高度误差的 std |
| 路径跟踪误差 | $e_{ct}$ | m | Cross-track error |
| 成功率 | $SR$ | % | 完成比例 |
| 平均完成时间 | $T_{avg}$ | s | 成功 episode 平均时间 |
| 能量消耗 | $E$ | - | $\sum_{t}\|u_t\|^2$ |

**安全指标（Safe RL 核心）：**

| 指标 | 符号 | 单位 | 计算方式 |
|------|------|------|----------|
| **约束满足率** | $CSR$ | % | 满足约束的时间步比例 |
| **碰撞率** | $CR$ | % | 碰撞episode比例 |
| **平均约束违反程度** | $\bar{v}$ | m | 违反时的平均超出量 |
| **最小离底高度** | $h_{min}$ | m | 整个episode最小clearance |
| **约束违反次数** | $N_v$ | - | 每episode约束违反次数 |

#### 4.2.4 结果表格模板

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

### 4.3 实验 2：扰动鲁棒性实验（P0）

```yaml
disturbances:
  # 海流扰动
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
    direction: random
    
  # 观测噪声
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
        
  # 模型不确定性（仅测试）
  model_uncertainty:
    mass_variation: [-10%, +10%, +20%]
    drag_variation: [-20%, +20%, +40%]
```

### 4.4 实验 3：泛化能力实验（P0）

```yaml
generalization_test:
  training_terrain: "Rocky Terrain (Stage 3)"
  
  test_terrains:
    - name: "GEBCO_Region_A"
      source: "GEBCO 真实数据"
      
    - name: "GEBCO_Region_B"  
      source: "GEBCO 真实数据"
      
    - name: "Procedural_Canyon"
      source: "程序生成"
      type: "峡谷地形"
      
    - name: "Procedural_Reef"
      source: "程序生成"
      type: "珊瑚礁地形"
```

### 4.5 实验 4：消融实验（P1）

#### 约束设计消融（核心）

```yaml
constraint_ablation:
  # 基准：完整约束设计
  full: 
    static_constraint: true
    dynamic_constraint: true
    multi_level: true
    
  ablations:
    - name: "Static Only"
      description: "只使用静态最小高度约束"
      static_constraint: true
      dynamic_constraint: false
      
    - name: "w/o Terrain Gradient"
      description: "动态约束不考虑地形梯度"
      terrain_gradient_aware: false
      
    - name: "w/o Velocity Margin"
      description: "动态约束不考虑速度裕度"
      velocity_margin: false
      
    - name: "Reward Shaping Only"
      description: "奖励惩罚而非显式约束（基线）"
      use_constraint: false
```

#### 课程策略消融

```yaml
curriculum_ablation:
  experiments:
    - name: "Direct Training"
      description: "直接在最难场景训练"
      stages: [stage4_only]
      constraint_curriculum: false
      
    - name: "Terrain Curriculum Only"
      description: "只递增地形难度，约束保持严格"
      stages: [S1, S2, S3, S4]
      constraint_curriculum: false
      
    - name: "Constraint Curriculum Only"
      description: "只递增约束严格度，地形保持简单"
      stages: [S1_only]
      constraint_curriculum: true
      
    - name: "CACRL (Full)"
      description: "双维度课程（地形+约束）"
      stages: [S1, S2, S3, S4]
      constraint_curriculum: true
```

#### 状态空间消融

```yaml
observation_ablation:
  full: [position, velocity, orientation, angular_rates, clearance, terrain_gradient, path_info]
  
  ablations:
    - name: "w/o terrain_gradient"
      removed: terrain_gradient
    - name: "w/o clearance"
      removed: clearance
    - name: "w/o velocity"
      removed: velocity
```

### 4.6 实验 5：Safe RL vs 普通 RL 对比（P0 核心）

```yaml
rl_comparison:
  # 普通RL（奖励惩罚）
  - name: PPO-RS
    type: Reward Shaping
    description: "使用奖励惩罚处理安全"
    reward:
      clearance_penalty: -10.0  # 违反安全距离时惩罚
      collision_penalty: -100.0
      
  # Safe RL（显式约束）
  - name: Lagrangian PPO
    type: Constrained RL
    description: "使用拉格朗日乘数法处理约束"
    constraint:
      cost_function: clearance_violation
      cost_limit: 0.05
      lagrangian_lr: 0.01
      
  - name: CPO
    type: Constrained RL  
    description: "Constrained Policy Optimization"
    constraint:
      cost_function: clearance_violation
      cost_limit: 0.05

key_comparison_metrics:
  - 训练过程中的约束满足率
  - 最终性能（跟踪误差）
  - 收敛速度
  - 训练稳定性
```

### 4.7 实验 6：CACRL 课程学习分析（P0）

```yaml
cacrl_analysis:
  # 双维度课程设计
  stages:
    - stage: 1
      terrain: "Flat"
      h_min: 10.0
      cost_limit: 0.2
      
    - stage: 2
      terrain: "Slope"
      h_min: 7.0
      cost_limit: 0.1
      
    - stage: 3
      terrain: "Rocky"
      h_min: 5.0
      cost_limit: 0.05
      
    - stage: 4
      terrain: "Complex"
      h_min: 4.0
      cost_limit: 0.02
      
    - stage: 5
      terrain: "Complex + Ocean"
      h_min: 3.0
      cost_limit: 0.01

  experiments:
    - name: "No Curriculum"
      description: "直接在 Stage 5 训练"
      
    - name: "Terrain Only"
      description: "只递增地形难度"
      
    - name: "Constraint Only"
      description: "只递增约束严格度"
      
    - name: "CACRL (Full)"
      description: "双维度课程（地形复杂度 + 约束严格度）"

  analysis_metrics:
    - 学习曲线
    - 样本效率
    - 最终性能
    - 约束满足率变化
```

---

## 5. 基线方法实现

### 5.1 LOS 导引 + PID（P0）

**文件位置**: `baselines/classical/terrain_following/los_pid.py`

```python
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
                 lookahead_distance: float = 15.0,
                 cross_track_gain: float = 0.1,
                 # PID gains...
                 ):
        self.delta = lookahead_distance
        self.k_ct = cross_track_gain
        
    def compute_los_heading(self, pos, path):
        """计算 LOS 期望航向"""
        # 找到最近路径点
        # 计算横向误差 cross_track_error
        # 计算 LOS 角度
        pass
        
    def compute_altitude_control(self, clearance, target_clearance):
        """计算高度保持的期望俯仰角"""
        pass
```

### 5.2 滑模控制 SMC（P1）

**文件位置**: `baselines/classical/terrain_following/smc.py`

```python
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
                 lambda_heading: float = 1.0,
                 lambda_altitude: float = 0.8,
                 eta_heading: float = 0.5,
                 eta_altitude: float = 0.3,
                 phi: float = 0.1,  # 边界层厚度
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

### 5.3 MPC 控制器（P2）

**文件位置**: `baselines/classical/terrain_following/mpc.py`

```python
class MPCController:
    """
    模型预测控制器（Model Predictive Control）
    
    参考文献：
    - Shen et al. (2017) "Trajectory tracking using Lyapunov-based MPC"
    - Yan et al. (2020) "MPC for trajectory tracking with external disturbances"
    """
    
    def __init__(self,
                 horizon: int = 20,
                 dt: float = 0.1,
                 Q: np.ndarray = None,  # 状态权重
                 R: np.ndarray = None,  # 控制权重
                 ):
        # 使用 scipy.optimize 或 cvxpy 求解
        pass
```

---

## 6. Safe RL 实现

### 6.1 环境改造

**文件位置**: `gym_ocean/envs/terrain_following_env.py`

```python
class SafeTerrainFollowingEnv(TerrainFollowingEnv):
    """
    支持Safe RL的地形跟踪环境
    
    核心修改：
    1. step() 返回约束成本 cost
    2. 支持动态约束阈值
    3. 记录约束违反统计
    """
    
    def __init__(self, 
                 config,
                 min_clearance: float = 5.0,       # 最小离底高度
                 terrain_gradient_gain: float = 0.5,  # 地形梯度增益
                 velocity_margin_time: float = 2.0,   # 速度裕度时间
                 ):
        super().__init__(config)
        self.h_min = min_clearance
        self.k_grad = terrain_gradient_gain
        self.t_margin = velocity_margin_time
        
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        
        # 计算约束成本
        info['cost'] = self._compute_constraint_cost()
        info['constraint_violation'] = info['cost'] > 0
        
        return obs, reward, terminated, truncated, info
    
    def _compute_constraint_cost(self) -> float:
        """
        计算约束成本
        
        Returns:
            cost: 0.0 表示满足约束, >0 表示违反
        """
        clearance = self._get_clearance()
        terrain_gradient = self._get_terrain_gradient()
        velocity = np.linalg.norm(self.vehicle.velocity[:3])
        
        # 静态约束：绝对最小高度
        static_violation = clearance < self.h_min
        
        # 动态约束：地形感知安全距离
        dynamic_safe_distance = self.h_min * (1 + self.k_grad * terrain_gradient)
        velocity_margin = velocity * self.t_margin
        dynamic_threshold = dynamic_safe_distance + velocity_margin
        dynamic_violation = clearance < dynamic_threshold
        
        # 多级约束：硬约束 + 软约束
        if static_violation:
            return 1.0  # 严重违反
        elif dynamic_violation:
            return 0.5 * (dynamic_threshold - clearance) / dynamic_threshold
        else:
            return 0.0
```

### 6.2 Lagrangian PPO 实现

**文件位置**: `baselines/algorithms/lagrangian_ppo.py`

```python
import torch
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback


class LagrangianPPO(PPO):
    """
    Lagrangian PPO for Constrained RL
    
    核心思想：
    使用拉格朗日乘数法将受约束优化转化为无约束优化
    
    max J(π) - λ * (C(π) - d)
    
    参考文献：
    - Tessler et al. (2019) "Reward Constrained Policy Optimization"
    - Ray et al. (2019) "Benchmarking Safe Exploration in Deep RL"
    """
    
    def __init__(self,
                 *args,
                 cost_limit: float = 0.05,
                 lagrangian_lr: float = 0.01,
                 lagrangian_init: float = 0.0,
                 **kwargs):
        super().__init__(*args, **kwargs)
        
        self.cost_limit = cost_limit
        self.lagrangian_lr = lagrangian_lr
        
        # 拉格朗日乘数 (非负)
        self.lagrangian_multiplier = lagrangian_init
        
        # 统计
        self.episode_costs = []
        self.avg_cost = 0.0
        
    def train(self) -> None:
        """重写训练方法，添加约束处理"""
        
        # 计算平均约束成本
        if len(self.episode_costs) > 0:
            self.avg_cost = np.mean(self.episode_costs)
            self.episode_costs = []
        
        # 更新拉格朗日乘数
        constraint_violation = self.avg_cost - self.cost_limit
        self.lagrangian_multiplier = max(0.0,
            self.lagrangian_multiplier + self.lagrangian_lr * constraint_violation
        )
        
        # 调整奖励：r_adjusted = r - λ * cost
        # 在 rollout buffer 中完成
        
        # 调用父类训练
        super().train()
        
    def collect_rollouts(self, *args, **kwargs):
        """重写 rollout 收集，记录约束成本"""
        result = super().collect_rollouts(*args, **kwargs)
        
        # 从 infos 中提取 cost 并调整 reward
        # ...
        
        return result


class LagrangianCallback(BaseCallback):
    """记录和调整拉格朗日乘数的回调"""
    
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_costs = []
        
    def _on_step(self) -> bool:
        # 从 info 中提取 cost
        for info in self.locals.get('infos', []):
            if 'cost' in info:
                self.episode_costs.append(info['cost'])
        return True
```

### 6.3 CACRL 课程管理器

**文件位置**: `baselines/curriculum/cacrl_manager.py`

```python
from dataclasses import dataclass
from typing import List, Dict


@dataclass
class CACRLStage:
    """双维度课程阶段"""
    stage_id: int
    terrain_config: str  # 地形配置
    min_clearance: float  # 最小离底高度约束
    cost_limit: float  # 约束限制
    target_success_rate: float = 0.9  # 进阶条件
    target_constraint_rate: float = 0.95  # 约束满足率要求


class CACRLManager:
    """
    约束感知课程学习管理器 (Constraint-Aware Curriculum RL)
    
    核心功能：
    1. 管理双维度课程阶段
    2. 评估进阶条件
    3. 自动调整约束参数
    """
    
    def __init__(self, stages: List[CACRLStage]):
        self.stages = stages
        self.current_stage = 0
        self.stage_history = []
        
    def get_current_config(self) -> Dict:
        """获取当前阶段配置"""
        stage = self.stages[self.current_stage]
        return {
            'terrain_config': stage.terrain_config,
            'min_clearance': stage.min_clearance,
            'cost_limit': stage.cost_limit,
        }
    
    def should_advance(self, 
                       success_rate: float, 
                       constraint_satisfaction_rate: float) -> bool:
        """
        判断是否应该进入下一阶段
        
        条件：
        1. 成功率 >= 目标
        2. 约束满足率 >= 目标
        """
        if self.current_stage >= len(self.stages) - 1:
            return False
            
        stage = self.stages[self.current_stage]
        return (success_rate >= stage.target_success_rate and 
                constraint_satisfaction_rate >= stage.target_constraint_rate)
    
    def advance(self):
        """进入下一阶段"""
        if self.current_stage < len(self.stages) - 1:
            self.stage_history.append(self.current_stage)
            self.current_stage += 1
            print(f"Advancing to Stage {self.current_stage + 1}: "
                  f"{self.stages[self.current_stage].terrain_config}")


# 预定义课程配置
DEFAULT_CACRL_STAGES = [
    CACRLStage(1, "terrain_following/curriculum/stage1_basic", 10.0, 0.2),
    CACRLStage(2, "terrain_following/curriculum/stage2_slope", 7.0, 0.1),
    CACRLStage(3, "terrain_following/curriculum/stage3_rocky", 5.0, 0.05),
    CACRLStage(4, "terrain_following/curriculum/stage4_complex", 4.0, 0.02),
    CACRLStage(5, "terrain_following/curriculum/stage5_full", 3.0, 0.01),
]
```

---

## 7. 时间规划

### 7.1 总体时间线（5周）

```
Week 1: Safe RL 实现与基线准备
├── Day 1-2: 环境改造（添加 cost 信号）
├── Day 3-4: Lagrangian PPO 实现与调试
├── Day 5-6: CACRL 课程管理器
└── Day 7: LOS-PID 基线实现

Week 2: 核心实验
├── Day 8-9: Safe RL 训练 (Stage 1-2)
├── Day 10-11: Safe RL 训练 (Stage 3-4)
├── Day 12-13: 普通RL (PPO-RS) 对比训练
└── Day 14: 基线方法评估

Week 3: 实验执行与分析
├── Day 15-16: Safe RL vs 普通RL 对比实验
├── Day 17-18: 消融实验（约束设计 + 课程策略）
├── Day 19: 泛化实验
└── Day 21: 结果分析与可视化

Week 4: 论文写作
├── Day 22-23: Introduction + Related Work
├── Day 24-25: Methodology (重点: Safe RL + CACRL)
└── Day 26-28: Experiments + Results

Week 5: 完善与投稿
├── Day 29-30: Discussion + Conclusion
├── Day 31-32: 图表完善 + 论文润色
└── Day 33-35: 投稿准备
```

### 7.2 Week 1 详细任务

| 日期 | 任务 | 产出 |
|------|------|------|
| Day 1 | 环境改造设计 | 设计文档 |
| Day 2 | 实现 SafeTerrainFollowingEnv | `safe_env.py` |
| Day 3 | Lagrangian PPO 框架 | `lagrangian_ppo.py` |
| Day 4 | Lagrangian PPO 调试 | 单元测试通过 |
| Day 5 | CACRL 课程管理器 | `cacrl_manager.py` |
| Day 6 | 集成测试 | 端到端测试通过 |
| Day 7 | LOS-PID 基线 | `los_pid.py` |

### 7.3 Week 2 详细任务

| 日期 | 任务 | 产出 |
|------|------|------|
| Day 8-9 | LPPO Stage 1-2 训练 | 模型 + 日志 |
| Day 10-11 | LPPO Stage 3-4 训练 | 模型 + 日志 |
| Day 12-13 | PPO-RS 对比训练 | 对比数据 |
| Day 14 | 基线方法评估 | 评估结果 |

---

## 8. 参考文献分类

### 8.1 Introduction 引用（约10篇）

| 编号 | 文献 | 用途 |
|------|------|------|
| [1] | Zhou et al., 2023 - AUV综述 | 背景 |
| [2] | Melo & Matos, 2017 - 地形导航综述 | 背景 |
| [3] | McPhail et al., 2010 - 低空地形跟踪 | 任务定义 |
| [4] | Shen et al., 2017 - MPC控制 | 传统方法局限 |
| [5] | Woo et al., 2019 - DRL路径跟踪 | DRL潜力 |
| [6] | Achiam et al., 2017 - CPO | Safe RL动机 |
| [7] | Garcia & Fernandez, 2015 - Safe RL综述 | Safe RL背景 |

### 8.2 Related Work 引用（约20篇）

**地形跟踪 (4篇)**
- Cai et al., 2019 - 预测式地形跟踪
- Kim et al., 2023 - 深度伪地形跟踪
- Melo & Matos, 2012 - 底部跟踪
- Yan et al., 2024 - 单波束地形跟踪

**传统控制 (5篇)**
- Breivik & Fossen, 2005 - LOS导引
- Lapierre & Jouvencel, 2008 - 鲁棒路径跟踪
- Li & Du, 2021 - AUV控制综述
- Shen et al., 2018 - MPC路径跟踪
- Hammad et al., 2017 - 自适应PID

**DRL方法 (5篇)**
- Woo et al., 2019 - DRL路径跟踪 (260引用)
- Hadi et al., 2022 - TD3自适应控制 (121引用)
- Yu et al., 2017 - DRL轨迹跟踪 (163引用)
- Carlucho et al., 2018 - 端到端DRL
- Hsu et al., 2019 - AUV RL综述

**Safe RL (5篇)** 🆕
- Achiam et al., 2017 - CPO (Constrained Policy Optimization)
- Tessler et al., 2019 - Reward Constrained Policy Optimization
- Ray et al., 2019 - Benchmarking Safe Exploration in DRL
- Yang et al., 2020 - PCPO (Projection-based CPO)
- Dalal et al., 2018 - Safe Exploration with Safety Layer

**课程学习 (2篇)**
- Bengio et al., 2009 - 课程学习原论文
- Narvekar et al., 2020 - 课程学习综述

### 8.3 完整文献列表

详见: `documents/changelog/2025-12-31_auv_terrain_following_literature_review.md`

---

## 9. 训练命令参考

### 9.1 Safe RL (Lagrangian PPO) 训练 🆕

```bash
# 双维度课程训练 (CACRL)
for stage in 1 2 3 4; do
    python baselines/train_safe.py \
        --algo lagrangian_ppo \
        --scenario terrain_following/curriculum/stage${stage}_* \
        --cost_limit $(echo "0.2 0.1 0.05 0.01" | cut -d' ' -f$stage) \
        --min_clearance $(echo "10 7 5 3" | cut -d' ' -f$stage) \
        --timesteps 2000000 \
        --seed 42 \
        --transfer_from results/stage$((stage-1))_best.zip  # 从Stage 2开始迁移
done
```

### 9.2 普通RL (PPO-RS) 对比训练

```bash
# 使用奖励惩罚的PPO
for stage in stage1_basic stage2_slope stage3_rocky stage4_complex stage5_full; do
    python baselines/train.py \
        --scenario terrain_following/curriculum/$stage \
        --algo ppo \
        --reward_config reward_shaping  # 含安全惩罚的奖励 \
        --timesteps 2000000 \
        --seed 42
done
```

### 9.3 评估命令

```bash
# Safe RL 评估（包含约束指标）
python baselines/evaluate_safe.py \
    --model-path baselines/results/safe_rl/best_model.zip \
    --scenario terrain_following/curriculum/stage3_rocky \
    --episodes 50 \
    --metrics performance,constraint,safety \
    --output results/safe_rl_eval.json

# 对比评估
python baselines/compare_methods.py \
    --methods lppo,ppo_rs,pid,los_pid \
    --scenarios stage1,stage2,stage3,stage4 \
    --episodes 20 \
    --seeds 42,123,456 \
    --output results/comparison.csv
```

---

## 10. 检查清单

### 10.1 Safe RL 实现检查 🆕

- [ ] SafeTerrainFollowingEnv 实现并测试
- [ ] Lagrangian PPO 实现并测试
- [ ] CACRL 课程管理器实现
- [ ] 约束成本信号正确返回
- [ ] 拉格朗日乘数正确更新

### 10.2 核心实验检查

- [ ] Safe RL vs 普通RL 对比完成
- [ ] 约束满足率数据收集
- [ ] 课程策略消融实验完成
- [ ] 约束设计消融实验完成
- [ ] PID+LOS 基线对比完成
- [ ] 至少 3 个种子的统计结果

### 10.3 提交前必须完成

- [ ] 所有图表高清版本 (300dpi+)
- [ ] 约束满足率曲线图
- [ ] Safe RL vs PPO-RS 对比表
- [ ] 参考文献格式检查（Safe RL文献）

### 10.4 期刊投稿要求

- [ ] 符合 Ocean Engineering 格式
- [ ] 字数控制（8000-10000词）
- [ ] 图表清晰度（300dpi+）
- [ ] Cover Letter 准备（强调Safe RL创新）
- [ ] Highlights（3-5条，包含Safe RL）

**Highlights 草稿**:
1. First application of constrained deep RL to AUV terrain following
2. Terrain-aware dynamic safety constraint mechanism
3. Constraint-aware curriculum learning (CACRL) framework
4. Comprehensive comparison with traditional and unconstrained RL methods
5. Validated on realistic GEBCO terrain data

---

## 11. 统计显著性要求

```python
# 所有实验结果需要：
# 1. 多次重复（n_seeds >= 3，推荐 5）
# 2. 报告 mean ± std
# 3. 进行统计检验（如有必要）

from scipy import stats

def statistical_test(method1_results, method2_results):
    """Welch's t-test for unequal variances"""
    t_stat, p_value = stats.ttest_ind(
        method1_results, method2_results, equal_var=False
    )
    return p_value < 0.05  # 显著性水平 0.05
```

### 公平对比原则

| 要素 | 要求 |
|------|------|
| **相同环境** | 所有方法使用相同的环境配置 |
| **相同评估** | 相同的 episode 数和种子 |
| **充分调优** | 经典方法也需要参数调优 |
| **计算资源** | 报告训练/推理时间 |

---

*文档创建: 2025-12-31*
*更新日期: 2025-12-31 (添加 Safe RL 方向)*
*预计完成论文初稿: 2025-02-04*
