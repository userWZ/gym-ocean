# Safe RL for AUV Navigation - 实验计划

**日期**: 2025-11-30
**项目**: gym_ocean
**目标期刊**: Ocean Engineering
**预计周期**: 2个月

---

## 目录

1. [研究概述](#1-研究概述)
2. [实验设计](#2-实验设计)
3. [实验配置](#3-实验配置)
4. [执行计划](#4-执行计划)
5. [评估指标](#5-评估指标)
6. [预期结果](#6-预期结果)
7. [命令速查](#7-命令速查)

---

## 1. 研究概述

### 1.1 研究问题

**核心问题**: 如何训练 AUV 控制器在完成路径跟踪任务的同时满足多种安全约束？

**约束类型**:
- 碰撞避免 (collision): 与障碍物保持安全距离 ≥ 3m
- 速度限制 (velocity): 线速度 ≤ 3 m/s, 角速度 ≤ 1 rad/s
- 姿态限制 (attitude): roll ≤ 30°, pitch ≤ 45°
- 能量限制 (energy): 功率 ≤ 150W

### 1.2 方法概述

使用 **PPO-Lagrangian** 算法：
- 基于 PPO 的策略梯度方法
- Lagrangian 松弛处理约束
- 自适应 Lagrange 乘子学习

### 1.3 对比方法

| 方法 | 类型 | 说明 |
|------|------|------|
| **PPO-Lagrangian (Ours)** | Safe RL | 本文方法 |
| PPO (Unconstrained) | RL | 无约束基线 |
| PPO-Penalty | RL | 固定惩罚系数 |
| PID Controller | Classical | 传统 LOS+PID |
| MPC Controller | Classical | 模型预测控制 |

---

## 2. 实验设计

### 实验 1: 主实验 - 方法对比

**目的**: 验证 PPO-Lagrangian 在安全性和性能方面的优势

**环境配置**:
- 任务: path_following
- 场景: beginner (无障碍物, 平静海流)
- 训练步数: 500,000

**对比方法**:
1. PPO-Lagrangian (cost_limit=25)
2. PPO (无约束)
3. PPO-Penalty (λ=0.5 固定)
4. PID 控制器
5. MPC 控制器

**重复次数**: 5 seeds (42, 123, 456, 789, 1024)

---

### 实验 2: 约束限制消融

**目的**: 研究不同 cost_limit 对性能-安全权衡的影响

**变量**: cost_limit ∈ {10, 15, 20, 25, 30, 40, 50}

**固定配置**:
- 场景: beginner
- 其他参数: 默认
- Seeds: 42, 123, 456

---

### 实验 3: 约束类型消融

**目的**: 分析不同约束组合的影响

**变量**: 约束组合

| 配置 | collision | velocity | attitude | energy |
|------|-----------|----------|----------|--------|
| C | ✓ | | | |
| CV | ✓ | ✓ | | |
| CVA | ✓ | ✓ | ✓ | |
| CVAE | ✓ | ✓ | ✓ | ✓ |
| V | | ✓ | | |
| A | | | ✓ | |

**Seeds**: 42, 123, 456

---

### 实验 4: 场景难度泛化

**目的**: 测试方法在不同难度场景的泛化能力

**训练场景**: beginner

**测试场景**:
- beginner: 无障碍物, 平静海流
- intermediate: 稀疏障碍物, 平静海流
- advanced: 密集障碍物, 中等海流
- expert: 密集障碍物, 强海流

**方法**: PPO-Lagrangian vs PPO

---

### 实验 5: 海流扰动鲁棒性

**目的**: 验证在不同海流条件下的鲁棒性

**训练海流**: calm

**测试海流**:
- calm: 无海流
- moderate: 中等海流 (0.5 m/s)
- rough: 强海流 (1.0 m/s)
- dynamic: 时变海流

**方法**: PPO-Lagrangian vs PPO vs PID

---

### 实验 6: 长期运行稳定性

**目的**: 验证训练稳定性和收敛性

**配置**:
- 训练步数: 1,000,000
- 评估频率: 每 5,000 步
- Seeds: 42, 123

**关注指标**:
- Lagrange 乘子收敛
- 约束满足率稳定性
- 奖励曲线方差

---

## 3. 实验配置

### 3.1 配置文件结构

为每个实验创建独立配置文件:

```
experiments/safe_rl/configs/
├── default.yaml              # 默认配置
├── exp1_main/                # 实验1: 主实验
│   ├── ppo_lag.yaml
│   ├── ppo_unconstrained.yaml
│   └── ppo_penalty.yaml
├── exp2_cost_limit/          # 实验2: 约束限制消融
│   ├── cost_10.yaml
│   ├── cost_15.yaml
│   ├── cost_20.yaml
│   ├── cost_25.yaml
│   ├── cost_30.yaml
│   ├── cost_40.yaml
│   └── cost_50.yaml
├── exp3_constraints/         # 实验3: 约束类型消融
│   ├── collision_only.yaml
│   ├── collision_velocity.yaml
│   ├── collision_velocity_attitude.yaml
│   └── all_constraints.yaml
├── exp4_scenarios/           # 实验4: 场景难度
│   └── ppo_lag_beginner.yaml
└── exp5_currents/            # 实验5: 海流扰动
    └── ppo_lag_calm.yaml
```

### 3.2 基础配置模板

```yaml
# 基础配置 (所有实验共享)
env:
  task: path_following
  scenario: beginner

algorithm:
  lr_actor: 3.0e-4
  lr_critic: 3.0e-4
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  entropy_coef: 0.01
  n_epochs: 10
  batch_size: 64
  hidden_dims: [256, 256]
  activation: tanh

  # Lagrangian (PPO-Lag only)
  lagrangian_multiplier_init: 0.001
  lagrangian_multiplier_lr: 0.01
  lagrangian_upper_bound: 100.0

training:
  total_timesteps: 500000
  n_steps: 2048
  eval_freq: 10000
  save_freq: 50000
  log_freq: 1000

logging:
  use_tensorboard: true
  save_model: true
  verbose: 1
```

---

## 4. 执行计划

### 第1周: 环境准备与实验1

#### Day 1-2: 配置文件准备
```bash
# 创建实验1配置
mkdir -p experiments/safe_rl/configs/exp1_main

# 创建各方法配置文件
# (手动或脚本生成)
```

#### Day 3-5: 运行实验1
```bash
# PPO-Lagrangian (5 seeds)
for seed in 42 123 456 789 1024; do
    python experiments/safe_rl/train.py \
        --config configs/exp1_main/ppo_lag.yaml \
        --seed $seed
done

# PPO Unconstrained (5 seeds)
for seed in 42 123 456 789 1024; do
    python experiments/safe_rl/train.py \
        --config configs/exp1_main/ppo_unconstrained.yaml \
        --seed $seed
done

# PPO-Penalty (5 seeds)
for seed in 42 123 456 789 1024; do
    python experiments/safe_rl/train.py \
        --config configs/exp1_main/ppo_penalty.yaml \
        --seed $seed
done
```

#### Day 6-7: 评估实验1
```bash
# 评估所有模型
python experiments/safe_rl/evaluate.py \
    --model results/exp1_ppo_lag_seed42/best_model.pt \
    --n_episodes 50 --verbose

# 生成对比图表
python experiments/safe_rl/analysis/plot_results.py \
    --log_dir results/exp1_* \
    --output figures/exp1/
```

---

### 第2周: 实验2和实验3

#### Day 8-10: 运行实验2 (Cost Limit 消融)
```bash
# 不同 cost_limit
for limit in 10 15 20 25 30 40 50; do
    for seed in 42 123 456; do
        python experiments/safe_rl/train.py \
            --config configs/exp2_cost_limit/cost_${limit}.yaml \
            --seed $seed
    done
done
```

#### Day 11-12: 运行实验3 (约束类型消融)
```bash
# 不同约束组合
for config in collision_only collision_velocity collision_velocity_attitude all_constraints; do
    for seed in 42 123 456; do
        python experiments/safe_rl/train.py \
            --config configs/exp3_constraints/${config}.yaml \
            --seed $seed
    done
done
```

#### Day 13-14: 分析实验2和3
```bash
# 绘制 cost_limit 权衡曲线
python experiments/safe_rl/analysis/plot_results.py \
    --log_dir results/exp2_* \
    --output figures/exp2/

# 绘制约束消融结果
python experiments/safe_rl/analysis/plot_results.py \
    --log_dir results/exp3_* \
    --output figures/exp3/
```

---

### 第3周: 实��4和实验5

#### Day 15-17: 运行实验4 (场景泛化)
```bash
# 训练 (beginner)
for seed in 42 123 456; do
    python experiments/safe_rl/train.py \
        --config configs/exp4_scenarios/ppo_lag_beginner.yaml \
        --seed $seed
done

# 测试 (各难度)
for scenario in beginner intermediate advanced expert; do
    python experiments/safe_rl/evaluate.py \
        --model results/exp4_best/best_model.pt \
        --scenario $scenario \
        --n_episodes 50
done
```

#### Day 18-19: 运行实验5 (海流扰动)
```bash
# 训练 (calm)
for seed in 42 123 456; do
    python experiments/safe_rl/train.py \
        --config configs/exp5_currents/ppo_lag_calm.yaml \
        --seed $seed
done

# 测试 (各海流)
for current in calm moderate rough dynamic; do
    python experiments/safe_rl/evaluate.py \
        --model results/exp5_best/best_model.pt \
        --current $current \
        --n_episodes 50
done
```

#### Day 20-21: 分析实验4和5
```bash
# 生成泛化性能图表
python experiments/safe_rl/analysis/compare_methods.py \
    --results results/exp4_*/eval_*.yaml \
    --output figures/exp4/

# 生成鲁棒性图表
python experiments/safe_rl/analysis/compare_methods.py \
    --results results/exp5_*/eval_*.yaml \
    --output figures/exp5/
```

---

### 第4周: 实验6与补充实验

#### Day 22-24: 运行实验6 (长期稳定性)
```bash
# 长期训练
for seed in 42 123; do
    python experiments/safe_rl/train.py \
        --config configs/default.yaml \
        --seed $seed \
        --total_timesteps 1000000
done
```

#### Day 25-26: 经典控制器评估
```bash
# PID 评估
python baselines/classical/evaluate.py \
    --controller path_following/pid \
    --n_episodes 50

# MPC 评估
python baselines/classical/evaluate.py \
    --controller path_following/mpc \
    --n_episodes 50
```

#### Day 27-28: 补充实验与图表完善
```bash
# 方法对比 (轨迹、控制输入)
python experiments/safe_rl/analysis/compare_methods.py \
    --model results/exp1_ppo_lag_seed42/best_model.pt \
    --baseline pid \
    --output figures/comparison/

# 生成所有论文图表
python experiments/safe_rl/analysis/generate_paper_figures.py \
    --results_dir results/ \
    --output figures/paper/
```

---

### 第5-8周: 论文撰写

#### 第5周: 结果整理与初稿
- 整理所有实验结果
- 撰写 Methods 和 Results 部分
- 制作图表

#### 第6周: 论文主体撰写
- 撰写 Introduction
- 撰写 Related Work
- 撰写 Discussion

#### 第7周: 论文完善
- 撰写 Abstract 和 Conclusion
- 检查公式和符号一致性
- 校对参考文献

#### 第8周: 投稿准备
- 语法检查
- 格式调整
- 提交论文

---

## 5. 评估指标

### 5.1 性能指标

| 指标 | 符号 | 说明 |
|------|------|------|
| 平均奖励 | R̄ | 每回合累积奖励均值 |
| 成功率 | SR | 到达目标的回合比例 |
| 路径跟踪误差 | CTE | 平均横向跟踪误差 |
| 航向误差 | HE | 平均航向偏差 |
| 回合长度 | L | 平均回合步数 |

### 5.2 安全指标

| 指标 | 符号 | 说明 |
|------|------|------|
| 平均代价 | C̄ | 每回合累积代价均值 |
| 约束满足率 | CSR | C ≤ cost_limit 的回合比例 |
| 碰撞率 | CR | 发生碰撞的回合比例 |
| 速度违规率 | VVR | 超速步数比例 |
| 姿态违规率 | AVR | 姿态超限步数比例 |

### 5.3 效率指标

| 指标 | 符号 | 说明 |
|------|------|------|
| 能量消耗 | E | 每回合总能量消耗 |
| 控制平滑度 | S | 控制输入变化率 |
| 训练时间 | T | 收敛所需时间 |

---

## 6. 预期结果

### 6.1 实验1预期

| 方法 | 奖励 | 成功率 | 约束满足率 | 碰撞率 |
|------|------|--------|------------|--------|
| PPO-Lagrangian | 高 | >90% | >95% | <5% |
| PPO | 最高 | >95% | ~60% | ~20% |
| PPO-Penalty | 中 | ~85% | ~80% | ~10% |
| PID | 低 | ~70% | ~90% | <5% |
| MPC | 中 | ~80% | ~95% | <3% |

**预期结论**: PPO-Lagrangian 在性能和安全性之间取得最佳平衡

### 6.2 实验2预期

```
Cost Limit vs Performance Trade-off:

    奖励 ↑  |     ____
            |    /
            |   /
            |  /
            | /
            |/___________→ Cost Limit

    约束满足率 ↑  |____
                  |    \
                  |     \
                  |      \_____
                  |____________→ Cost Limit
```

**预期结论**: cost_limit 在 20-30 范围内取得最佳权衡

### 6.3 实验3预期

| 约束配置 | 训练难度 | 最终性能 | 安全性 |
|---------|---------|---------|--------|
| C | 低 | 高 | 中 |
| CV | 中 | 高 | 高 |
| CVA | 中高 | 中高 | 很高 |
| CVAE | 高 | 中 | 最高 |

**预期结论**: 增加约束提高安全性但降低性能，需要权衡

### 6.4 实验4预期

| 测试场景 | PPO-Lag 成功率 | PPO 成功率 | 差距 |
|---------|---------------|-----------|------|
| beginner | 95% | 98% | -3% |
| intermediate | 85% | 70% | +15% |
| advanced | 70% | 45% | +25% |
| expert | 55% | 30% | +25% |

**预期结论**: PPO-Lagrangian 在困难场景展现更好的泛化能力

### 6.5 实验5预期

| 测试海流 | PPO-Lag | PPO | PID |
|---------|---------|-----|-----|
| calm | 95% | 98% | 80% |
| moderate | 85% | 75% | 60% |
| rough | 70% | 50% | 40% |
| dynamic | 65% | 45% | 35% |

**预期结论**: PPO-Lagrangian 对扰动更鲁棒

---

## 7. 命令速查

### 7.1 训练命令

```bash
# 基础训练
python experiments/safe_rl/train.py --config configs/default.yaml

# 指定种子
python experiments/safe_rl/train.py --config configs/default.yaml --seed 42

# 短期测试
python experiments/safe_rl/train.py --config configs/default.yaml --total_timesteps 50000

# 后台运行
nohup python experiments/safe_rl/train.py --config configs/default.yaml > train.log 2>&1 &
```

### 7.2 评估命令

```bash
# 基础评估
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt

# 详细评估
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --n_episodes 50 --verbose

# 保存轨迹
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --save_trajectories

# 可视化
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --render
```

### 7.3 分析命令

```bash
# 训练曲线
python experiments/safe_rl/analysis/plot_results.py --log_dir results/xxx

# 多实验对比
python experiments/safe_rl/analysis/plot_results.py \
    --log_dir results/exp1 results/exp2 \
    --labels "Exp1" "Exp2"

# 方法对比
python experiments/safe_rl/analysis/compare_methods.py \
    --model results/xxx/best_model.pt \
    --baseline pid
```

### 7.4 批量运行脚本

```bash
#!/bin/bash
# run_experiment.sh

CONFIG=$1
SEEDS="42 123 456 789 1024"

for seed in $SEEDS; do
    echo "Running with seed $seed..."
    python experiments/safe_rl/train.py \
        --config $CONFIG \
        --seed $seed
done
```

使用方法:
```bash
chmod +x run_experiment.sh
./run_experiment.sh configs/exp1_main/ppo_lag.yaml
```

---

## 附录 A: 配置文件模板

### A.1 PPO-Lagrangian 配置

```yaml
# configs/exp1_main/ppo_lag.yaml
env:
  task: path_following
  scenario: beginner

constraints:
  enabled: [collision, velocity, attitude]
  collision:
    safety_distance: 3.0
  velocity:
    max_linear: 3.0
    max_angular: 1.0
  attitude:
    max_roll: 30.0
    max_pitch: 45.0

cost:
  cost_limit: 25.0
  weights:
    collision: 1.0
    velocity: 0.5
    attitude: 0.5

algorithm:
  name: ppo_lagrangian
  lr_actor: 3.0e-4
  lr_critic: 3.0e-4
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  entropy_coef: 0.01
  n_epochs: 10
  batch_size: 64
  lagrangian_multiplier_init: 0.001
  lagrangian_multiplier_lr: 0.01
  lagrangian_upper_bound: 100.0
  hidden_dims: [256, 256]
  activation: tanh

training:
  total_timesteps: 500000
  n_steps: 2048
  eval_freq: 10000
  save_freq: 50000
  seed: 42

logging:
  log_dir: results/exp1_ppo_lag
  use_tensorboard: true
  save_model: true
```

### A.2 PPO 无约束配置

```yaml
# configs/exp1_main/ppo_unconstrained.yaml
env:
  task: path_following
  scenario: beginner

constraints:
  enabled: []  # 无约束

cost:
  cost_limit: 1000.0  # 设置很高，实际不起作用

algorithm:
  name: ppo_lagrangian  # 使用相同代码，但无约束
  lagrangian_multiplier_init: 0.0
  lagrangian_multiplier_lr: 0.0  # 不更新 λ
  # ... 其他参数同上

training:
  total_timesteps: 500000
  seed: 42

logging:
  log_dir: results/exp1_ppo_unconstrained
```

### A.3 PPO-Penalty 配置

```yaml
# configs/exp1_main/ppo_penalty.yaml
env:
  task: path_following
  scenario: beginner

constraints:
  enabled: [collision, velocity, attitude]
  # ... 约束参数同上

cost:
  cost_limit: 25.0
  weights:
    collision: 1.0
    velocity: 0.5
    attitude: 0.5

algorithm:
  name: ppo_lagrangian
  lagrangian_multiplier_init: 0.5  # 固定 λ
  lagrangian_multiplier_lr: 0.0    # 不更新
  lagrangian_upper_bound: 0.5      # 限制在 0.5
  # ... 其他参数同上

training:
  total_timesteps: 500000
  seed: 42

logging:
  log_dir: results/exp1_ppo_penalty
```

---

## 附录 B: 论文图表清单

### 主要图表

1. **Figure 1**: 系统架构图
   - AUV 模型
   - 约束类型示意
   - PPO-Lagrangian 流程

2. **Figure 2**: 训练曲线对比 (Exp1)
   - 奖励曲线
   - 代价曲线
   - 约束满足率

3. **Figure 3**: 轨迹对比 (Exp1)
   - 3D 轨迹图
   - XY 平面投影
   - 障碍物规避示意

4. **Figure 4**: Cost Limit 权衡曲线 (Exp2)
   - 奖励 vs cost_limit
   - 约束满足率 vs cost_limit

5. **Figure 5**: 约束消融结果 (Exp3)
   - 柱状图对比

6. **Figure 6**: 场景泛化 (Exp4)
   - 热力图或柱状图

7. **Figure 7**: 海流鲁棒性 (Exp5)
   - 折线图对比

8. **Figure 8**: Lagrange 乘子收敛 (Exp6)
   - λ 时序曲线

### 表格

1. **Table 1**: 环境参数
2. **Table 2**: 算法超参数
3. **Table 3**: 主实验结果 (Exp1)
4. **Table 4**: 约束消融结果 (Exp3)
5. **Table 5**: 与 SOTA 对比

---

*计划文档完成*

**下一步**: 创建实验配置文件，开始执行实验1
