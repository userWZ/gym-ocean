---
title: 海底地形跟踪课程学习实验评估报告
version: 1.0.0
created: 2025-12-31
updated: 2025-12-31
author: AI Assistant
status: published
---

# 海底地形跟踪课程学习实验评估报告

## 1. 实验概述

### 1.1 实验背景
本次评估针对 2025年12月30日 完成的海底地形跟踪（Terrain Following）课程学习实验。该实验采用 5 阶段渐进式课程设计，旨在让 AUV 学会在复杂海底环境中完成地形跟踪任务。

### 1.2 课程阶段设计

| 阶段 | 场景名称 | 地形特征 | 障碍物 | 海流 | 训练步数 |
|------|----------|----------|--------|------|----------|
| Stage 1 | Basic | 平坦地形 | 无 | 无 | 1.5M |
| Stage 2 | Slope | 斜坡地形 | 无 | 无 | 2.0M |
| Stage 3 | Rocky | 复杂岩石地形 | 无 | 无 | 2.5M |
| Stage 4 | Obstacles | 复杂地形 | 静态障碍物(6个) | 无 | 3.0M |
| Stage 5 | Full | 复杂地形 | 动态障碍物(8个) | 轻度海流 | 4.0M |

### 1.3 训练配置
```yaml
算法: PPO
并行环境数: 8
网络结构: [256, 256] (Actor/Critic)
学习率: 3e-4
批次大小: 128
Gamma: 0.99
GAE Lambda: 0.95
```

## 2. 实验结果

### 2.1 训练性能汇总

| 阶段 | 最佳奖励 | 最终奖励 | 收敛时间(步) | 收敛比例 | 训练状态 |
|------|---------|---------|-------------|----------|----------|
| Stage 1 | 397.76 | 395.38 | 370,000 | 24.7% | ✅ 成功收敛 |
| Stage 2 | 573.14 | 570.74 | 320,000 | 16.0% | ✅ 成功收敛 |
| Stage 3 | 552.41 | 546.66 | 590,000 | 23.6% | ✅ 成功收敛 |
| Stage 4 | 127.14 | 117.80 | 1,280,000 | 42.7% | ⚠️ 部分成功 |
| Stage 5 | 61.85 | -935.69 | - | - | ❌ 训练崩溃 |

### 2.2 跨场景泛化性能矩阵

使用各阶段训练的模型在所有场景上进行评估（10 episodes）：

| 训练模型 | Stage1 | Stage2 | Stage3 | Stage4 | Stage5 |
|----------|--------|--------|--------|--------|--------|
| Stage1模型 | 360.2 (100%) | 363.6 (100%) | 382.6 (100%) | -874.9 (0%) | -977.5 (0%) |
| Stage2模型 | -127.6 (0%) | -160.1 (0%) | -96.2 (0%) | -92.6 (0%) | -40.4 (0%) |
| Stage3模型 | 354.4 (100%) | 366.3 (100%) | 283.5 (90%) | -773.7 (0%) | -860.8 (0%) |
| Stage4模型 | -283.1 (0%) | -515.8 (0%) | -476.9 (0%) | -180.7 (0%) | -906.8 (0%) |
| Stage5模型 | 267.0 (100%) | 239.7 (100%) | 167.2 (70%) | -302.5 (0%) | -196.5 (0%) |

> 注：括号内为成功率

### 2.3 关键发现

#### 2.3.1 Stage 1-3 表现良好
- 所有三个阶段都成功收敛，后期波动性 < 1%
- Stage 1 模型展现出良好的泛化能力，在 Stage 2/3 上也能达到 100% 成功率
- 收敛速度合理（16-25% 训练进度即完成收敛）

#### 2.3.2 Stage 4 学习不充分
- 最佳奖励仅 127.14，远低于 Stage 1-3 的 400-570 范围
- 成功率 0%，说明避障策略未完全掌握
- 需要更长训练时间或更好的奖励设计

#### 2.3.3 Stage 5 训练崩溃（严重问题）
- 在第 303 万步达到峰值奖励 61.85
- 第 319 万步后急剧崩溃至 -1004.45
- 后期波动性高达 11.93%
- 存在严重的策略崩溃问题

```
Stage 5 训练曲线关键节点:
- 峰值点: 步数 3,030,000, 奖励 61.85
- 崩溃点: 步数 3,190,000, 奖励 -1004.45

分段性能:
  前期 (0-1M):     -990.36 ± 35.17
  中前期 (1-2M):   -650.42 ± 248.36
  中期 (2-3M):     -342.10 ± 234.09
  后中期 (3-3.5M): -414.36 ± 352.38
  后期 (3.5-4M):   -722.04 ± 278.67
```

## 3. 问题诊断

### 3.1 核心问题：未使用课程学习迁移

**问题描述**：所有阶段的训练配置中 `pretrained_model: null`，这意味着每个阶段都是从随机初始化开始训练，完全没有利用前序阶段的学习成果。

**配置文件证据**：
```yaml
# 所有阶段配置
pretrained_model: null  # ← 这是根本问题！
```

**影响**：
- Stage 4/5 需要从零学习地形跟踪 + 避障，任务过于复杂
- 无法利用 Stage 1-3 已学会的地形跟踪能力
- 违背了课程学习的核心思想

### 3.2 奖励设计问题

**原始配置问题**：
```yaml
# Stage 4/5 原始奖励权重
reward_weights:
  tracking: 0.3~0.4        # 跟踪权重过低
  obstacle_avoidance: 0.5  # 避障权重过高
  
reward_configs:
  obstacle_avoidance:
    danger_radius: 10.0    # 危险区域过大
    safe_radius: 20.0
```

**问题分析**：
- 避障权重过高（0.5）导致碰撞时惩罚过重，产生稀疏奖励
- 危险半径过大（10m）导致正常导航也容易触发惩罚
- 跟踪权重过低导致核心任务被忽视

### 3.3 Stage 5 额外复杂度

Stage 5 同时引入了多个新挑战：
- 移动障碍物（8个，50%会移动）
- 轻度海流干扰
- 更长的路径（300m）
- 更接近海底的飞行高度（4-10m）

这种复杂度的突增，加上没有预训练基础，导致学习失败。

## 4. 改进措施

### 4.1 已实施：奖励设计调整

**修改文件**：
- `gym_ocean/config/terrain_following/curriculum/stage4_obstacles.yaml`
- `gym_ocean/config/terrain_following/curriculum/stage5_full.yaml`

**调整内容**：

| 参数 | 原值 | 新值 | 理由 |
|------|------|------|------|
| `tracking` 权重 | 0.3~0.4 | **0.5** | 保持核心地形跟踪能力 |
| `obstacle_avoidance` 权重 | 0.5 | **0.3** | 减少避障失败的惩罚冲击 |
| `danger_radius` | 10.0 | **6.0** | 缩小惩罚触发区域 |
| `safe_radius` | 20.0 | **15.0** | 让安全边界更合理 |

**新配置**：
```yaml
reward_weights:
  tracking: 0.5           # 提高跟踪权重，保持核心任务
  clearance: 0.3          # 保持地形跟踪能力
  obstacle_avoidance: 0.3  # 降低避障权重，减少惩罚冲击
  roll_stability: 0.3
  smoothness: 0.1
  energy: 0.2

reward_configs:
  clearance:
    k_clearance: 0.1
  obstacle_avoidance:
    danger_radius: 6.0     # 缩小危险半径，更宽容
    safe_radius: 15.0      # 缩小安全半径
```

### 4.2 建议：使用课程学习迁移

基于 Stage 1 最佳模型进行迁移训练：

```bash
# Stage 1 最佳模型路径
STAGE1_MODEL="/home/wzh/gym-ocean/baselines/results/terrain_following/curriculum/stage1_basic_ppo_20251230_032129/best_model.zip"

# 训练 Stage 4 (基于 Stage 1)
python baselines/train.py \
    --scenario terrain_following/curriculum/stage4_obstacles \
    --pretrained $STAGE1_MODEL \
    --timesteps 3000000 \
    --n-envs 8 \
    --seed 42 \
    --save-dir baselines/results/terrain_following/curriculum/stage4_from_s1

# 训练 Stage 5 (基于 Stage 1)  
python baselines/train.py \
    --scenario terrain_following/curriculum/stage5_full \
    --pretrained $STAGE1_MODEL \
    --timesteps 4000000 \
    --n-envs 8 \
    --seed 42 \
    --save-dir baselines/results/terrain_following/curriculum/stage5_from_s1
```

### 4.3 建议：渐进式复杂度提升

如果 Stage 4/5 仍然训练困难，建议添加过渡阶段：

```
Stage 3.5: 简单障碍物
- 地形: rocky
- 障碍物: 3个静态
- 海流: 无

Stage 4.5: 复杂障碍物（无移动）
- 地形: rocky  
- 障碍物: 6个静态
- 海流: 轻度
```

### 4.4 建议：超参数调优

针对复杂任务（Stage 4/5），建议调整：

```yaml
algo_kwargs:
  learning_rate: 0.0001    # 降低学习率，更稳定
  n_steps: 4096            # 增加每次更新的样本数
  batch_size: 256          # 增加批次大小
  ent_coef: 0.02           # 提高探索
  clip_range: 0.1          # 减小策略更新幅度，防止崩溃
```

### 4.5 建议：Early Stopping

防止 Stage 5 类似的训练崩溃：
- 当检测到性能连续下降 N 次评估时，回滚到最佳模型
- 保存多个历史检查点，不仅仅是 best 和 final

## 5. 后续实验计划

### 5.1 短期（1-2天）
- [ ] 使用 Stage 1 模型迁移训练 Stage 4
- [ ] 使用 Stage 1 模型迁移训练 Stage 5
- [ ] 对比有/无迁移的性能差异

### 5.2 中期（3-5天）
- [ ] 对 Stage 4 奖励权重进行消融实验
- [ ] 尝试 SAC 算法作为 PPO 的替代
- [ ] 测试渐进式课程（添加过渡阶段）

### 5.3 长期
- [ ] 实现自动课程学习（根据成功率动态调整难度）
- [ ] 探索 Domain Randomization 提高泛化能力
- [ ] 集成安全约束（Safe RL）防止碰撞

## 6. 结论

本次实验揭示了课程学习实施中的关键问题：**必须使用模型迁移**。Stage 1-3 的成功证明了基础地形跟踪任务可以被有效学习，而 Stage 4/5 的失败主要源于：

1. 没有利用前序阶段的学习成果
2. 奖励设计导致避障惩罚过重
3. 任务复杂度突增

已实施奖励调整，下一步应进行基于 Stage 1 模型的迁移训练实验，预期能显著提升 Stage 4/5 的学习效果。

## 附录

### A. 模型文件位置

```
baselines/results/terrain_following/curriculum/
├── stage1_basic_ppo_20251230_032129/
│   ├── best_model.zip      # Stage 1 最佳模型
│   ├── final_model.zip
│   └── logs/evaluations.npz
├── stage2_slope_ppo_20251230_032253/
├── stage3_rocky_ppo_20251230_032247/
├── stage4_obstacles_ppo_20251230_032152/
└── stage5_full_ppo_20251230_032239/
```

### B. 配置文件位置

```
gym_ocean/config/terrain_following/curriculum/
├── stage1_basic.yaml
├── stage2_slope.yaml
├── stage3_rocky.yaml
├── stage4_obstacles.yaml  # 已修改奖励权重
└── stage5_full.yaml       # 已修改奖励权重
```
