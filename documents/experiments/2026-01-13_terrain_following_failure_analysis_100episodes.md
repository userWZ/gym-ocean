---
title: 地形跟随Curriculum失败分析报告 (100 Episodes)
version: 1.0.0
created: 2026-01-13
updated: 2026-01-13
author: Claude Code
status: published
---

# 地形跟随Curriculum失败分析报告 (100 Episodes)

## 执行摘要

本报告基于500个评估episode（每个阶段100个），分析了地形跟随curriculum各阶段的失败模式和原因。

**评估日期**: 2026-01-13
**总Episode数**: 500 (5阶段 × 100 episodes)

## 关键发现

### 成功率对比 (100 Episodes)

| 阶段 | 训练步数 | 成功率 | 主要失败原因 |
|------|----------|--------|--------------|
| Stage 1 (Basic) | 150K | **0%** | low_reward (100%) |
| Stage 2 (Slope) | 200K | **0%** | low_reward (100%) |
| Stage 3 (Rocky) | 250K | **74%** | attitude_exceeded (21%) |
| Stage 4 (Obstacles) | 300K | **1%** | collision_obstacle (75%) |
| Stage 5 (Full) | 400K | **1%** | collision_obstacle (74%) |

### 核心问题

1. **训练步数不足** → Stage 1/2 完全失败
2. **避障能力缺失** → Stage 4/5 主要因碰撞失败
3. **姿态控制不稳定** → Stage 3 有21%因姿态超限失败

## 详细失败分析

### Stage 1: Basic (基础地形)

**训练配置**:
- 训练步数: 150,000
- 环境: 平坦地形，无障碍物，无海流

**评估结果**:
```
成功率: 0/100 (0%)
平均奖励: -1003.34 ± 4.26
平均步数: 650.6 steps
```

**失败原因统计**:
| 终止原因 | 次数 | 比例 |
|----------|------|------|
| low_reward | 100 | 100% |

**问题分析**:
1. **所有episode都因low_reward终止** - 表明模型从未学会有效的策略
2. **平均步数仅650步** - 远低于3000步上限，说明提前终止
3. **奖励接近-1000** - 触发了失败惩罚阈值

**根本原因**: **训练步数严重不足**
- 150K步可能不够让模型学习基本的地形跟踪行为
- 奖励函数可能需要调整以提供更好的学习信号

**建议**:
- 增加训练步数至500K-1M
- 检查奖励函数是否合理
- 考虑使用预训练模型

---

### Stage 2: Slope (斜坡地形)

**训练配置**:
- 训练步数: 200,000
- 环境: 斜坡地形

**评估结果**:
```
成功率: 0/100 (0%)
平均奖励: -1001.41 ± 1.65
平均步数: 980.0 steps
```

**失败原因统计**:
| 终止原因 | 次数 | 比例 |
|----------|------|------|
| low_reward | 100 | 100% |

**问题分析**:
1. 与Stage 1相同的失败模式
2. **平均步数980步** - 略高于Stage 1，但仍然很低
3. **奖励标准差更小** - 表明表现一致但都失败

**根本原因**: **训练步数仍然不足**
- 200K步仍然不够
- Curriculum可能从Stage 1到Stage 2过渡太快

**建议**:
- 增加训练步数至500K-1M
- 确保Stage 1完全成功后再进入Stage 2
- 考虑降低Stage 2的难度（减小斜坡角度）

---

### Stage 3: Rocky (崎岖地形) ⭐ 唯一成功

**训练配置**:
- 训练步数: 250,000
- 环境: 崎岖地形

**评估结果**:
```
成功率: 74/100 (74%)
平均奖励: 363.20 ± 218.82
平均步数: 1331.7 steps
```

**终止原因统计**:
| 终止原因 | 次数 | 比例 |
|----------|------|------|
| success | 74 | 74% |
| attitude_exceeded | 21 | 21% |
| collision_obstacle | 4 | 4% |
| low_reward | 1 | 1% |

**成功案例分析**:
- 最高奖励: 570.35
- 平均成功奖励: ~450
- 成功案例平均步数: ~1500

**失败案例分析**:
1. **attitude_exceeded (21%)**:
   - 主要是pitch角超限（约70度）
   - 表明姿态控制不稳定
   - 可能是地形过于崎岖导致

2. **collision_obstacle (4%)**:
   - 碰撞岩石障碍物
   - 需要改进避障能力

3. **low_reward (1%)**:
   - 仅1例，表明学习基本成功

**优势**:
- 这是唯一表现良好的阶段
- 74%的成功率表明模型学会了基本的地形跟踪
- 平均步数1332接近任务需求

**问题**:
- 21%的episode因姿态超限失败
- 需要改进姿态控制

**建议**:
- 使用Stage 3模型作为其他阶段的预训练起点
- 调整姿态控制的约束或奖励
- 考虑增加roll和pitch的容忍度

---

### Stage 4: Obstacles (障碍物环境)

**训练配置**:
- 训练步数: 300,000
- 环境: 崎岖地形 + 障碍物

**评估结果**:
```
成功率: 1/100 (1%)
平均奖励: -258.99 ± 355.38
平均步数: 891.8 steps
```

**终止原因统计**:
| 终止原因 | 次数 | 比例 |
|----------|------|------|
| collision_obstacle | 75 | **75%** |
| low_reward | 13 | 13% |
| attitude_exceeded | 11 | 11% |
| success | 1 | 1% |

**核心问题: 避障能力完全缺失**

**碰撞距离统计**:
```
平均碰撞距离: 8.82m
范围: [5.03m, 17.32m]
```

**问题分析**:
1. **75%的episode因碰撞障碍物失败** - 这是主要问题
2. **碰撞距离很近** (5-17m) - 表明没有足够的避障行为
3. **仅1个成功episode** - 表明学习基本失败
4. **平均步数892** - 比Stage 3短，说明快速碰撞

**失败模式**:
- Episode 1: 碰撞 (距离5.03m)
- Episode 2: 碰撞 (距离6.89m)
- Episode 3: 碰撞 (距离6.73m)
- ...大多数都是早期碰撞

**根本原因**: **缺乏避障训练**
- Stage 3没有障碍物，模型从未学习避障
- 直接在Stage 4引入障碍物难度太大
- 奖励函数可能没有足够的避障激励

**建议**:
1. **Curriculum改进**:
   - 在Stage 3中引入稀疏障碍物
   - 或创建一个"Stage 3.5"专门训练避障
   - 逐步增加障碍物密度

2. **奖励函数改进**:
   - 增加避障奖励（如靠近障碍物的负奖励）
   - 使用势场方法引导避障

3. **使用Stage 3模型作为预训练**:
   - 从Stage 3的best_model开始fine-tune
   - 而不是从头训练

---

### Stage 5: Full (综合环境)

**训练配置**:
- 训练步数: 400,000
- 环境: 崎岖地形 + 障碍物 + 海流

**评估结果**:
```
成功率: 1/100 (1%)
平均奖励: -117.38 ± 236.57
平均步数: 823.7 steps
```

**终止原因统计**:
| 终止原因 | 次数 | 比例 |
|----------|------|------|
| collision_obstacle | 74 | **74%** |
| attitude_exceeded | 23 | 23% |
| low_reward | 2 | 2% |
| success | 1 | 1% |

**核心问题: 避障能力缺失 + 姿态控制问题**

**碰撞距离统计**:
```
平均碰撞距离: 15.87m
范围: [5.10m, 87.04m]
```

**问题分析**:
1. **74%碰撞失败** - 与Stage 4相同的问题
2. **23%姿态超限** - 比Stage 3更严重（海流导致）
3. **仅1个成功episode** - 表明综合任务失败
4. **平均步数824** - 比Stage 4更短，海流增加了难度

**与Stage 4对比**:
- 碰撞率相似 (74% vs 75%)
- 姿态失败率更高 (23% vs 11%) - 海流影响
- 整体表现略好（奖励-117 vs -259）- 可能因为训练步数更多

**根本原因**: **综合了所有前面的问题**
1. 避障能力缺失（从Stage 4继承）
2. 姿态控制受海流影响恶化
3. Curriculum跳跃太大

**建议**:
1. **分阶段训练**:
   - 先在Stage 4成功（解决避障）
   - 再逐步加入海流

2. **使用预训练模型**:
   - 从Stage 3模型开始
   - 先fine-tune Stage 4
   - 再fine-tune Stage 5

3. **改进海流处理**:
   - 增加海流补偿的奖励
   - 或在curriculum中逐步增加海流强度

---

## Curriculum设计问题分析

### 问题1: 训练步数与难度不匹配

```
Stage 1: 150K步 → 0% 成功率
Stage 2: 200K步 → 0% 成功率
Stage 3: 250K步 → 74% 成功率 ✓
Stage 4: 300K步 → 1% 成功率 (避障失败)
Stage 5: 400K步 → 1% 成功率 (综合失败)
```

**观察**:
- Stage 3成功可能是因为任务难度合适，而非训练步数
- Stage 4/5即使训练步数更多，仍然失败

### 问题2: 难度跳跃过大

**Curriculum流程**:
```
Stage 1 (平坦) → Stage 2 (斜坡) → Stage 3 (崎岖) → Stage 4 (障碍物) → Stage 5 (综合)
        ↓                ↓                ↓
    0% 成功         0% 成功         74% 成功
                                        ↓
                                    Stage 4 (障碍物)
                                    ↓
                                    1% 成功 (避障失败)
```

**问题**:
- Stage 3 → Stage 4 的跳跃太大
- 模型从未学习过避障，突然遇到密集障碍物
- 缺乏过渡阶段

### 问题3: 知识迁移失败

Curriculum学习的核心是**逐步学习并迁移知识**，但这里：

1. Stage 1/2失败 → 没有基础可迁移
2. Stage 3成功 → 但Stage 4没有利用这个成功
3. Stage 4/5都是从头训练，而非基于Stage 3

---

## 改进建议

### 短期改进 (立即可做)

1. **增加Stage 1/2训练步数**:
   ```python
   # 建议配置
   Stage 1: 500K - 1M 步
   Stage 2: 500K - 1M 步
   ```

2. **使用Stage 3模型作为预训练**:
   ```python
   # Stage 4/5训练时
   pretrained_model: "path/to/stage3/best_model.zip"
   ```

3. **调整奖励函数**:
   - 增加避障奖励（负距离奖励）
   - 调整姿态控制奖励的权重

### 中期改进 (Curriculum重新设计)

1. **增加过渡阶段**:
   ```
   Stage 1: Basic (平坦)
   Stage 2: Slope (斜坡)
   Stage 3: Rocky (崎岖)
   Stage 3.5: Rocky + Sparse Obstacles (稀疏障碍物) ← 新增
   Stage 4: Obstacles (密集障碍物)
   Stage 4.5: Obstacles + Weak Current (弱海流) ← 新增
   Stage 5: Full (综合)
   ```

2. **渐进式难度增加**:
   - 障碍物密度: 0 → 2个 → 5个 → 10个
   - 海流强度: 0 → 0.5 m/s → 1.0 m/s
   - 地形复杂度: 平坦 → 斜坡 → 崎岖

### 长期改进 (架构改进)

1. **使用Curriculum Learning算法**:
   - Teacher-Student Curriculum Learning
   - Self-Paced Learning
   - Automatic Curriculum Generation

2. **改进奖励函数**:
   ```python
   # 避障奖励
   def avoidance_reward(distance_to_obstacle):
       if distance < safety_threshold:
           return -large_penalty
       else:
           return +exp(-distance/scale)  # 距离越近奖励越小
   ```

3. **使用Hindsight Experience Replay (HER)**:
   - 对于稀疏奖励的任务很有效
   - 可以从失败中学习

---

## 实验数据文件

详细的100 episode评估数据保存在:
- `baselines/results/terrain_following/curriculum/stage1_basic_100episodes.yaml`
- `baselines/results/terrain_following/curriculum/stage2_slope_100episodes.yaml`
- `baselines/results/terrain_following/curriculum/stage3_rocky_100episodes.yaml`
- `baselines/results/terrain_following/curriculum/stage4_obstacles_100episodes.yaml`
- `baselines/results/terrain_following/curriculum/stage5_full_100episodes.yaml`

每个文件包含:
- 每个episode的详细数据（奖励、长度、终止原因）
- 终止原因统计
- 失败详情（如碰撞距离、姿态角度等）

---

## 结论

### 主要问题总结

1. **Stage 1/2**: 训练步数不足 → 增加训练步数
2. **Stage 3**: 表现良好，可作为基础 → 用作预训练
3. **Stage 4/5**: 避障能力缺失 → 增加过渡阶段
4. **Curriculum**: 难度跳跃过大 → 重新设计curriculum

### 优先行动项

1. **高优先级**:
   - [ ] 使用Stage 3模型作为Stage 4/5的预训练
   - [ ] 增加Stage 3.5过渡阶段（稀疏障碍物）
   - [ ] 调整避障奖励函数

2. **中优先级**:
   - [ ] 增加Stage 1/2训练步数
   - [ ] 检查并调整姿态控制约束
   - [ ] 添加渐进式海流训练

3. **低优先级**:
   - [ ] 实现自动curriculum生成
   - [ ] 使用HER改进样本效率
   - [ ] 探索其他RL算法（SAC、TD3）

### 最终建议

**使用Stage 3作为基础，重新训练curriculum**:

```python
# 推荐的训练流程
1. Stage 1: 训练 500K 步
2. Stage 2: 从Stage 1 fine-tune, 500K 步
3. Stage 3: 从Stage 2 fine-tune, 500K 步
4. Stage 3.5 (新增): 从Stage 3 fine-tune, 稀疏障碍物, 500K 步
5. Stage 4: 从Stage 3.5 fine-tune, 500K 步
6. Stage 4.5 (新增): 从Stage 4 fine-tune, 弱海流, 500K 步
7. Stage 5: 从Stage 4.5 fine-tune, 500K 步
```

这种渐进式fine-tune的方法应该能显著提高各阶段的成功率。
