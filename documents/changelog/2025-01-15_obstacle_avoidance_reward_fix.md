---
title: 避障奖励函数语义修复
version: 1.0.0
created: 2025-01-15
updated: 2025-01-15
author: Claude
status: published
---

# 避障奖励函数语义修复

## 问题概述

在课程学习 Stage 4-5 的训练和评估中，发现 `obstacle_avoidance` 奖励始终为 **-5.0/步**，导致模型无法学习有效的避障策略。

## 根本原因分析

### 1. 传感器语义理解错误

`sensor_readings` 是**接近度（closeness）**，而非距离：
- `0` = 远/无障碍物检测（声纳范围内无目标）
- `1` = 接触/碰撞

旧代码错误地认为：
- `0` = 接触（危险）
- `1` = 远（安全）

### 2. 检测范围与起始位置

分析发现：
- 车辆起始位置：`(-260, -28, -35)`
- 最近障碍物：`(-163, 13, -33)`，距离 **106m**
- 声纳范围：**25m**

所有障碍物都不在检测范围内，`sensor_readings` 全为 0。

### 3. 错误的奖励计算

旧代码 `_compute_obstacle_avoidance_reward()`:
```python
min_reading = np.min(sensor_readings)  # = 0
if min_reading < self.danger_zone:     # 0 < 0.35 → True
    penalty = -3.0 * (1 - 0/0.35)      # = -3.0
```

加上前方扇区惩罚 `-2.0`，总计 **-5.0/步**。

## 修复方案

### rewards.py 奖励函数 v3

关键修改：
1. 正确理解接近度语义：`max(readings)` 是最近障碍物
2. 检测无障碍物时给正奖励
3. 接近度超过阈值时才给惩罚

```python
def _compute_obstacle_avoidance_reward(...):
    # 碰撞惩罚
    if collided:
        return self.collision_penalty
    
    max_closeness = np.max(sensor_readings)
    
    # 无障碍物检测 → 安全
    if max_closeness < 0.01:
        return self.safe_distance_bonus * 0.5
    
    # 危险区域惩罚
    closeness_threshold = 1.0 - self.danger_zone  # 0.65
    if max_closeness > closeness_threshold:
        danger_factor = (max_closeness - closeness_threshold) / (1 - closeness_threshold)
        reward -= 3.0 * danger_factor
    
    # 安全区域正奖励
    elif max_closeness < 0.5:
        safety_factor = (0.5 - max_closeness) / 0.5
        reward += self.safe_distance_bonus * safety_factor
    
    # 前方扇区惩罚
    if front_max > 0.6:
        front_penalty = -2.0 * ((front_max - 0.6) / 0.4)
        reward += front_penalty
    
    return reward
```

## 修复效果

| 状态 | 修复前 | 修复后 |
|------|--------|--------|
| 无障碍物 (readings=0) | **-5.0** | **+0.5** |
| 远距离 (closeness=0.1) | -5.0 | **+0.8** |
| 中等距离 (closeness=0.5) | -5.0 | **0.0** |
| 接近危险 (closeness=0.7) | -5.0 | **-0.9** |
| 非常接近 (closeness=0.9) | -5.0 | **-3.6** |
| 碰撞 | -10.0 | -10.0 |

## 训练结果

### Stage 4

| 版本 | 评估奖励 | Episode 长度 | 状态 |
|------|----------|--------------|------|
| v4 (修复前) | -10000 | ~800 | 触发截断 |
| **v5 (修复后)** | **-2523** | **2307** | 正常完成 |

提升幅度：**约 75%**

### Stage 5

训练中，初始评估奖励 -4179（vs 之前的 -10000）

## 相关文件

- 修复位置：`gym_ocean/envs/terrain_following/rewards.py` 行 182-263
- Stage 4 v5 模型：`baselines/results/terrain_following/curriculum/stage4_obstacles_ppo_20260115_150011`
- Stage 5 v5 模型：`baselines/results/terrain_following/curriculum/stage5_full_ppo_20260115_150652`

## 教训

1. **理解传感器语义**：在使用传感器数据前，务必确认数据的物理含义
2. **边界条件测试**：需要测试"无检测"（全 0）的情况
3. **奖励信号验证**：训练前应验证奖励函数在不同状态下的输出是否符合预期
