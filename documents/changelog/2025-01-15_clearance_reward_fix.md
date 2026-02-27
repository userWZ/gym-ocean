---
title: 海底间隙奖励函数修复
version: 1.0.0
created: 2025-01-15
updated: 2025-01-15
author: Claude
status: published
---

# 海底间隙（Clearance）奖励函数修复

## 问题概述

在修复障碍物避障奖励后，评估发现所有 episode 仍以失败告终，但原因变为 **海底碰撞（seafloor_collision）** 而非障碍物碰撞。

## 问题分析

### 1. 评估数据

**Stage 4 v5 评估结果**：
| Episode | Steps | Reward | 终止原因 | 最小间隙 | 平均间隙 |
|---------|-------|--------|----------|----------|----------|
| 1 | 2454 | -2427 | seafloor | 1.0m | 5.0m |
| 2 | 2201 | -760 | seafloor | 1.0m | 5.2m |
| 3 | 2107 | -1825 | seafloor | 1.0m | 5.1m |
| 4 | 2967 | -2831 | seafloor | 1.0m | 5.9m |
| 5 | 2124 | -4398 | seafloor | 1.0m | 5.1m |

**统计**: 100% 海底碰撞，0% 障碍物碰撞

### 2. 奖励分量分析

**单 Episode 奖励分解 (2480 步)**：
| 奖励分量 | 值 | 说明 |
|----------|------|------|
| obstacle_avoidance | **+1229.5** | ✅ 修复有效 |
| tracking | -628.7 | 路径跟踪误差 |
| clearance | **-2607.3** | 🔴 最大负因素 |
| roll_stability | -0.7 | 正常 |
| smoothness | -0.1 | 正常 |
| energy | -0.6 | 正常 |

### 3. 海底间隙统计

- 平均: 5.52m（目标 7m）
- 最小: 1.00m（碰撞阈值）
- 危险区(<3m): **20.9%** - 约 1/5 时间处于危险高度

## 根本原因

旧版 `_compute_clearance_reward()` 只计算目标高度偏差的平方惩罚：

```python
def _compute_clearance_reward(self, clearance: float) -> float:
    clearance_error = abs(clearance - self.target_clearance)
    return -(clearance_error ** 2) * self.k_clearance
```

**问题**：
1. 没有对接近海底的危险行为给予强惩罚
2. 保持安全距离时没有正向激励
3. 权重 0.3 相对不足

## 修复方案

### 1. 奖励函数 v2

新增三区奖励机制：

```python
def _compute_clearance_reward(self, clearance: float) -> float:
    min_safe_clearance = 3.0  # 最小安全距离
    danger_zone_clearance = 2.0  # 危险区阈值
    
    # 危险区 (<=2m): 强惩罚 [-10, -3]
    if clearance <= danger_zone_clearance:
        penalty = -3.0 - 7.0 * (1 - clearance / danger_zone_clearance)
        return penalty
    
    # 警戒区 (2-3m): 中等惩罚 [-3, -0.5]
    if clearance < min_safe_clearance:
        t = (clearance - danger_zone_clearance) / (min_safe_clearance - danger_zone_clearance)
        penalty = -3.0 + 2.5 * t
        return penalty
    
    # 安全区 (>=3m): 正向基础奖励 + 目标偏差惩罚
    clearance_error = abs(clearance - self.target_clearance)
    base_reward = 0.3
    error_penalty = -(clearance_error ** 2) * self.k_clearance * 0.5
    return base_reward + error_penalty
```

### 2. 奖励函数测试

| Clearance | Reward | 状态 |
|-----------|--------|------|
| 0.5m | -8.25 | 🔴 极度危险 |
| 1.0m | -6.50 | 🔴 碰撞边缘 |
| 2.0m | -3.00 | 🟡 危险区边缘 |
| 3.0m | -0.66 | 🟡 警戒区边缘 |
| 5.0m | +0.06 | ✅ 安全区 |
| 7.0m | +0.30 | ✅ 目标高度 |

### 3. 权重调整

所有阶段 `clearance` 权重从 0.3-0.4 提高到 **0.6**：

```yaml
reward_weights:
  tracking: 0.5
  clearance: 0.6    # 提高权重，优先保持安全高度
  obstacle_avoidance: 0.5
  roll_stability: 0.4
  smoothness: 0.15
  energy: 0.2
```

## 影响的文件

### 修改的文件
- `gym_ocean/envs/terrain_following/rewards.py` - clearance 奖励函数 v2
- `gym_ocean/config/terrain_following/curriculum/stage1_basic.yaml` - 权重 0.6
- `gym_ocean/config/terrain_following/curriculum/stage2_slope.yaml` - 权重 0.6
- `gym_ocean/config/terrain_following/curriculum/stage3_rocky.yaml` - 权重 0.6
- `gym_ocean/config/terrain_following/curriculum/stage4_obstacles.yaml` - 权重 0.6
- `gym_ocean/config/terrain_following/curriculum/stage5_full.yaml` - 权重 0.6

### 新增文件
- `baselines/test_clearance_reward.py` - clearance 奖励测试脚本
- `baselines/analyze_collision.py` - 碰撞分析脚本
- `baselines/analyze_rewards_v5.py` - 奖励分量分析脚本

## 重新训练

需要从 Stage 4 开始重新训练，因为：
1. Stage 1-3 使用的 clearance 奖励函数也有问题
2. 但 Stage 1-3 地形简单，模型仍能学会基本的高度保持
3. Stage 4+ 需要更精确的高度控制

训练命令：
```bash
python3 baselines/train.py \
    --scenario terrain_following/curriculum/stage4_obstacles \
    --timesteps 300000 \
    --pretrained baselines/results/.../stage3_rocky.../best_model.zip \
    --curriculum-lr 0.0001
```

## 预期效果

1. 模型学会避免接近海底（危险区强惩罚）
2. 保持在目标高度附近（正向激励）
3. 减少海底碰撞，提高任务成功率
