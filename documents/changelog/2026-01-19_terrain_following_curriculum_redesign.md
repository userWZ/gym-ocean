---
title: 地形跟踪课程设计重构 - 移除独立障碍物
version: 1.0.0
created: 2026-01-19
updated: 2026-01-19
author: Wang Zihao
status: published
---

# 地形跟踪课程设计重构

## 变更概述

**核心理念变更**：在地形跟踪（Terrain Following）任务中，挑战应当来自**地形本身**（山丘、岩石、起伏），而不是独立的悬浮障碍物。

> "terrain_following，似乎存在障碍物是一个错误的命题，障碍物应该就是地形或者山丘"

## 设计哲学

### 旧设计（已废弃）

- Stage 4：复杂地形 + 6个独立悬浮障碍物
- Stage 5：复杂地形 + 8个独立悬浮障碍物 + 海流
- 使用 `obstacle_avoidance` 奖励组件

**问题**：
1. 概念混淆：地形跟踪任务中出现悬浮障碍物不符合物理直觉
2. 奖励信号冲突：`clearance`（保持离底高度）与 `obstacle_avoidance`（避开悬浮物）目标可能冲突
3. 训练困难：Stage 4-5 长期无法收敛（0% 成功率）

### 新设计（当前）

- Stage 4 (Complex)：增强地形复杂度（更多岩石、更高起伏、更大噪声）
- Stage 5 (Full)：极高地形复杂度 + 中等海流
- 移除 `obstacle_avoidance` 奖励组件

**优势**：
1. 概念清晰：AUV 适应地形特征（山丘、岩石），而非躲避人工障碍物
2. 奖励统一：`clearance` 和 `tracking` 目标一致
3. 训练稳定：地形复杂度渐进增加，符合课程学习原则

## 配置文件变更

### Stage 4: `stage4_obstacles.yaml` → `stage4_complex.yaml`

**文件重命名**：`gym_ocean/config/terrain_following/curriculum/stage4_obstacles.yaml` → `stage4_complex.yaml`

**配置变更**：

```yaml
# 旧配置 (stage4_obstacles.yaml)
terrain:
  rock_features:
    count: 30
    height_range: [4, 15]
    radius_range: [10, 30]
  noise_amplitude: 5.0

obstacles:
  count: 6
  height_range: [3, 8]
  radius_range: [3, 6]

rewards:
  - tracking
  - clearance
  - roll_stability
  - obstacle_avoidance  # ❌ 已移除
  - smoothness
  - energy

reward_weights:
  obstacle_avoidance: 0.6  # ❌ 已移除

# 新配置 (stage4_complex.yaml)
terrain:
  rock_features:
    count: 45             # 30 → 45 (+50%)
    height_range: [6, 18] # [4,15] → [6,18] (更高)
    radius_range: [12, 35] # [10,30] → [12,35] (更宽)
  noise_amplitude: 6.0    # 5.0 → 6.0 (+20%)

# 无 obstacles 块

rewards:
  - tracking
  - clearance
  - roll_stability
  - smoothness
  - energy
# 无 obstacle_avoidance

reward_weights:
  tracking: 0.6
  clearance: 0.7          # 提高 clearance 权重
```

### Stage 5: `stage5_full.yaml`

**配置变更**：

```yaml
# 旧配置
terrain:
  rock_features:
    count: 35
    height_range: [5, 18]
    radius_range: [8, 35]
  noise_amplitude: 6.0

obstacles:
  count: 8
  height_range: [4, 10]
  radius_range: [4, 8]

ocean:
  preset: calm  # 旧：无海流或轻微海流

rewards:
  - tracking
  - clearance
  - roll_stability
  - obstacle_avoidance  # ❌ 已移除
  - smoothness
  - energy

# 新配置
terrain:
  rock_features:
    count: 50             # 35 → 50 (+43%)
    height_range: [6, 20] # [5,18] → [6,20] (更高)
    radius_range: [10, 40] # [8,35] → [10,40] (更宽)
  noise_amplitude: 7.0    # 6.0 → 7.0 (+17%)

# 无 obstacles 块

ocean:
  preset: moderate        # calm → moderate (增加海流挑战)

rewards:
  - tracking
  - clearance
  - roll_stability
  - smoothness
  - energy
# 无 obstacle_avoidance

reward_weights:
  tracking: 0.6
  clearance: 0.8          # 高权重确保安全
  roll_stability: 0.5     # 海流环境下姿态稳定更重要
```

## 课程阶段总览（更新后）

| 阶段 | 配置文件 | 地形复杂度 | 岩石数量 | 岩石高度 | 噪声幅度 | 海流 | 障碍物 |
|------|----------|-----------|---------|---------|---------|------|--------|
| Stage 1 | `stage1_basic` | 低 | 0 | - | 1.0 | 无 | ❌ |
| Stage 2 | `stage2_slope` | 中低 | 0-5 | 2-8m | 2.0 | 无 | ❌ |
| Stage 3 | `stage3_rocky` | 中 | 15-25 | 3-12m | 4.0 | 无 | ❌ |
| Stage 4 | `stage4_complex` | 高 | 45 | 6-18m | 6.0 | 无 | ❌ |
| Stage 5 | `stage5_full` | 极高 | 50 | 6-20m | 7.0 | 中等 | ❌ |

## 验证结果

运行 `baselines/validate_curriculum.py` 验证所有阶段：

```
地形跟踪课程阶段验证:
======================================================================
Stage 1: stage1_basic ✓
  观测维度: (243,), 单步奖励: 0.30
  ✓ 无独立障碍物奖励
Stage 2: stage2_slope ✓
  ✓ 无独立障碍物奖励
Stage 3: stage3_rocky ✓
  ✓ 无独立障碍物奖励
Stage 4: stage4_complex ✓
  ✓ 无独立障碍物奖励
Stage 5: stage5_full ✓
  ✓ 无独立障碍物奖励

======================================================================
设计理念: 地形跟踪任务中，挑战来自地形本身（山丘、岩石）
         而不是独立的悬浮障碍物
```

## 后续工作

1. **重新训练 Stage 4**：使用新的 `stage4_complex` 配置
2. **重新训练 Stage 5**：使用更新后的 `stage5_full` 配置
3. **评估新设计**：对比旧设计（有障碍物）与新设计（纯地形）的训练效果

## 相关文件

- 配置文件：
  - `gym_ocean/config/terrain_following/curriculum/stage4_complex.yaml` (新)
  - `gym_ocean/config/terrain_following/curriculum/stage5_full.yaml` (已更新)
- 验证脚本：`baselines/validate_curriculum.py`
- 旧模型（仅供参考，使用障碍物训练）：
  - `baselines/results/terrain_following/curriculum/stage4_obstacles_ppo_*`
  - `baselines/results/terrain_following/curriculum/stage5_full_ppo_*`

## 参考讨论

此变更源于对地形跟踪任务本质的重新思考：

- **路径跟踪** (Path Following)：可以有独立障碍物，因为路径可能穿越各种环境
- **地形跟踪** (Terrain Following)：挑战来自地形本身，AUV 需要"贴着"复杂地形飞行

将独立障碍物从地形跟踪任务中移除，使任务定义更加清晰，训练目标更加统一。
