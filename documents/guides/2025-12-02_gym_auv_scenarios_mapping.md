# gym_auv场景到gym_ocean配置的映射

生成时间：2025-12-02

## 概述

本文档对比gym_auv的场景系统（`scenarios.py`）和gym_ocean的实现，并提供对应的配置文件设计。

---

## 功能对比

### gym_auv的场景系统

**文件**: `gym_auv/envs/scenarios.py`

| 功能 | gym_auv | gym_ocean | 状态 |
|------|---------|-----------|------|
| **路径生成** |
| 随机路径 | `generate_random_waypoints()` | ✅ `path.type: random` | ✅ 已实现 |
| 预定义路径 | `test_waypoints` | ✅ `path.custom_waypoints` | ✅ 已实现 |
| 路径插值 | `QPMI` | ✅ `QPMI`（已实现） | ✅ 已实现 |
| **障碍物生成** |
| 路径上放置 | ✅ `config.path(l)` | ✅ `placement: on_path` | ✅ 已实现 |
| 随机分布 | ✅ `random.uniform` | ✅ `placement: random` | ✅ 已实现 |
| 重叠检测 | ✅ `check_object_overlap()` | ✅ `_check_obstacle_overlap()` | ✅ 已实现 |
| 障碍物数量控制 | ✅ `n_int/pro/adv_obstacles` | ✅ `obstacles.count` | ✅ 已实现 |
| 障碍物半径范围 | ✅ `uniform(4, 10)` | ✅ `radius_min/max` | ✅ 已实现 |
| **海流生成** |
| 无海流 | ✅ `Vmin=0, Vmax=0` | ✅ `ocean.preset: calm` | ✅ 已实现 |
| 随机海流 | ✅ `Current(...)` | ✅ `ocean.preset: rough` | ✅ 已实现 |
| **初始状态** |
| 路径起点附近 | ✅ `random around start` | ✅ `_generate_initial_state` | ✅ 已实现 |
| 对齐路径方向 | ✅ `path.get_direction_angles()` | ✅ 已支持 | ✅ 已实现 |

**结论**: gym_ocean的功能**完全覆盖**了gym_auv的场景生成需求！

---

## gym_auv场景详细分析

### 训练场景（Curriculum）

#### 1. Beginner（初学者）
```python
# gym_auv实现
- 随机路径（n_waypoints）
- 无障碍物
- 无海流
- 起点随机偏移：±5m
```

#### 2. Intermediate（中级）
```python
# gym_auv实现
- 基于beginner
- 路径中点1个障碍物
- 路径1/3到2/3段：n_int_obstacles个障碍物
- 障碍物半径：4-10m
- 重叠检测
```

#### 3. Proficient（熟练）
```python
# gym_auv实现
- 基于intermediate
- 更多障碍物：n_pro_obstacles个
- 放置在路径1/3到2/3段
- 严格重叠检测（最多1000次尝试）
```

#### 4. Advanced（高级）
```python
# gym_auv实现
- 基于proficient
- 随机分布障碍物：n_adv_obstacles个
- 位置：路径附近随机偏移±(radius+10)m
```

#### 5. Expert（专家）
```python
# gym_auv实现
- 基于advanced
- 添加随机海流：
  - Vmin=0.5, Vmax=1.0
  - 随机方向和角度
  - mu=0.2（变化率）
- penalize_control=1.0（增加控制惩罚）
```

### 测试场景

#### 1. test_path
```python
# 预定义固定路径，用于可重复测试
waypoints = [[0,0,0], [50,15,5], [80,5,-5], [120,10,0], [150,0,0]]
```

#### 2. horizontal_test
```python
# 水平障碍墙测试
- 直线路径：(0,0,0) → (50,0,0) → (100,0,0)
- 7个障碍物排成水平线，y坐标从-30到30
- 半径：5m
```

#### 3. vertical_test
```python
# 垂直障碍墙测试
- 直线路径：(0,0,0) → (50,0,0) → (100,0,0)
- 7个障碍物排成垂直线，z坐标从-30到30
- 半径：5m
```

#### 4. deadend_test
```python
# 死胡同测试（半球障碍物）
- 直线路径：(0,0,0) → (50,0,0) → (100,0,0)
- 半球形障碍物分布（10x10 = 100个）
- 半径：25m的半球
```

---

## gym_ocean配置文件设计

### 训练场景（Curriculum）

我建议重新设计curriculum文件夹，完全匹配gym_auv的5个等级：

