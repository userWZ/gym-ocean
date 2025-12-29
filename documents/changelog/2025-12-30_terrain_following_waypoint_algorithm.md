# 2025-12-30 地形跟踪航点生成算法重构

## 概述

重构了地形跟踪（terrain_following）任务的航点生成算法，使用 `y_amplitude` 参数直接控制 Y 方向偏移量，产生可预测的 S 形曲线路径。

---

## 核心改动

### 1. 新参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `y_amplitude` | float | 30.0 | Y 方向最大偏移量（米）|
| `randomness` | float | 0.3 | 随机扰动系数 (0-1) |

### 2. 效果对照

| y_amplitude | 效果 |
|-------------|------|
| 0 | 直线 |
| 15-20 | 轻微 S 形 |
| 30-40 | 明显 S 形 |
| 50+ | 强烈 S 形 |

### 3. 移除的参数

- `complexity`（simple/medium/complex）
- `lateral_variation`（0-1 系数）

---

## 课程配置更新

| 阶段 | y_amplitude | randomness | max_steps | 路径长度 |
|------|-------------|------------|-----------|----------|
| stage1_basic | 15m | 0.2 | 2500 | ~150m |
| stage2_slope | 25m | 0.25 | 2800 | ~180m |
| stage3_rocky | 40m | 0.3 | 4000 | ~220m |
| stage4_obstacles | 45m | 0.3 | 4000 | ~260m |
| stage5_full | 55m | 0.35 | 5000 | ~300m |

---

## 影响的文件

- `gym_ocean/config/task_config.py` - PathConfig 参数更新
- `gym_ocean/envs/components/waypoint_generator.py` - 算法重写
- `gym_ocean/envs/components/path_generator.py` - 调用参数更新
- `gym_ocean/config/terrain_following/curriculum/*.yaml` - 所有阶段配置

---

## 算法说明

```python
# Y 坐标计算
base_y_offset = y_amplitude * np.sin(2 * np.pi * t)  # 完整正弦周期
random_y_offset = randomness * y_amplitude * np.random.uniform(-0.5, 0.5)
y = start_y + base_y_offset + random_y_offset
```

S 形曲线使用完整正弦周期（0 → 2π），确保路径：
1. 起点处方向向前
2. 中点处达到最大偏移
3. 终点处回归中心方向
