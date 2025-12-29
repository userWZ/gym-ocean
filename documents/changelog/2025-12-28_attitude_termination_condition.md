# 姿态角度终止条件

**日期**: 2025-12-28  
**类型**: 功能增强 / 代码简化

## 背景

在 AUV 动力学模型中，当 pitch 角接近 ±90° 时会触发**万向锁（Gimbal Lock）**奇异性问题：
- 旋转变换矩阵 T 中包含 `1/cos(theta)` 项
- `cos(90°) = 0` 导致除零，产生 NaN/Inf
- 这些异常值会传播到可视化层，导致 matplotlib 警告

## 解决方案

### 1. 环境层：添加姿态终止条件

在 `BaseAUVEnv._check_base_truncation()` 中添加姿态检查：

```python
def _check_base_truncation(self) -> bool:
    # ... 步数和奖励检查 ...
    
    # 姿态超限检查（防止万向锁奇异性）
    max_roll = 1.05   # ~60°
    max_pitch = 1.22  # ~70°
    if roll > max_roll or pitch > max_pitch:
        return True
```

**默认阈值**：
| 角度 | 限制 | 说明 |
|------|------|------|
| roll | 60° (1.05 rad) | 翻滚过大 |
| pitch | 70° (1.22 rad) | 接近垂直时触发保护 |

**配置方式**（可选）：
```yaml
extra:
  max_roll: 1.2
  max_pitch: 1.3
```

### 2. 可视化层：简化防御性代码

简化 `matplotlib_renderer.py` 中的 `transform_model()` 函数：

| 修改前 | 修改后 |
|--------|--------|
| 50 行 | 31 行 |
| 多重 clip/errstate | 仅保留 `nan_to_num` |

## 修改文件

| 文件 | 修改内容 |
|------|---------|
| `envs/base_env.py` | `_check_base_truncation()` 添加姿态检查 |
| `envs/path_following/env.py` | `_is_truncated()` 调用 `_check_base_truncation()` |
| `envs/terrain_following/env.py` | `_is_truncated()` 调用 `_check_base_truncation()` |
| `visualization/renderers/matplotlib_renderer.py` | 简化 `transform_model()` |

## 影响范围

所有 6 个任务环境自动获得姿态终止条件：
- ✅ PathFollowingEnv
- ✅ TerrainFollowingEnv
- ✅ TrajectoryTrackingEnv
- ✅ DockingEnv
- ✅ HoverEnv
- ✅ DataCollectionEnv

## 测试验证

```python
env.vehicle._state[4] = 1.3  # pitch = 74.5°
assert env._check_base_truncation() == True

env.vehicle._state[4] = 0.2  # pitch = 11.5°
assert env._check_base_truncation() == False
```
