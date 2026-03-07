---
title: ForwardLookingSonar 全面迁移与旧声纳系统移除
version: 1.0.0
created: 2026-03-04
updated: 2026-03-04
author: yangwj
status: published
---

# ForwardLookingSonar 全面迁移与旧声纳系统移除

## 背景

旧的声纳系统（`SensorSystem` + `SonarFeatureExtractor`）存在以下问题：

1. **地形感知不真实**：TerrainFollowingEnv 使用 ground truth 地形数据直接采样前视剖面，真实 AUV 不具备此能力
2. **只支持球形障碍物**：`SensorSystem` 的距离计算仅考虑球体几何
3. **观测维度过高**：15×15 = 225 维原始声纳数据，大量冗余
4. **基类耦合过重**：`BaseAUVEnv` 统一管理声纳初始化/更新/读取，所有环境承担相同开销

## 变更内容

### 1. 新增 ForwardLookingSonar（FLS）

**文件**: `gym_ocean/envs/components/observation/forward_looking_sonar.py`

基于射线投射的统一前视声纳模型：

- **射线方向计算**：体坐标系下按 `(n_beams_h × n_beams_v)` 网格均匀分布
- **地形检测**：矢量化射线步进（ray marching），沿射线方向采样 `n_ray_samples` 个点，查询 `terrain.get_seafloor_z()` 判断是否穿越海床
- **障碍物检测**：解析射线-几何体求交（`obstacle.ray_intersect()`），支持球体、胶囊体、圆柱体
- **输出**：每根波束返回最近交点距离（取地形和障碍物中的较小值）
- **噪声**：可配置高斯距离噪声 `noise_std`

三种预设配置：

| 预设 | 波束数 | 水平 FOV | 垂直 FOV | 用途 |
|------|--------|----------|----------|------|
| `terrain_profile` | 18 (6×3) | 120° | [-60°, -10°] | 地形跟随（向下偏斜） |
| `obstacle_avoidance` | 24 (6×4) | 120° | [-30°, 10°] | 避障（宽水平视场） |
| `combined` | 30 (6×5) | 120° | [-60°, 10°] | 同时覆盖地形和障碍物 |

### 2. 新增障碍物几何体

**文件**: `gym_ocean/envs/components/obstacles/models.py`

- `CapsuleObstacle`：胶囊体（线段 + 半径），解析射线求交
- `CylinderObstacle`：圆柱体，解析射线求交
- 基础 `Obstacle`（球体）新增 `ray_intersect()` 方法

### 3. 地形模型矢量化

**文件**: `gym_ocean/environment/terrain/terrain.py`

`get_seafloor_z(x, y)` 支持标量和批量查询（`np.ndarray` 输入返回 `np.ndarray`），为 FLS 射线步进提供高效批量地形采样。

### 4. 全环境 FLS 集成

所有 6 个任务环境已迁移到 FLS：

| 环境 | FLS 预设 | 观测维度 | 波束数 |
|------|----------|----------|--------|
| TerrainFollowingEnv | `terrain_profile` | ~34 | 18 |
| PathFollowingEnv | `obstacle_avoidance` | ~38 | 24 |
| TrajectoryTrackingEnv | `obstacle_avoidance` | ~48 | 24 |
| HoverEnv | `obstacle_avoidance` | ~42 | 24 |
| DockingEnv | `obstacle_avoidance` | ~45 | 24 |
| DataCollectionEnv | `obstacle_avoidance` | ~48 | 24 |

FLS 由各子环境在 `__init__` 中创建、`_task_reset` 中重置、`_on_reset_complete`/`_task_step` 中扫描。

### 5. 配置系统更新

**文件**: `gym_ocean/config/_core/config.py`

- `SonarConfig` → `FLSConfig`：字段包括 `n_beams_h`, `n_beams_v`, `h_fov`, `v_fov_min`, `v_fov_max`, `max_range`, `min_range`, `noise_std`, `n_ray_samples`, `preset`
- `Config.sonar` → `Config.fls`
- `defaults.yaml` 中 `sonar:` 替换为 `fls:`

### 6. 旧系统移除

**已删除文件**：
- `gym_ocean/envs/components/observation/sensor_system.py`
- `gym_ocean/envs/components/observation/sonar_feature_extractor.py`

**已移除的函数/类**：
- `SensorSystem`、`SonarFeatureExtractor`、`SonarFeatureConfig`
- `downsample_sonar()`、`process_sonar()`
- `SonarConfig`

**BaseAUVEnv 清理**：
- 移除 `_update_sensors()` 方法
- 移除 `sensor_system` 相关的初始化、重置、更新和状态字典填充逻辑
- 移除 `_use_legacy_sonar` 类属性

### 7. 文档更新

- `documents/architecture/01_overview.md` — 目录结构和模块说明
- `documents/architecture/02_config.md` — SonarConfig → FLSConfig，YAML 示例
- `documents/architecture/04_envs.md` — 所有环境的观测表、组件列表
- `documents/navigation/02_path_following.md` — FLS 障碍物感知说明
- `documents/navigation/03_trajectory_tracking.md` — 观测表和避障部分

## 验证

全部 6 个环境通过 smoke test（`reset` + 5 步 `step`），观测维度和 FLS 波束数均正确。
