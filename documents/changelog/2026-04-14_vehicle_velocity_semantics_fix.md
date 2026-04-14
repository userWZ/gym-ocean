---
title: 观测归一化体系审查与修正
version: 1.0.0
created: 2026-04-14
updated: 2026-04-14
author: wangzihao
status: published
---

# 观测归一化体系审查与修正

## 背景

在归一化体系审查中发现，三个载具（NTNU、Remus100、TTAUV）的 `velocity` 和 `relative_velocity` 属性存在语义不一致：

1. **NTNU** 的 `velocity` 返回体轴 6D 相对速度 ν_r，但基类 `Vehicle` 约定返回 NED 世界系 3D 绝对速度。
2. **TTAUV** 的 `velocity` 同样返回体轴 6D，违反基类约定；`relative_velocity` 返回 6D（含角速度差），而其他载具均为 3D。
3. **NTNU** 的 `linear_velocity`/`relative_velocity` 注释含糊，未说明 `state[6:12]` 在 NTNU 中实际是 ν_r（相对水流速度），而非绝对速度 ν。

### 核心发现

NTNU 与 Remus100 采用了 Fossen 框架下两种**等价但不同**的状态变量选择：

| 载具 | `state[6:12]` 含义 | 动力学方程 |
|------|-------------------|-----------|
| **Remus100** | 绝对速度 ν | M·ν̇ = τ - C(ν_r)·ν_r - D(ν_r)·ν_r - g(η) + M·Dν_c |
| **NTNU** | 相对速度 ν_r | M·ν̇_r = B·u - C(ν_r)·ν_r - D(ν_r)·ν_r - G(η)（假设 ν̇_c ≈ 0） |

因此 NTNU 的 `relative_velocity` 返回 `linear_velocity`（即 `state[6:9]`）本身就是正确的——状态量天然就是 ν_r。真正的 bug 在于 `velocity` 属性未做 ν_r → NED 绝对速度的转换。

## 变更内容

### 1. TTAUV `relative_velocity` 维度修正（6D → 3D）

**文件**: `gym_ocean/vehicles/tt_auv/tt_auv.py`

- `relative_velocity` 改为只返回线速度部分 `state[6:9] - _current_velocity[:3]`，与 NTNU/Remus100 的 3D 约定对齐。
- `relative_speed` 移除冗余的 `[0:3]` 切片。

### 2. NTNU/TTAUV `velocity` 属性修正（体轴 → NED 3D）

**文件**: `gym_ocean/vehicles/ntnu/ntnu.py`, `gym_ocean/vehicles/tt_auv/tt_auv.py`

- NTNU: `step` 中新增 `self._nu_c` 保存当前洋流体轴速度；`velocity` 属性改为 `(J(η) · (ν_r + ν_c))[:3]`，返回 NED 3D 绝对速度。
- TTAUV: `velocity` 属性改为通过 `geomutils.body_to_world_velocity` 转换到 NED 3D。

### 3. Docstring 澄清 ν vs ν_r

**文件**: `gym_ocean/vehicles/ntnu/ntnu.py`, `gym_ocean/vehicles/remus100/remus100.py`, `gym_ocean/vehicles/tt_auv/tt_auv.py`

- 为 `velocity`, `linear_velocity`, `relative_velocity`, `angular_velocity` 补充中文 docstring，明确标注各载具 `state[6:12]` 的物理含义差异。
- NTNU 的 `_state` 初始化注释从 `[u, v, w, ...]` 更正为 `[u_r, v_r, w_r, ...]`。

### 4. 下游安全修正

**文件**: `gym_ocean/envs/components/auto_thrust_controller.py`

- 移除 `compute_thrust` 中对 `vehicle.velocity[0]` 的回退路径。`velocity` 现在是 NED 世界系速度，取 `[0]` 不再是体轴 surge 速度，该回退会产生语义错误。所有载具均实现了 `relative_velocity`，回退路径不会触发。

### 5. 测试更新

**文件**: `tests/unit/vehicles/test_ntnu_vehicle.py`

- `test_ntnu_initialization` 中 `velocity.shape` 断言从 `(6,)` 更新为 `(3,)`。

## 影响范围

- **观测归一化**：`normalize_vehicle_state` 使用 `vessel.relative_velocity[0:3]`，三个载具的 `relative_velocity` 语义本身是一致的（均为体轴相对水流 3D 线速度），此次修改不影响观测值。
- **状态字典 / 可视化**：`base_env._build_base_state` 和 `data_history` 中的 `velocity` 字段从错误的体轴 6D 修正为 NED 3D。
- **已训练模型**：不受影响。`relative_velocity`（训练时 agent 看到的观测）语义未变。

---

## Phase 2：洋流观测坐标系统一为 NED

### 背景

基类 `_obs_current` 使用 `self.current(state)` 返回体轴系洋流，而 waypoint_nav/depth_tracking/tidal_nav 覆盖后使用 `get_velocity(position)` 返回 NED 系洋流。两种坐标系用同一个 `normalize_current_velocity`，agent 看到的语义不同。

### 变更

- **`gym_ocean/envs/base_env.py`**：`_obs_current` 从 `self.current(state)`（体轴系 6D）改为 `self.current.get_velocity(position)`（NED 3D），并补充 docstring 说明选择 NED 的理由。
- **`gym_ocean/envs/waypoint_nav/env.py`**、**`depth_tracking/env.py`**、**`tidal_nav/env.py`**：删除冗余的 `_obs_current` 覆盖和未使用的 `normalize_current_velocity` import。

### 设计决策

选择 NED 而非体轴系的理由：
1. 体轴相对水流速度 ν_r 已包含在 vehicle_state 观测中，体轴洋流与之信息冗余
2. NED 洋流提供互补的环境信息，不随载具姿态变化，是更平稳的学习信号
3. 与 PINN 流场预测输出坐标系一致
4. 已有 3 个子环境和 tidal_nav 的奖励函数都使用 NED

---

## Phase 3：角速度归一化系数 + DVL 速度归一化对齐

### 变更

- **`gym_ocean/envs/components/observation/observation_utils.py`**：`pitch_rate_max` 和 `yaw_rate_max` 从 `1.0` 改为 `2.0`，与 `roll_rate_max` 和 Remus100 动力学裁剪上限（±2.0 rad/s）对齐，避免高角速率时观测饱和丢失信息。
- **`gym_ocean/envs/components/observation/dvl.py`**：速度归一化从一刀切的 `MAX_VELOCITY_NORM=3.0` 改为按轴引用 `NormalizationConfig`（surge=2.5, sway=0.5, heave=0.5），与 `normalize_vehicle_state` 使用相同尺度。

---

## Phase 4：代码复用修复

### 变更

- **`gym_ocean/envs/target_tracking/env.py`**：`_get_observation` 中手写的 USBL 4 维归一化（`range*2-1, azimuth/π, elevation/(π/2), quality*2-1`）替换为直接调用 `self.usbl.to_observation()`，消除与 `USBL.to_observation` 的代码重复。
- **`gym_ocean/envs/data_collection/env.py`**：手写的 `arctan2(sin,cos)` 角度包裹替换为 `ssa()` 函数调用，与其他环境风格一致。

---

---

## Phase 5：观测归一化可配置化

### 背景

原有设计中归一化逻辑硬编码在环境内部（`normalize_*` 函数 + 传感器归一化 + 任务专属 clip），`observation_space` 固定为 `Box(-1, 1)`。这导致：

1. 无法与 `VecNormalize` 等外部归一化方案配合（输入已被裁剪，running statistics 会被扭曲）
2. 归一化策略与物理建模紧耦合，难以实验不同的归一化方案
3. 不同任务的魔法数尺度分散在各 `_get_observation` 中

### 变更

**核心机制**

- **`gym_ocean/config/_core/config.py`**：`Config` 新增 `normalize_obs: bool = True` 字段。
- **`gym_ocean/envs/components/observation/observation_utils.py`**：
  - `NormalizationConfig` 新增 `enabled: bool = True` 字段及物理范围属性（`vehicle_state_low/high`, `current_velocity_low/high`, `energy_state_low/high`）
  - `normalize_vehicle_state`、`normalize_current_velocity`、`normalize_heading_errors`、`normalize_energy_state` 四个函数均检查 `norm.enabled`：
    - `True` → 原有 clip/scale 归一化到 [-1, 1]
    - `False` → 返回原始物理值
- **`gym_ocean/envs/base_env.py`**：
  - 新增 `self._norm = NormalizationConfig(enabled=config.normalize_obs)`
  - 新增 `_normalize_obs` 属性和 `_make_obs_space(dim)` 辅助方法
  - `_obs_vehicle/current/fls/dvl/energy` 全部传入 `self._norm`

**传感器**

- **DVL** (`dvl.py`)：`to_observation()` 新增 `norm` 参数，raw 模式返回原始速度 (m/s) 和原始高度 (m)
- **FLS** (`fls.py`)：`to_observation()` 和 `ranges_to_observation()` 新增 `normalize` 参数，raw 模式返回原始距离 (m)
- **USBL** (`usbl.py`)：`to_observation()` 新增 `normalize` 参数，raw 模式返回原始距离 (m)、方位角 (rad)、俯仰角 (rad)、质量 [0,1]

**全部 10 个任务环境**

- `observation_space` 构造统一改用 `self._make_obs_space(obs_dim)`：
  - `normalize_obs=True` → `Box(-1, 1)`
  - `normalize_obs=False` → `Box(-inf, inf)`（适配 VecNormalize）
- 任务专属归一化（clip/scale/魔法数）均加入 `if self._normalize_obs:` 分支，raw 模式返回原始物理量
- 涉及文件：`path_following`、`terrain_following`、`trajectory_tracking`、`depth_tracking`、`tidal_nav`、`waypoint_nav`、`hover`、`docking`、`target_tracking`、`data_collection`

### 使用方式

```python
# 默认行为（向后兼容）
config = Config.from_yaml('path_following/default')
env = PathFollowingEnv(env_config=config)
# observation_space = Box(-1, 1, (38,))

# Raw 模式（适配 VecNormalize 等外部归一化）
config = Config.from_yaml('path_following/default', normalize_obs=False)
env = PathFollowingEnv(env_config=config)
# observation_space = Box(-inf, inf, (38,))

# 搭配 SB3 VecNormalize
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
venv = DummyVecEnv([lambda: env])
venv = VecNormalize(venv, norm_obs=True, norm_reward=True)
```

---

## 验证

```bash
pytest tests/unit/   # 392 passed（3 个既存失败，与本次无关）
```

---

## Phase 6: 观测归一化完全解耦 (方案 A)

**日期**: 2026-04-14  
**动机**: Phase 5 的 `normalize_obs` 双模式仍然将归一化逻辑耦合在环境中。方案 A 彻底解耦：环境始终返回原始物理值，`observation_space` 使用精确的物理范围 `Box(low, high)`，归一化交由训练侧（`VecNormalize` / `FixedScaleWrapper`）负责。

### 架构变更

**核心理念**: 环境只负责"物理量 + 物理范围"，归一化是训练侧关注点。

#### 1. observation_utils.py → 纯值提取 + 物理范围

- 移除 `NormalizationConfig.enabled` 及所有 `normalize_*` 函数中的归一化逻辑
- 新增 `PhysicalRanges` 数据类，定义各观测量的物理极值（surge_max, roll_max 等）
- 新增 `ObsBounds(low, high)` 数据类，作为 bounds 传递的标准单元
- `build_vehicle_state` / `build_current_velocity` / `build_heading_errors` / `build_energy_state` 仅做值提取

#### 2. 传感器 (DVL/FLS/USBL)

- `to_observation()` 始终返回原始物理值（m, m/s, rad）
- 新增 `observation_bounds` 属性，返回对应的 `ObsBounds`
- 移除所有 `normalize` 参数

#### 3. base_env.py

- 移除 `self._norm`, `self._normalize_obs`, `self._make_obs_space()`
- `_obs_*` 系列方法只返回原始物理值
- 新增 `_obs_bounds_*` 系列方法，返回各部分的 `ObsBounds`
- 新增 `_common_obs_bounds()` → 按 `observe_components` 顺序拼接公共观测物理范围
- 新增 `_build_obs_space(common_bounds, task_bounds)` → 拼接为 `gym.spaces.Box`

#### 4. 10 个任务环境

- 每个环境在 `__init__` 中定义 `task_bounds: ObsBounds`（精确的任务观测物理范围）
- `observation_space = self._build_obs_space(self._common_obs_bounds(), task_bounds)`
- `_get_observation()` 统一使用 `self._build_common_observation()` + 追加任务观测
- 移除所有 `if self._normalize_obs:` 分支、`np.clip(..., -1, 1)` 和除法归一化

#### 5. Config

- 移除 `normalize_obs: bool` 字段（不再需要，环境永远原始值）

### 受影响文件

| 文件 | 变更 |
|------|------|
| `gym_ocean/envs/components/observation/observation_utils.py` | 全面重写 |
| `gym_ocean/envs/components/observation/__init__.py` | 更新导出 |
| `gym_ocean/envs/components/observation/dvl.py` | 返回原始值 + bounds |
| `gym_ocean/envs/components/observation/fls.py` | 返回原始距离 + bounds |
| `gym_ocean/envs/components/observation/usbl.py` | 返回原始值 + bounds |
| `gym_ocean/envs/base_env.py` | 移除归一化, 新增 bounds 体系 |
| `gym_ocean/config/_core/config.py` | 移除 `normalize_obs` |
| 10 个任务环境 `env.py` | 物理 bounds + 原始值观测 |
| `tests/unit/components/test_dvl.py` | 更新断言 |

### 使用方式（训练侧）

```python
# 方式 1: 使用 SB3 VecNormalize（自适应归一化）
from stable_baselines3.common.vec_env import VecNormalize, DummyVecEnv
env = DummyVecEnv([lambda: make_env()])
env = VecNormalize(env, norm_obs=True, norm_reward=True)

# 方式 2: 未来可添加 FixedScaleWrapper（方案 C）
# env = FixedScaleWrapper(env)  # 将 obs_space [low, high] → [-1, 1]
```
