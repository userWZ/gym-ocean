"""
观测构建工具。

提供：
- 各组件的观测值提取函数（build_*）
- 各组件的物理范围定义（ObsBounds / ObsSegment / PhysicalRanges）

设计约定：
1. 环境只返回原始物理值，不在 env 内做归一化；
2. observation_space 使用物理上下界表达量纲，训练侧再按需接
   VecNormalize / FixedScaleWrapper；
3. BaseAUVEnv 通过 ObsSegment 将 base 观测、任务观测和传感器观测拼成
   一个扁平向量，因此这里的顺序和维度是 env 与算法之间的接口契约。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

_PI = float(np.pi)
_HALF_PI = float(np.pi / 2)


# ================================================================
#  数据结构
# ================================================================

@dataclass
class ObsBounds:
    """一段观测的物理范围。

    low/high 必须与运行时观测向量同维度；Gymnasium Box 会直接使用它们。
    """
    low: np.ndarray
    high: np.ndarray

    @property
    def dim(self) -> int:
        # 以 low 的长度作为段维度，避免调用处重复维护 observation_size。
        return len(self.low)


@dataclass
class ObsSegment:
    """一段命名观测：物理范围 + 运行时构建函数。

    BaseAUVEnv._compose_observation() 会按 segment 列表顺序调用 build()。
    name 主要用于调试和后续定位观测维度。
    """

    name: str
    bounds: ObsBounds
    build: Callable[[], np.ndarray]


def unbounded(dim: int) -> ObsBounds:
    """返回维度为 dim 的无界观测范围。

    仅用于确实难以给出保守物理范围的任务量；优先使用有限范围。
    """
    return ObsBounds(
        low=np.full(dim, -np.inf, dtype=np.float32),
        high=np.full(dim, np.inf, dtype=np.float32),
    )


def nonneg_unbounded(dim: int) -> ObsBounds:
    """返回维度为 dim 的非负无界观测范围。"""
    return ObsBounds(
        low=np.zeros(dim, dtype=np.float32),
        high=np.full(dim, np.inf, dtype=np.float32),
    )


_INF = float(np.inf)


@dataclass
class PhysicalRanges:
    """各观测量的默认观测范围常量。

    设计原则（2026-06）：
        环境只输出 raw 物理量，不做任何归一化；observation_space 的边界
        只表达"已知的硬物理界限"，其余一律 ±inf，把缩放/归一化完全交给
        训练侧（VecNormalize）。

        - 角度（欧拉角、误差角）有明确的 [-pi, pi] / [-pi/2, pi/2] 物理界，保留；
        - 严格非负的物理量（功率、能量、能效）下界为 0、上界 +inf；
        - 速度、角速度、海流等没有可靠硬上界的量，统一 ±inf，避免再出现
          "虚构有限界 + raw 实测越界" 的 bug（如历史上的 energy=10000、
          负 clearance 越界）。
    """

    roll_angle_max: float = _PI
    pitch_angle_max: float = _HALF_PI
    yaw_angle_max: float = _PI

    @property
    def vehicle_state_bounds(self) -> ObsBounds:
        """载具状态 9D 范围：体坐标速度(3)、欧拉角(3)、角速度(3)。

        速度/角速度无可靠硬界 → ±inf；欧拉角有物理界 → 保留。
        """
        high = np.array([
            _INF, _INF, _INF,                       # surge/sway/heave velocity
            self.roll_angle_max, self.pitch_angle_max, self.yaw_angle_max,
            _INF, _INF, _INF,                       # roll/pitch/yaw rate
        ], dtype=np.float32)
        low = np.array([
            -_INF, -_INF, -_INF,
            -self.roll_angle_max, -self.pitch_angle_max, -self.yaw_angle_max,
            -_INF, -_INF, -_INF,
        ], dtype=np.float32)
        return ObsBounds(low=low, high=high)

    @property
    def current_velocity_bounds(self) -> ObsBounds:
        """海流速度 3D 范围，世界/NED 坐标系：无硬界 → ±inf。"""
        return unbounded(3)

    @property
    def heading_errors_bounds(self) -> ObsBounds:
        """航向/俯仰误差 2D 范围 (rad)，经 ssa 后落在 [-pi, pi]，保留物理界。"""
        high = np.array([_PI, _PI], dtype=np.float32)
        return ObsBounds(low=-high, high=high)

    @property
    def energy_state_bounds(self) -> ObsBounds:
        """能量状态 3D 范围：瞬时功率、累计能量、能效。均严格非负 → [0, +inf)。"""
        return nonneg_unbounded(3)


DEFAULT_RANGES = PhysicalRanges()


# ================================================================
#  观测值构建函数
# ================================================================

def build_vehicle_state(vessel) -> np.ndarray:
    """载具状态 (9D)：体坐标系速度(3) + 姿态角(3) + 角速度(3)。"""
    # relative_velocity 是相对水体速度，已经扣除了洋流影响；这比绝对速度
    # 更贴近推进器控制输入和水动力状态。
    return np.array([
        vessel.relative_velocity[0],
        vessel.relative_velocity[1],
        vessel.relative_velocity[2],
        vessel.roll,
        vessel.pitch,
        vessel.heading,
        vessel.angular_velocity[0],
        vessel.angular_velocity[1],
        vessel.angular_velocity[2],
    ], dtype=np.float32)


def build_current_observation(current, vehicle_position) -> np.ndarray:
    """海流速度 (3D, NED m/s)；无海流时返回零向量。"""
    if current is not None:
        # 只取前三维速度，兼容可能返回额外诊断字段的 current 实现。
        return np.asarray(
            current.get_velocity(vehicle_position)[:3], dtype=np.float32)
    return np.zeros(3, dtype=np.float32)


def build_fls_observation(fls, sonar_ranges) -> np.ndarray:
    """FLS 前视声纳观测；无回波数据时返回最大量程。"""
    if sonar_ranges is not None:
        # FLS.to_observation 负责 dtype 和缺失值处理，这里只处理 reset 初期无扫描的情况。
        return fls.to_observation(sonar_ranges)
    return np.full(fls.n_beams, fls.config.max_range, dtype=np.float32)


def build_dvl_observation(dvl, vehicle, terrain, np_random=None) -> np.ndarray:
    """DVL 底跟踪观测。np_random 为 None 时不加噪声。"""
    # DVL 自身不持有随机状态，随机源从 env 传入以保证 seed 可复现。
    return dvl.to_observation(vehicle, terrain, np_random)


def build_heading_errors(chi_error: float, upsilon_error: float) -> np.ndarray:
    """航向误差 (2D, rad)。"""
    # 调用方负责完成 wrap/clip；这里保持轻量，仅负责向量化和 dtype。
    return np.array([chi_error, upsilon_error], dtype=np.float32)


def build_energy_state(energy_monitor) -> np.ndarray:
    """能量状态 (3D)：power(W) + energy(J) + efficiency。"""
    if energy_monitor is None:
        # 未启用能量监控时返回确定性的零向量，维度仍保持不变。
        return np.zeros(3, dtype=np.float32)
    return np.array([
        energy_monitor.get_current_power(),
        energy_monitor.get_total_energy(),
        energy_monitor.get_energy_efficiency(),
    ], dtype=np.float32)


# ================================================================
#  组件 bounds 查询
# ================================================================

def component_bounds(
    component: str,
    *,
    fls=None,
    dvl=None,
) -> Optional[ObsBounds]:
    """按组件名返回物理范围。

    静态组件（vehicle / current / energy）直接返回 DEFAULT_RANGES，
    传感器组件（fls / dvl）从传感器实例获取。
    """
    # 这里使用字符串分发，是为了和 env_config.observation.components 的 YAML
    # 表达保持一致；未知组件返回 None，由上层决定是否跳过或报错。
    if component == 'vehicle':
        return DEFAULT_RANGES.vehicle_state_bounds
    elif component == 'current':
        return DEFAULT_RANGES.current_velocity_bounds
    elif component == 'fls' and fls is not None:
        return fls.observation_bounds
    elif component == 'dvl' and dvl is not None:
        return dvl.observation_bounds
    elif component == 'energy':
        return DEFAULT_RANGES.energy_state_bounds
    return None
