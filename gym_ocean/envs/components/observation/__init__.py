"""
传感器与观测构建模块。

传感器：
- FLS (ForwardLookingSonar):  前视声纳，测量前方障碍/地形距离
- DVL (DVL):                   多普勒计程仪，提供底跟踪速度
- USBL (UltraShortBaseLine):   超短基线声学定位，测量目标相对位置

观测值构建函数（环境只返回原始物理值，归一化由训练侧负责）：
- build_vehicle_state:        载具状态 → 9D (m/s, rad, rad/s)
- build_current_observation:  海流速度（处理 None 回退）→ 3D (NED m/s)
- build_fls_observation:      FLS 声纳（处理无回波回退）→ nD
- build_dvl_observation:      DVL 底跟踪 → nD
- build_heading_errors:       航向/俯仰误差 → 2D (rad)
- build_energy_state:         功率 + 能量 + 效率 → 3D (W, J, ratio)

物理范围：
- PhysicalRanges / DEFAULT_RANGES:  默认物理极值
- ObsBounds:       一段观测的 (low, high) 范围
- ObsSegment:      一段命名观测的单一来源（bounds + 运行时取值）
- unbounded / nonneg_unbounded:  量级不确定的观测段（±inf / [0, +inf]）

观测组件可通过 task_config.observe_components 配置动态组合。
"""

from .fls import FLS, FLSConfig
from .usbl import USBL, USBLConfig
from .dvl import DVL, DVLConfig
from .observation_utils import (
    ObsBounds,
    ObsSegment,
    unbounded,
    nonneg_unbounded,
    PhysicalRanges,
    DEFAULT_RANGES,
    build_vehicle_state,
    build_current_observation,
    build_fls_observation,
    build_dvl_observation,
    build_heading_errors,
    build_energy_state,
)

__all__ = [
    'FLS',
    'FLSConfig',
    'USBL',
    'USBLConfig',
    'DVL',
    'DVLConfig',
    'ObsBounds',
    'ObsSegment',
    'unbounded',
    'nonneg_unbounded',
    'PhysicalRanges',
    'DEFAULT_RANGES',
    'build_vehicle_state',
    'build_current_observation',
    'build_fls_observation',
    'build_dvl_observation',
    'build_heading_errors',
    'build_energy_state',
]
