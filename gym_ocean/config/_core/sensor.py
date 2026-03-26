"""
传感器配置统一定义模块。

所有传感器的配置 dataclass 集中于此：
    - FLSConfig  : Forward-Looking Sonar 配置
    - DVLConfig  : Doppler Velocity Log 配置
    - USBLConfig : Ultra-Short Baseline 声学定位配置

每个 Config 是独立自治的 dataclass，各自管理预设（preset）和 from_dict 构造。
传感器的 **实现类** 仍位于 envs/components/observation/ 下。

使用方式:
    from gym_ocean.config import FLSConfig, DVLConfig, USBLConfig

    fls_cfg = FLSConfig.from_dict({'preset': 'obstacle_avoidance'})
    dvl_cfg = DVLConfig.navigation()
    usbl_cfg = USBLConfig.from_dict({'preset': 'low_noise'})
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, ClassVar, Dict, Optional

import numpy as np


# ---------------------------------------------------------------------------
# FLSConfig — Forward-Looking Sonar
# ---------------------------------------------------------------------------

@dataclass
class FLSConfig:
    """Forward-Looking Sonar 配置。"""

    _PRESETS: ClassVar[Dict[str, str]] = {
        'terrain_profile': 'terrain_profile',
        'obstacle_avoidance': 'obstacle_avoidance',
        'combined': 'combined',
    }

    n_beams_h: int = 5
    n_beams_v: int = 5
    h_fov: float = 120.0
    v_fov_min: float = -45.0
    v_fov_max: float = 10.0
    max_range: float = 50.0
    min_range: float = 0.5
    noise_std: float = 0.0
    n_ray_samples: int = 50

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'FLSConfig':
        """从字典构建，支持 preset 预设 + 字段覆盖。"""
        if not data:
            return cls()
        data = dict(data)
        preset = data.pop('preset', None)
        if preset and preset in cls._PRESETS:
            cfg = getattr(cls, cls._PRESETS[preset])()
        else:
            cfg = cls()
        valid = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k in valid:
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def terrain_profile(cls) -> 'FLSConfig':
        """地形跟踪预设：窄水平、宽垂直俯角。"""
        return cls(
            n_beams_h=3, n_beams_v=6,
            h_fov=60.0, v_fov_min=-50.0, v_fov_max=-5.0,
            max_range=60.0, noise_std=0.2, n_ray_samples=60,
        )

    @classmethod
    def obstacle_avoidance(cls) -> 'FLSConfig':
        """避障预设：宽水平、适中垂直。"""
        return cls(
            n_beams_h=8, n_beams_v=3,
            h_fov=120.0, v_fov_min=-30.0, v_fov_max=15.0,
            max_range=30.0, noise_std=0.15, n_ray_samples=40,
        )

    @classmethod
    def combined(cls) -> 'FLSConfig':
        """综合预设：地形 + 避障兼顾。"""
        return cls(
            n_beams_h=5, n_beams_v=5,
            h_fov=90.0, v_fov_min=-50.0, v_fov_max=10.0,
            max_range=50.0, noise_std=0.2, n_ray_samples=50,
        )

    @property
    def n_beams(self) -> int:
        return self.n_beams_h * self.n_beams_v


# ---------------------------------------------------------------------------
# DVLConfig — Doppler Velocity Log
# ---------------------------------------------------------------------------

@dataclass
class DVLConfig:
    """DVL 传感器配置。"""

    _PRESETS: ClassVar[Dict[str, str]] = {
        'no_noise': 'no_noise',
        'navigation': 'navigation',
        'high_noise': 'high_noise',
        'velocity_only': 'velocity_only',
    }

    velocity_noise_std: float = 0.02
    include_altitude: bool = True
    altitude_noise_std: float = 0.5

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'DVLConfig':
        """从字典构建，支持 preset 预设 + 字段覆盖。"""
        if not data:
            return cls()
        data = dict(data)
        preset = data.pop('preset', None)
        if preset and preset in cls._PRESETS:
            cfg = getattr(cls, cls._PRESETS[preset])()
        else:
            cfg = cls()
        valid = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k in valid:
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def no_noise(cls) -> 'DVLConfig':
        """无噪声模式（oracle / debug）。"""
        return cls(velocity_noise_std=0.0, include_altitude=True, altitude_noise_std=0.0)

    @classmethod
    def navigation(cls) -> 'DVLConfig':
        """典型导航配置：低噪声速度 + altitude。"""
        return cls(velocity_noise_std=0.02, include_altitude=True, altitude_noise_std=0.3)

    @classmethod
    def high_noise(cls) -> 'DVLConfig':
        """退化场景：高噪声。"""
        return cls(velocity_noise_std=0.1, include_altitude=True, altitude_noise_std=1.0)

    @classmethod
    def velocity_only(cls) -> 'DVLConfig':
        """仅速度测量，不含 altitude。"""
        return cls(velocity_noise_std=0.02, include_altitude=False, altitude_noise_std=0.0)


# ---------------------------------------------------------------------------
# USBLConfig — Ultra-Short Baseline 声学定位
# ---------------------------------------------------------------------------

@dataclass
class USBLConfig:
    """USBL 声学定位传感器配置。"""

    _PRESETS: ClassVar[Dict[str, str]] = {
        'no_noise': 'no_noise',
        'low_noise': 'low_noise',
        'moderate_noise': 'moderate_noise',
        'high_noise': 'high_noise',
    }

    range_alpha: float = 0.01
    range_beta: float = 0.1
    bearing_std: float = np.deg2rad(1.0)
    p_outlier: float = 0.02
    outlier_std: float = np.deg2rad(15.0)
    max_range: float = 100.0
    min_range: float = 0.3
    quality_decay: float = 0.03

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> 'USBLConfig':
        """从字典构建，支持 preset 预设 + 字段覆盖。"""
        if not data:
            return cls()
        data = dict(data)
        preset = data.pop('preset', None)
        if preset and preset in cls._PRESETS:
            cfg = getattr(cls, cls._PRESETS[preset])()
        else:
            cfg = cls()
        valid = {f.name for f in fields(cls)}
        for k, v in data.items():
            if k in valid:
                setattr(cfg, k, v)
        return cfg

    @classmethod
    def no_noise(cls) -> 'USBLConfig':
        """Oracle 模式：无噪声。"""
        return cls(range_alpha=0.0, range_beta=0.0, bearing_std=0.0, p_outlier=0.0)

    @classmethod
    def low_noise(cls) -> 'USBLConfig':
        """高质量 USBL（良好水况）。"""
        return cls(
            range_alpha=0.005, range_beta=0.05,
            bearing_std=np.deg2rad(0.5), p_outlier=0.01, outlier_std=np.deg2rad(8.0),
        )

    @classmethod
    def moderate_noise(cls) -> 'USBLConfig':
        """典型 USBL 条件（默认）。"""
        return cls()

    @classmethod
    def high_noise(cls) -> 'USBLConfig':
        """退化 USBL（多路径环境）。"""
        return cls(
            range_alpha=0.02, range_beta=0.3,
            bearing_std=np.deg2rad(3.0), p_outlier=0.05, outlier_std=np.deg2rad(20.0),
        )


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------

__all__ = [
    'FLSConfig',
    'DVLConfig',
    'USBLConfig',
]
