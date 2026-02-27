"""
Ocean environment preset configurations.

Provides predefined difficulty levels for curriculum learning:
- calm: No currents (debugging/basic training)
- moderate: Light currents with turbulence (initial robustness training)
- rough: Full environment with eddies and tidal (complete environment testing)
"""

from typing import Dict

from .ocean_config import (
    EddyFieldConfig,
    MeanCurrentConfig,
    OceanConfig,
    TurbulenceConfig,
)


OCEAN_PRESETS: Dict[str, OceanConfig] = {
    "calm": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=False,
            strength=0.0,
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(enabled=False),
    ),

    "moderate": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.3,  # ~15% of typical AUV cruise speed (2.0 m/s)
            direction=None,  # Random direction on reset
            tidal_enabled=False,
            depth_decay_rate=0.01,
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.05,  # ~2.5% of cruise speed
            time_scale=2.0,
        ),
    ),

    "rough": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.6,  # ~30% of cruise speed
            direction=None,  # Random direction
            tidal_enabled=True,
            tidal_period=44712.0,  # M2 tide (~12.42h)
            tidal_amplitude=0.25,
            depth_decay_rate=0.02,
            # OU process disabled by default in "rough"
            ou_enabled=False,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=3,
            strength_range=(0.15, 0.35),
            radius_range=(150.0, 400.0),
            model="rankine",  # Can change to "gaussian" or "lamb_oseen"
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.12,  # ~6% of cruise speed
            time_scale=1.5,
        ),
    ),
    
    # Extended preset with OU process and Gaussian eddies
    "rough_dynamic": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.6,
            direction=None,
            tidal_enabled=True,
            tidal_period=44712.0,
            tidal_amplitude=0.25,
            depth_decay_rate=0.02,
            # OU process for slow temporal variation
            ou_enabled=True,
            ou_time_scale=300.0,  # ~5 minutes correlation
            ou_intensity=0.08,     # ±0.08 m/s variation
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=3,
            strength_range=(0.15, 0.35),
            radius_range=(150.0, 400.0),
            model="gaussian",  # Gaussian vortex model
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.12,
            time_scale=1.5,
        ),
    ),

    # 涡旋密集环境 - 用于PINN-DRL论文实验
    "eddy_rich": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.4,  # 中等平均流
            direction=None,
            tidal_enabled=False,
            depth_decay_rate=0.015,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=6,  # 6个涡旋
            strength_range=(0.2, 0.45),  # 较强涡旋
            radius_range=(80.0, 200.0),  # 较小半径，更密集
            model="lamb_oseen",  # Lamb-Oseen 涡旋模型
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.08,
            time_scale=1.8,
        ),
    ),

    # 极端涡旋环境 - 用于泛化测试
    "extreme_eddy": OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.5,
            direction=None,
            tidal_enabled=True,
            tidal_period=44712.0,
            tidal_amplitude=0.2,
            depth_decay_rate=0.02,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=10,  # 10个涡旋
            strength_range=(0.25, 0.5),  # 强涡旋
            radius_range=(60.0, 150.0),  # 小半径
            model="lamb_oseen",
            dynamic=True,  # 涡旋漂移
            drift_speed=0.1,
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.15,  # 强湍流
            time_scale=1.2,
        ),
    ),
}


def get_ocean_preset(
    name: str,
    overrides: Dict = None,
) -> OceanConfig:
    """
    Get ocean configuration preset with optional overrides.

    Args:
        name: Preset name ("calm", "moderate", "rough")
        overrides: Dictionary of parameter overrides, e.g.,
            {"mean_current": {"strength": 0.4}}

    Returns:
        OceanConfig with applied overrides

    Raises:
        ValueError: If preset name is invalid
    """
    if name not in OCEAN_PRESETS:
        valid = list(OCEAN_PRESETS.keys())
        raise ValueError(f"Unknown ocean preset '{name}'. Valid: {valid}")

    # Create a copy of the preset
    preset = OCEAN_PRESETS[name]
    config = OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=preset.mean_current.enabled,
            strength=preset.mean_current.strength,
            direction=preset.mean_current.direction,
            vertical_angle=preset.mean_current.vertical_angle,
            tidal_enabled=preset.mean_current.tidal_enabled,
            tidal_period=preset.mean_current.tidal_period,
            tidal_amplitude=preset.mean_current.tidal_amplitude,
            tidal_phase=preset.mean_current.tidal_phase,
            ou_enabled=preset.mean_current.ou_enabled,
            ou_time_scale=preset.mean_current.ou_time_scale,
            ou_intensity=preset.mean_current.ou_intensity,
            depth_decay_rate=preset.mean_current.depth_decay_rate,
        ),
        eddy_field=EddyFieldConfig(
            enabled=preset.eddy_field.enabled,
            model=preset.eddy_field.model,
            count=preset.eddy_field.count,
            strength_range=preset.eddy_field.strength_range,
            radius_range=preset.eddy_field.radius_range,
            eddies=preset.eddy_field.eddies,
            dynamic=preset.eddy_field.dynamic,
            drift_speed=preset.eddy_field.drift_speed,
        ),
        turbulence=TurbulenceConfig(
            enabled=preset.turbulence.enabled,
            intensity=preset.turbulence.intensity,
            time_scale=preset.turbulence.time_scale,
            spatial_correlation_length=preset.turbulence.spatial_correlation_length,
            depth_enhancement=preset.turbulence.depth_enhancement,
            seafloor_depth=preset.turbulence.seafloor_depth,
            enhancement_height=preset.turbulence.enhancement_height,
            enhancement_factor=preset.turbulence.enhancement_factor,
        ),
        seed=preset.seed,
        dt=preset.dt,
        bounds=preset.bounds,
        domain_randomization=preset.domain_randomization,
    )

    # Apply overrides
    if overrides:
        for component_name, params in overrides.items():
            if hasattr(config, component_name):
                component = getattr(config, component_name)
                for param_name, value in params.items():
                    if hasattr(component, param_name):
                        setattr(component, param_name, value)

    return config


def interpolate_difficulty(difficulty: float) -> OceanConfig:
    """
    Create ocean configuration by interpolating between presets.

    Args:
        difficulty: Difficulty level [0.0 - 1.0]
            0.0 = calm
            0.5 = moderate
            1.0 = rough

    Returns:
        OceanConfig with interpolated parameters
    """
    difficulty = max(0.0, min(1.0, difficulty))

    if difficulty <= 0.5:
        # Interpolate between calm and moderate
        t = difficulty * 2  # 0.0 -> 0.0, 0.5 -> 1.0
        strength = t * 0.3
        turb_intensity = t * 0.05
        turb_enabled = t > 0.1
        mean_enabled = t > 0.1
    else:
        # Interpolate between moderate and rough
        t = (difficulty - 0.5) * 2  # 0.5 -> 0.0, 1.0 -> 1.0
        strength = 0.3 + t * 0.3  # 0.3 -> 0.6
        turb_intensity = 0.05 + t * 0.07  # 0.05 -> 0.12
        turb_enabled = True
        mean_enabled = True

    # Eddy field enabled only for higher difficulties
    eddy_enabled = difficulty > 0.7
    eddy_count = int(round((difficulty - 0.7) * 10)) if eddy_enabled else 0  # 0-3

    # Tidal enabled for high difficulties
    tidal_enabled = difficulty > 0.6

    return OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=mean_enabled,
            strength=strength,
            direction=None,
            tidal_enabled=tidal_enabled,
            tidal_amplitude=0.25 if tidal_enabled else 0.0,
            depth_decay_rate=0.01 + difficulty * 0.01,
        ),
        eddy_field=EddyFieldConfig(
            enabled=eddy_enabled,
            count=eddy_count,
            strength_range=(0.15, 0.35),
            radius_range=(150.0, 400.0),
        ),
        turbulence=TurbulenceConfig(
            enabled=turb_enabled,
            intensity=turb_intensity,
            time_scale=2.0 - difficulty * 0.5,  # 2.0 -> 1.5
        ),
    )
