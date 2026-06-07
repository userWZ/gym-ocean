"""
Ocean current presets and factory.

Provides:
- CURRENT_PRESETS: Predefined difficulty configurations
- get_preset / interpolate_difficulty: Preset lookup/interpolation
- CurrentPreset: Factory that creates Current instances from global config
"""

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ...config import BoundsConfig

from .components.mean_current import MeanCurrentConfig
from .components.eddy_field import EddyFieldConfig, EddyConfig
from .components.turbulence import TurbulenceConfig
from .current import Current, CurrentConfig
from .generator import EddyGenerator

# ---------------------------------------------------------------------------
# Preset configurations
# ---------------------------------------------------------------------------

CURRENT_PRESETS: Dict[str, CurrentConfig] = {
    "calm": CurrentConfig(
        mean_current=MeanCurrentConfig(
            enabled=False,
            strength=0.0,
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(enabled=False),
    ),
    "moderate": CurrentConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.3,
            direction=None,
            tidal_enabled=False,
            depth_decay_rate=0.01,
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.05,
            time_scale=2.0,
        ),
    ),
    "rough": CurrentConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.6,
            direction=None,
            tidal_enabled=True,
            tidal_period=44712.0,
            tidal_amplitude=0.25,
            depth_decay_rate=0.02,
            ou_enabled=False,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=3,
            strength_range=(0.15, 0.35),
            radius_range=(150.0, 400.0),
            model="rankine",
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.12,
            time_scale=1.5,
        ),
    ),
    "rough_dynamic": CurrentConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.6,
            direction=None,
            tidal_enabled=True,
            tidal_period=44712.0,
            tidal_amplitude=0.25,
            depth_decay_rate=0.02,
            ou_enabled=True,
            ou_time_scale=300.0,
            ou_intensity=0.08,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=3,
            strength_range=(0.15, 0.35),
            radius_range=(150.0, 400.0),
            model="gaussian",
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.12,
            time_scale=1.5,
        ),
    ),
    "eddy_rich": CurrentConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.4,
            direction=None,
            tidal_enabled=False,
            depth_decay_rate=0.015,
        ),
        eddy_field=EddyFieldConfig(
            enabled=True,
            count=6,
            strength_range=(0.2, 0.45),
            radius_range=(80.0, 200.0),
            model="lamb_oseen",
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.08,
            time_scale=1.8,
        ),
    ),
    "extreme_eddy": CurrentConfig(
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
            count=10,
            strength_range=(0.25, 0.5),
            radius_range=(60.0, 150.0),
            model="lamb_oseen",
            dynamic=True,
            drift_speed=0.1,
        ),
        turbulence=TurbulenceConfig(
            enabled=True,
            intensity=0.15,
            time_scale=1.2,
        ),
    ),
}


def get_preset(
    name: str,
    overrides: Dict = None,
) -> CurrentConfig:
    """
    Get current configuration preset with optional overrides.

    Args:
        name: Preset name ("calm", "moderate", "rough", ...)
        overrides: Parameter overrides, e.g. {"mean_current": {"strength": 0.4}}

    Returns:
        CurrentConfig with applied overrides
    """
    if name not in CURRENT_PRESETS:
        valid = list(CURRENT_PRESETS.keys())
        raise ValueError(f"Unknown current preset '{name}'. Valid: {valid}")

    config = deepcopy(CURRENT_PRESETS[name])

    if overrides:
        for component_name, params in overrides.items():
            if hasattr(config, component_name):
                component = getattr(config, component_name)
                for param_name, value in params.items():
                    if hasattr(component, param_name):
                        setattr(component, param_name, value)

    return config


def interpolate_difficulty(difficulty: float) -> CurrentConfig:
    """
    Create current configuration by interpolating between presets.

    Args:
        difficulty: Difficulty level [0.0 - 1.0]
            0.0 = calm, 0.5 = moderate, 1.0 = rough

    Returns:
        CurrentConfig with interpolated parameters
    """
    difficulty = max(0.0, min(1.0, difficulty))

    if difficulty <= 0.5:
        t = difficulty * 2
        strength = t * 0.3
        turb_intensity = t * 0.05
        turb_enabled = t > 0.1
        mean_enabled = t > 0.1
    else:
        t = (difficulty - 0.5) * 2
        strength = 0.3 + t * 0.3
        turb_intensity = 0.05 + t * 0.07
        turb_enabled = True
        mean_enabled = True

    eddy_enabled = difficulty > 0.7
    eddy_count = int(round((difficulty - 0.7) * 10)) if eddy_enabled else 0

    tidal_enabled = difficulty > 0.6

    return CurrentConfig(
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
            time_scale=2.0 - difficulty * 0.5,
        ),
    )


# ---------------------------------------------------------------------------
# Factory: global config -> Current instance
# ---------------------------------------------------------------------------


class CurrentPreset:
    """
    Factory that creates Current instances from global config preset.

    Handles eddy constraint logic (depth range, obstacle avoidance).
    Used by EnvironsGenerator.
    """

    @classmethod
    def from_config(
        cls,
        config: Any,
        bounds: "BoundsConfig",
        terrain: Any,
        obstacles: List[Any] = None,
        seed: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> Current:
        """
        Create Current from global CurrentConfig.

        Args:
            config: CurrentConfig from global config (has .preset field)
            bounds: BoundsConfig with x/y/z bounds
            terrain: Terrain object (or None)
            obstacles: Obstacle list
            seed: Optional episode-derived seed. Overrides config.seed when provided.
            rng: Optional shared Generator (env 直接传 np_random)。提供时优先于 seed，
                 涡旋生成与运行期湍流共用同一条流。

        Returns:
            Current instance
        """
        if obstacles is None:
            obstacles = []

        preset_name = config.preset
        current_config = get_preset(preset_name)
        if rng is not None:
            current_rng = rng
            current_seed = None
        else:
            configured_seed = seed if seed is not None else getattr(config, "seed", None)
            current_seed = int(configured_seed) if configured_seed is not None else None
            current_rng = np.random.default_rng(current_seed)

        if not current_config.eddy_field.enabled:
            return Current(
                config=current_config,
                x_bounds=bounds.x_bounds,
                y_bounds=bounds.y_bounds,
                seed=current_seed,
                rng=rng,
            )

        if terrain is not None:
            min_seafloor_z = terrain.min_seafloor_z
            eddy_depth_range = (min_seafloor_z + 5.0, bounds.z_max - 2.0)
        else:
            eddy_depth_range = (bounds.z_min + 5.0, bounds.z_max - 2.0)

        eddy_generator = EddyGenerator()
        constrained_eddies = eddy_generator.generate_constrained(
            current_config.eddy_field,
            bounds,
            obstacles,
            eddy_depth_range,
            rng=current_rng,
        )

        new_eddy_config = EddyFieldConfig(
            enabled=bool(constrained_eddies),
            model=current_config.eddy_field.model,
            count=0,
            strength_range=current_config.eddy_field.strength_range,
            radius_range=current_config.eddy_field.radius_range,
            eddies=constrained_eddies if constrained_eddies else None,
            cutoff_factor=current_config.eddy_field.cutoff_factor,
        )

        new_config = CurrentConfig(
            mean_current=current_config.mean_current,
            eddy_field=new_eddy_config,
            turbulence=current_config.turbulence,
        )

        return Current(
            config=new_config,
            x_bounds=bounds.x_bounds,
            y_bounds=bounds.y_bounds,
            seed=current_seed,
            rng=rng,
        )
