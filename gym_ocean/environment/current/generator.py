"""
Eddy constraint generator for ocean current simulation.

Generates spatially constrained eddy configurations that:
1. Fit within terrain depth range
2. Avoid obstacles
3. Maintain reasonable separation between eddies

Parallels terrain/generator.py: standalone generation logic
that only depends on component configs, not the core model.
"""

from typing import Any, List, Optional, Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ...config import BoundsConfig

from .components.eddy_field import EddyFieldConfig, EddyConfig


class EddyGenerator:
    """
    Spatially constrained eddy generator.

    Produces EddyConfig instances satisfying geometric constraints
    (obstacle avoidance, minimum separation, boundary margins).
    """

    def generate_constrained(
        self,
        eddy_config: EddyFieldConfig,
        bounds: "BoundsConfig",
        obstacles: List[Any],
        depth_range: Tuple[float, float],
        obstacle_safety_distance: float = 20.0,
        min_eddy_separation_factor: float = 2.5,
        max_eddy_density: float = 0.0001,
        rng: Optional[np.random.Generator] = None,
    ) -> List[EddyConfig]:
        """Generate eddies satisfying spatial constraints."""
        if rng is None:
            rng = np.random.default_rng()

        if eddy_config.eddies is not None:
            return self.validate_fixed(
                eddy_config.eddies,
                obstacles,
                depth_range,
                obstacle_safety_distance,
            )

        x_min, x_max = bounds.x_bounds
        y_min, y_max = bounds.y_bounds
        area = (x_max - x_min) * (y_max - y_min)

        max_count = max(1, int(area * max_eddy_density))
        target_count = min(eddy_config.count, max_count)
        if target_count == 0:
            return []

        eddies = []
        obstacle_positions = [obs.position[:2] for obs in obstacles if hasattr(obs, "position")]
        x_span = x_max - x_min
        y_span = y_max - y_min

        for _ in range(target_count):
            for attempt in range(100):
                radius = rng.uniform(*eddy_config.radius_range)
                strength = rng.uniform(*eddy_config.strength_range)
                rotation = rng.choice([-1, 1])

                margin = radius * 1.5
                if (2.0 * margin) >= x_span or (2.0 * margin) >= y_span:
                    continue

                x = rng.uniform(x_min + margin, x_max - margin)
                y = rng.uniform(y_min + margin, y_max - margin)
                center = np.array([x, y])

                too_close = False
                for obs_pos in obstacle_positions:
                    if np.linalg.norm(center - obs_pos) < obstacle_safety_distance + radius:
                        too_close = True
                        break
                if too_close:
                    continue

                too_close = False
                for existing in eddies:
                    dist = np.linalg.norm(center - existing.center)
                    if dist < min_eddy_separation_factor * (radius + existing.radius):
                        too_close = True
                        break
                if too_close:
                    continue

                eddies.append(
                    EddyConfig(
                        center=center,
                        strength=strength,
                        radius=radius,
                        rotation=rotation,
                        depth_range=depth_range,
                    )
                )
                break

        return eddies

    def validate_fixed(
        self,
        eddies: List[EddyConfig],
        obstacles: List[Any],
        depth_range: Tuple[float, float],
        obstacle_safety_distance: float = 20.0,
    ) -> List[EddyConfig]:
        """Validate and adjust fixed eddy configurations."""
        validated = []
        obstacle_positions = [obs.position[:2] for obs in obstacles if hasattr(obs, "position")]

        for eddy in eddies:
            center = eddy.center

            too_close = False
            for obs_pos in obstacle_positions:
                if np.linalg.norm(center - obs_pos) < obstacle_safety_distance:
                    too_close = True
                    break
            if too_close:
                continue

            validated.append(
                EddyConfig(
                    center=eddy.center,
                    strength=eddy.strength,
                    radius=eddy.radius,
                    rotation=eddy.rotation,
                    depth_range=depth_range,
                )
            )

        return validated
