"""
Mesoscale eddy field component.

Models ocean vortices using Rankine or Lamb-Oseen vortex models.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class EddyConfig:
    """
    Single eddy (vortex) configuration.

    Attributes:
        center: Eddy center position [x, y] in meters
        strength: Maximum tangential velocity [m/s]
        radius: Core radius [m]
        rotation: +1=counterclockwise, -1=clockwise
        depth_range: Effective depth range (z_min, z_max) in meters (negative)
    """
    center: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0]))
    strength: float = 0.25
    radius: float = 200.0
    rotation: int = 1
    depth_range: Tuple[float, float] = (-200.0, 0.0)

    def __post_init__(self):
        if not isinstance(self.center, np.ndarray):
            self.center = np.array(self.center)


@dataclass
class EddyFieldConfig:
    """
    Mesoscale eddy field configuration.

    Attributes:
        enabled: Whether eddy field is active
        model: Vortex model type ("rankine", "lamb_oseen", or "gaussian")
        count: Number of randomly generated eddies
        strength_range: Range of eddy strengths [m/s]
        radius_range: Range of eddy radii [m]
        eddies: List of fixed eddy configurations (overrides random generation)
        dynamic: Whether eddies move/evolve
        drift_speed: Eddy drift speed [m/s]
        cutoff_factor: Skip eddies beyond cutoff_factor * radius
    """
    enabled: bool = False
    model: str = "rankine"
    count: int = 0
    strength_range: Tuple[float, float] = (0.15, 0.35)
    radius_range: Tuple[float, float] = (150.0, 400.0)
    eddies: Optional[List[EddyConfig]] = None
    dynamic: bool = False
    drift_speed: float = 0.05
    cutoff_factor: float = 3.0


class EddyField:
    """
    Mesoscale eddy field using analytical vortex models.

    Supports three vortex models:

    Rankine vortex (piecewise):
        r < R:  V_θ = V_max × (r/R)     (solid body rotation)
        r ≥ R:  V_θ = V_max × (R/r)     (potential flow)

    Lamb-Oseen vortex (smooth):
        V_θ = V_max × (r/R) × [1 - exp(-r²/R²)] × (R/r)

    Gaussian vortex (exponential decay):
        u_eddy = V_max × exp(-r²/L²) × [-sin(θ), cos(θ)]
        where:
            θ = atan2(y - y_i, x - x_i)
            L = characteristic length scale (radius parameter)

    Where:
        r = distance from vortex center
        R/L = core radius / length scale
        V_max = maximum velocity
        V_θ = tangential velocity (for Rankine/Lamb-Oseen)

    Multiple eddies are superposed by vector addition of their velocities.

    Attributes:
        config: Eddy field configuration
        eddies: List of active eddy configurations
        bounds: Spatial bounds for eddy generation
        rng: Random number generator
    """

    def __init__(
        self,
        config: EddyFieldConfig,
        bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((-250, 250), (-250, 250)),
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize eddy field.

        Args:
            config: Eddy field configuration
            bounds: Spatial bounds ((x_min, x_max), (y_min, y_max))
            rng: Random number generator (creates new if None)
        """
        self.config = config
        self.bounds = bounds
        self.rng = rng if rng is not None else np.random.default_rng()

        # Active eddies
        self._eddies: List[EddyConfig] = []

        # Initialize
        self.reset()

    def reset(self, seed: Optional[int] = None) -> None:
        """
        Reset eddy field.

        Generates new eddies if using random generation.

        Args:
            seed: Optional random seed
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if not self.config.enabled:
            self._eddies = []
            return

        # Use fixed eddies if specified
        if self.config.eddies is not None:
            self._eddies = list(self.config.eddies)
            return

        # Generate random eddies
        self._eddies = self._generate_random_eddies()

    def _generate_random_eddies(self) -> List[EddyConfig]:
        """
        Generate random eddy configurations.

        Eddies are placed with minimum separation to avoid overlap.

        Returns:
            List of generated eddy configurations
        """
        if self.config.count == 0:
            return []

        eddies = []
        (x_min, x_max), (y_min, y_max) = self.bounds
        max_radius = self.config.radius_range[1]

        # Margin from boundaries
        margin = max_radius * 1.5

        for _ in range(self.config.count):
            # Try to place eddy with separation from others
            for attempt in range(50):  # Max attempts
                # Random parameters
                radius = self.rng.uniform(*self.config.radius_range)
                strength = self.rng.uniform(*self.config.strength_range)
                rotation = self.rng.choice([-1, 1])

                # Random position with margin (safeguard against small bounds)
                margin_x = min(margin, max(0.0, (x_max - x_min) / 2.0))
                margin_y = min(margin, max(0.0, (y_max - y_min) / 2.0))
                
                x = self.rng.uniform(x_min + margin_x, x_max - margin_x) if x_max > x_min else x_min
                y = self.rng.uniform(y_min + margin_y, y_max - margin_y) if y_max > y_min else y_min
                center = np.array([x, y])

                # Check separation from existing eddies
                min_separation = radius + max_radius
                valid = True
                for existing in eddies:
                    dist = np.linalg.norm(center - existing.center)
                    if dist < min_separation:
                        valid = False
                        break

                if valid:
                    eddy = EddyConfig(
                        center=center,
                        strength=strength,
                        radius=radius,
                        rotation=rotation,
                        depth_range=(-200.0, 0.0),  # Default depth range
                    )
                    eddies.append(eddy)
                    break

        return eddies

    def get_velocity(
        self,
        position: np.ndarray,
        time: float,
    ) -> np.ndarray:
        """
        Get eddy field velocity at given position and time.

        Superimposes contributions from all eddies.

        Args:
            position: Position [x, y, z] in NED frame (m)
            time: Current simulation time (s) - used for dynamic eddies

        Returns:
            Eddy velocity [u, v, w] in NED frame (m/s)
        """
        if not self.config.enabled or not self._eddies:
            return np.zeros(3)

        total_velocity = np.zeros(3)
        pos_2d = position[:2]  # x, y
        depth = position[2]
        cutoff_factor = self.config.cutoff_factor

        for eddy in self._eddies:
            # Check depth range
            z_min, z_max = eddy.depth_range
            if not (z_min <= depth <= z_max):
                continue

            # Cutoff optimization: skip if too far from eddy center
            r_vec = pos_2d - eddy.center
            r = np.linalg.norm(r_vec)
            if r > cutoff_factor * eddy.radius:
                continue

            # Compute velocity from this eddy
            velocity = self._compute_eddy_velocity_fast(r_vec, r, eddy)

            # Depth attenuation near boundaries of depth range
            depth_factor = self._compute_depth_factor(depth, eddy.depth_range)
            velocity = velocity * depth_factor

            total_velocity[:2] += velocity

        return total_velocity

    def get_velocity_batch(
        self,
        positions: np.ndarray,
        time: float,
    ) -> np.ndarray:
        """
        Get eddy field velocity at multiple positions (vectorized).

        Args:
            positions: Positions array of shape (N, 3) with [x, y, z] in NED frame
            time: Current simulation time (s)

        Returns:
            Velocities array of shape (N, 3) with [u, v, w] in NED frame
        """
        n_points = positions.shape[0]
        velocities = np.zeros((n_points, 3))

        if not self.config.enabled or not self._eddies:
            return velocities

        cutoff_factor = self.config.cutoff_factor
        pos_2d = positions[:, :2]  # (N, 2)
        depths = positions[:, 2]   # (N,)

        for eddy in self._eddies:
            z_min, z_max = eddy.depth_range

            # Depth mask
            depth_mask = (depths >= z_min) & (depths <= z_max)
            if not np.any(depth_mask):
                continue

            # Vector from eddy center to positions
            dx = pos_2d[:, 0] - eddy.center[0]
            dy = pos_2d[:, 1] - eddy.center[1]
            r = np.sqrt(dx**2 + dy**2)

            # Combined mask: depth OK and within cutoff
            mask = depth_mask & (r <= cutoff_factor * eddy.radius)
            if not np.any(mask):
                continue

            # Compute depth factors for valid points
            depth_factors = np.zeros(n_points)
            for i in np.where(mask)[0]:
                depth_factors[i] = self._compute_depth_factor(depths[i], eddy.depth_range)

            # Avoid division by zero
            r_safe = np.where(r < 1e-6, 1e-6, r)

            if self.config.model == "gaussian":
                L = eddy.radius
                decay = np.exp(-(r / L) ** 2)
                theta = np.arctan2(dy, dx)
                u_eddy = eddy.strength * decay * (-np.sin(theta)) * eddy.rotation
                v_eddy = eddy.strength * decay * np.cos(theta) * eddy.rotation
            else:
                r_hat_x = dx / r_safe
                r_hat_y = dy / r_safe
                theta_hat_x = -r_hat_y * eddy.rotation
                theta_hat_y = r_hat_x * eddy.rotation

                if self.config.model == "lamb_oseen":
                    normalization = 1.0 / 0.63
                    r_norm = r / eddy.radius
                    factor = np.where(r < 1e-6, 0.0, (1.0 - np.exp(-r_norm**2)) / r_norm)
                    v_theta = eddy.strength * factor * normalization
                else:
                    v_theta = np.where(
                        r < eddy.radius,
                        eddy.strength * (r / eddy.radius),
                        eddy.strength * (eddy.radius / r_safe)
                    )

                u_eddy = v_theta * theta_hat_x
                v_eddy = v_theta * theta_hat_y

            # Apply mask and depth factor
            velocities[:, 0] += np.where(mask, u_eddy * depth_factors, 0.0)
            velocities[:, 1] += np.where(mask, v_eddy * depth_factors, 0.0)

        return velocities

    def _compute_eddy_velocity(
        self,
        position: np.ndarray,
        eddy: EddyConfig,
    ) -> np.ndarray:
        """
        Compute velocity contribution from a single eddy.

        Args:
            position: 2D position [x, y]
            eddy: Eddy configuration

        Returns:
            2D velocity [u, v]
        """
        # Vector from eddy center to position
        r_vec = position - eddy.center
        r = np.linalg.norm(r_vec)
        return self._compute_eddy_velocity_fast(r_vec, r, eddy)

    def _compute_eddy_velocity_fast(
        self,
        r_vec: np.ndarray,
        r: float,
        eddy: EddyConfig,
    ) -> np.ndarray:
        """
        Compute velocity contribution from a single eddy (fast version).

        Avoids redundant distance computation when r_vec and r are pre-computed.

        Args:
            r_vec: Vector from eddy center to position [x-x_c, y-y_c]
            r: Distance from eddy center (pre-computed)
            eddy: Eddy configuration

        Returns:
            2D velocity [u, v]
        """
        # Avoid singularity at center
        if r < 1e-6:
            return np.zeros(2)

        # Gaussian vortex uses different formulation
        if self.config.model == "gaussian":
            return self._gaussian_velocity(r_vec, r, eddy)

        # For Rankine and Lamb-Oseen, use tangential velocity formulation
        # Unit radial vector
        r_hat = r_vec / r

        # Tangential unit vector (perpendicular to radial, direction based on rotation)
        # rotation = +1: counterclockwise, rotation = -1: clockwise
        theta_hat = eddy.rotation * np.array([-r_hat[1], r_hat[0]])

        # Compute tangential velocity magnitude based on model
        if self.config.model == "rankine":
            v_theta = self._rankine_velocity(r, eddy.radius, eddy.strength)
        elif self.config.model == "lamb_oseen":
            v_theta = self._lamb_oseen_velocity(r, eddy.radius, eddy.strength)
        else:
            v_theta = self._rankine_velocity(r, eddy.radius, eddy.strength)

        return v_theta * theta_hat

    def _rankine_velocity(
        self,
        r: float,
        R: float,
        V_max: float,
    ) -> float:
        """
        Compute Rankine vortex tangential velocity.

        Args:
            r: Distance from center
            R: Core radius
            V_max: Maximum tangential velocity (at r=R)

        Returns:
            Tangential velocity magnitude
        """
        if r < R:
            # Solid body rotation region
            return V_max * (r / R)
        else:
            # Potential flow region
            return V_max * (R / r)

    def _lamb_oseen_velocity(
        self,
        r: float,
        R: float,
        V_max: float,
    ) -> float:
        """
        Compute Lamb-Oseen vortex tangential velocity.

        The Lamb-Oseen vortex has a smooth velocity profile that
        accounts for viscous diffusion.

        Args:
            r: Distance from center
            R: Core radius
            V_max: Maximum tangential velocity (approximately at r≈1.12R)

        Returns:
            Tangential velocity magnitude
        """
        # Lamb-Oseen: V_θ = (Γ/2πr) × [1 - exp(-r²/R²)]
        # Normalized so that max velocity ≈ V_max
        # The peak occurs at r ≈ 1.12R where the coefficient is ≈ 0.63
        normalization = 1.0 / 0.63  # Approximate normalization

        if r < 1e-6:
            return 0.0

        factor = (1.0 - np.exp(-(r / R) ** 2)) / (r / R)
        return V_max * factor * normalization

    def _gaussian_velocity(
        self,
        r_vec: np.ndarray,
        r: float,
        eddy: EddyConfig,
    ) -> np.ndarray:
        """
        Compute Gaussian vortex velocity.

        Physical model:
            u_eddy = V_max × exp(-r²/L²) × [-sin(θ), cos(θ)]
        
        Where θ = atan2(y - y_i, x - x_i) is the angle from eddy center.
        This creates a rotating flow field with Gaussian decay.

        Args:
            r_vec: Vector from eddy center to position [x-x_i, y-y_i]
            r: Distance from center
            eddy: Eddy configuration

        Returns:
            2D velocity [u, v]
        """
        L = eddy.radius  # Length scale
        V_max = eddy.strength
        
        # Gaussian decay factor
        decay = np.exp(-(r / L) ** 2)
        
        # Angle from eddy center
        theta = np.arctan2(r_vec[1], r_vec[0])
        
        # Velocity components (rotation direction applied)
        # rotation = +1: counterclockwise, rotation = -1: clockwise
        u = V_max * decay * (-np.sin(theta)) * eddy.rotation
        v = V_max * decay * np.cos(theta) * eddy.rotation
        
        return np.array([u, v])

    def _compute_depth_factor(
        self,
        depth: float,
        depth_range: Tuple[float, float],
    ) -> float:
        """
        Compute depth attenuation factor.

        Smoothly attenuates velocity near depth range boundaries.

        Args:
            depth: Current depth (negative value)
            depth_range: (z_min, z_max) depth range

        Returns:
            Attenuation factor [0, 1]
        """
        z_min, z_max = depth_range
        range_size = z_max - z_min
        transition = 0.1 * range_size  # 10% transition zone

        if depth < z_min + transition:
            return (depth - z_min) / transition
        elif depth > z_max - transition:
            return (z_max - depth) / transition
        else:
            return 1.0

    @property
    def eddies(self) -> List[EddyConfig]:
        """List of active eddies."""
        return self._eddies

    def get_info(self) -> dict:
        """
        Get current state information.

        Returns:
            Dictionary with current state
        """
        eddy_info = []
        for i, eddy in enumerate(self._eddies):
            eddy_info.append({
                'index': i,
                'center': eddy.center.tolist(),
                'strength': eddy.strength,
                'radius': eddy.radius,
                'rotation': 'ccw' if eddy.rotation > 0 else 'cw',
                'depth_range': eddy.depth_range,
            })

        return {
            'enabled': self.config.enabled,
            'model': self.config.model,
            'count': len(self._eddies),
            'eddies': eddy_info,
        }

    def get_field(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        resolution: float = 50.0,
        depth: float = -25.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Get velocity field for visualization (vectorized implementation).

        Args:
            x_range: (x_min, x_max) range
            y_range: (y_min, y_max) range
            resolution: Grid spacing
            depth: Depth for field computation

        Returns:
            Tuple of (X, Y, U, V) meshgrid arrays
        """
        x = np.arange(x_range[0], x_range[1], resolution)
        y = np.arange(y_range[0], y_range[1], resolution)
        X, Y = np.meshgrid(x, y)

        U = np.zeros_like(X)
        V = np.zeros_like(Y)

        if not self.config.enabled or not self._eddies:
            return X, Y, U, V

        cutoff_factor = self.config.cutoff_factor

        # Vectorized computation for each eddy
        for eddy in self._eddies:
            # Check depth range
            z_min, z_max = eddy.depth_range
            if not (z_min <= depth <= z_max):
                continue

            # Depth attenuation factor
            depth_factor = self._compute_depth_factor(depth, eddy.depth_range)

            # Vector from eddy center to all grid points
            dx = X - eddy.center[0]
            dy = Y - eddy.center[1]
            r = np.sqrt(dx**2 + dy**2)

            # Cutoff mask
            mask = r <= cutoff_factor * eddy.radius

            # Avoid division by zero
            r_safe = np.where(r < 1e-6, 1e-6, r)

            if self.config.model == "gaussian":
                # Gaussian vortex: u = V_max * exp(-r²/L²) * [-sin(θ), cos(θ)]
                L = eddy.radius
                decay = np.exp(-(r / L) ** 2)
                theta = np.arctan2(dy, dx)
                u_eddy = eddy.strength * decay * (-np.sin(theta)) * eddy.rotation
                v_eddy = eddy.strength * decay * np.cos(theta) * eddy.rotation
            else:
                # Rankine or Lamb-Oseen: tangential velocity
                r_hat_x = dx / r_safe
                r_hat_y = dy / r_safe
                theta_hat_x = -r_hat_y * eddy.rotation
                theta_hat_y = r_hat_x * eddy.rotation

                if self.config.model == "lamb_oseen":
                    # Lamb-Oseen velocity magnitude
                    normalization = 1.0 / 0.63
                    r_norm = r / eddy.radius
                    factor = np.where(
                        r < 1e-6,
                        0.0,
                        (1.0 - np.exp(-r_norm**2)) / r_norm
                    )
                    v_theta = eddy.strength * factor * normalization
                else:
                    # Rankine velocity magnitude
                    v_theta = np.where(
                        r < eddy.radius,
                        eddy.strength * (r / eddy.radius),
                        eddy.strength * (eddy.radius / r_safe)
                    )

                u_eddy = v_theta * theta_hat_x
                v_eddy = v_theta * theta_hat_y

            # Apply mask and depth factor
            U += np.where(mask, u_eddy * depth_factor, 0.0)
            V += np.where(mask, v_eddy * depth_factor, 0.0)

        return X, Y, U, V
