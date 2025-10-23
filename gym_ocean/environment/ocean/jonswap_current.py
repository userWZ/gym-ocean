"""
JONSWAP-based ocean current model.

Physics-based current model using JONSWAP wave spectrum.
Provides spatially varying, time-dependent, depth-dependent currents.
"""

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import zoom


class JONSWAPCurrent:
    """
    JONSWAP wave spectrum-based ocean current model.
    
    This model provides:
    - Physical realism based on JONSWAP spectrum
    - Spatial variation (different currents at different positions)
    - Time variation (dynamic evolution)
    - Depth dependence (deeper = weaker)
    - Terrain coupling (optional)
    
    Key parameters:
    - alpha: Energy scale (0.005-0.02, default 0.01)
    - gamma: Peak enhancement (1-7, default 3.3)
    - f_p: Peak frequency (0.05-0.3 Hz, default 0.1)
    - h: Mean water depth (meters)
    - n_freq: Number of frequency components (5-20)
    - n_dir: Number of direction components (5-20)
    - theta0: Main wave direction (radians, 0=East)
    """
    
    def __init__(
        self,
        x_bounds: Tuple[float, float] = (0, 100),
        y_bounds: Tuple[float, float] = (0, 100),
        resolution: float = 1.5,
        current_strength: float = 1.0,
        dt: float = 0.1,
        alpha: float = 0.01,
        gamma: float = 3.3,
        f_p: float = 0.1,
        h: float = 45.0,
        n_freq: int = 10,
        n_dir: int = 10,
        theta0: float = 0.0,
        use_terrain: bool = False,
        terrain_data: Optional[np.ndarray] = None
    ):
        """
        Initialize JONSWAP current model.
        
        Args:
            x_bounds: X spatial bounds (min, max) in meters
            y_bounds: Y spatial bounds (min, max) in meters
            resolution: Grid resolution in meters
            current_strength: Strength multiplier (0=off, 1=normal, 2=strong)
            dt: Simulation timestep
            alpha: JONSWAP energy scale parameter
            gamma: JONSWAP peak enhancement factor
            f_p: Peak frequency [Hz]
            h: Mean water depth [m]
            n_freq: Number of frequency components
            n_dir: Number of direction components
            theta0: Main wave direction [rad]
            use_terrain: Whether to use terrain coupling
            terrain_data: Terrain height data (if use_terrain=True)
        """
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.resolution = resolution
        self.current_strength = current_strength
        self.dt = dt
        
        # JONSWAP parameters
        self.alpha = alpha
        self.gamma = gamma
        self.f_p = f_p
        self.h = h
        self.n_freq = n_freq
        self.n_dir = n_dir
        self.theta0 = theta0
        
        # Terrain
        self.use_terrain = use_terrain
        self.terrain_data = terrain_data
        
        # Initialize spectrum
        self._initialize_spectrum()
        
        # Simulation state
        self.time = 0.0
        self.random_phase = None  # Will be set on first use
        
        # Current field cache
        self.U_field = None
        self.V_field = None
        self.cache_time = -1
    
    def _initialize_spectrum(self) -> None:
        """Initialize JONSWAP spectrum components."""
        g = 9.81  # Gravity
        
        # Frequency and direction grids
        f = np.linspace(0.05, 3*self.f_p, self.n_freq)
        theta = np.linspace(-np.pi/2, np.pi/2, self.n_dir)
        F, Theta = np.meshgrid(f, theta, indexing='ij')
        
        # JONSWAP spectrum
        S_f = self._jonswap_spectrum(F, g)
        
        # Direction distribution  
        D_theta = self._direction_distribution(Theta)
        
        # Combined spectrum
        S_total = S_f * D_theta
        
        # Wave amplitude
        self.a = np.sqrt(2 * S_total * (f[1]-f[0]) * (theta[1]-theta[0]))
        
        # Wave parameters
        self.omega = 2 * np.pi * F
        self.k = self._solve_dispersion(self.omega, self.h)
        self.theta_grid = Theta
        
        # Precompute for efficiency
        self.a_ext = self.a[..., np.newaxis, np.newaxis]
        self.k_ext = self.k[..., np.newaxis, np.newaxis]
        self.omega_ext = self.omega[..., np.newaxis, np.newaxis]
        self.theta_ext = self.theta_grid[..., np.newaxis, np.newaxis]
        
        self.kx = self.k_ext * np.cos(self.theta_ext)
        self.ky = self.k_ext * np.sin(self.theta_ext)
    
    def _jonswap_spectrum(self, f: np.ndarray, g: float) -> np.ndarray:
        """Compute JONSWAP spectrum."""
        sigma = np.where(f <= self.f_p, 0.07, 0.09)
        f = np.clip(f, 1e-10, None)
        exponent = -((f - self.f_p)**2) / (2 * (sigma**2) * self.f_p**2)
        S = (self.alpha * g**2 / ((2*np.pi)**4 * f**5)) * \
            np.exp(-5/4 * (self.f_p/f)**4) * \
            self.gamma**np.exp(exponent)
        return S
    
    def _direction_distribution(self, theta: np.ndarray) -> np.ndarray:
        """Compute direction distribution."""
        theta_diff = theta - self.theta0
        theta_diff = (theta_diff + np.pi) % (2*np.pi) - np.pi
        mask = np.abs(theta_diff) <= np.pi/2
        D = np.zeros_like(theta)
        D[mask] = (2/np.pi) * np.cos(theta_diff[mask])**2
        return D
    
    def _solve_dispersion(
        self,
        omega: np.ndarray,
        h: float,
        g: float = 9.81,
        tol: float = 1e-6,
        max_iter: int = 100
    ) -> np.ndarray:
        """
        Solve dispersion relation: ω² = gk·tanh(kh)
        
        Args:
            omega: Angular frequency
            h: Water depth
            g: Gravity
            tol: Convergence tolerance
            max_iter: Maximum iterations
            
        Returns:
            Wave number k
        """
        k = omega**2 / g  # Initial guess
        
        for _ in range(max_iter):
            tanh_kh = np.tanh(k * h)
            f = g * k * tanh_kh - omega**2
            dfdk = g * tanh_kh + g * k * h * (1 - tanh_kh**2)
            delta = f / (dfdk + 1e-12)
            k -= delta
            if np.max(np.abs(delta)) < tol:
                break
        
        return k
    
    def reset(self) -> None:
        """Reset current model."""
        self.time = 0.0
        self.random_phase = None
        self.U_field = None
        self.V_field = None
        self.cache_time = -1
    
    def simulate_step(self) -> None:
        """Advance current simulation by one timestep."""
        self.time += self.dt
        # Clear cache to force recomputation
        self.cache_time = -1
    
    def _calculate_wave_field(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate wave height field.
        
        Returns:
            Tuple of (wave_height, phase)
        """
        # Initialize random phase on first call
        if self.random_phase is None:
            self.random_phase = np.random.rand(*self.omega.shape) * 2 * np.pi
        
        phi_ext = self.random_phase[..., np.newaxis, np.newaxis]
        
        # Create spatial grid
        Nx = int((self.x_max - self.x_min) / self.resolution)
        Ny = int((self.y_max - self.y_min) / self.resolution)
        x = np.linspace(self.x_min, self.x_max, Nx)
        y = np.linspace(self.y_min, self.y_max, Ny)
        X, Y = np.meshgrid(x, y)
        
        # Compute phase
        phase = self.kx*X + self.ky*Y - self.omega_ext*self.time + phi_ext
        
        # Compute wave elevation
        eta = np.sum(self.a_ext * np.cos(phase), axis=(0, 1))
        
        return eta, phase
    
    def _calculate_current_field(
        self,
        phase: np.ndarray,
        z: float,
        h: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate current velocity field at depth z.
        
        Args:
            phase: Wave phase field
            z: Depth (negative, e.g., -25 for 25m deep)
            h: Water depth field (scalar or array)
            
        Returns:
            Tuple of (U, V) current velocity fields
        """
        if h is None:
            h = self.h
        
        # Handle terrain (variable depth)
        if isinstance(h, np.ndarray):
            shape_x, shape_y = phase.shape[-2:]
            shape_hx, shape_hy = h.shape
            zoom_factor = (shape_x / shape_hx, shape_y / shape_hy)
            h = zoom(h, zoom_factor, order=1)
            h = h[np.newaxis, np.newaxis, ...]
        
        # Compute current from wave theory
        kh = self.k_ext * h
        coeff = self.a_ext * self.omega_ext * \
                np.cosh(self.k_ext * (-z + h)) / np.sinh(kh + 1e-12)
        
        u = np.sum(coeff * np.cos(self.theta_ext) * np.cos(phase), axis=(0, 1))
        v = np.sum(coeff * np.sin(self.theta_ext) * np.cos(phase), axis=(0, 1))
        
        # Apply strength multiplier
        u *= self.current_strength
        v *= self.current_strength
        
        return u, v
    
    def get_current_at_position(
        self,
        x: float,
        y: float,
        z: float
    ) -> Tuple[float, float]:
        """
        Get current velocity at specific position using interpolation.
        
        Args:
            x, y: Horizontal position
            z: Depth (negative)
            
        Returns:
            Tuple of (u, v) current velocities
        """
        # Update field if needed
        if self.cache_time != self.time:
            _, phase = self._calculate_wave_field()
            
            # Get terrain depth if available
            h = self._get_terrain_depth(x, y) if self.use_terrain else self.h
            
            self.U_field, self.V_field = self._calculate_current_field(phase, z, h)
            self.cache_time = self.time
        
        # Interpolate to exact position
        u, v = self._interpolate_current(x, y)
        
        return u, v
    
    def _get_terrain_depth(self, x: float, y: float) -> float:
        """Get terrain depth at position (if terrain is available)."""
        if self.terrain_data is None:
            return self.h
        
        # Map position to terrain grid
        x_grid, y_grid = self.terrain_data.shape
        x_idx = int((x_grid - 1) * np.clip(x / self.x_max, 0, 1))
        y_idx = int((y_grid - 1) * np.clip(y / self.y_max, 0, 1))
        
        return -self.terrain_data[x_idx, y_idx]
    
    def _interpolate_current(self, x: float, y: float) -> Tuple[float, float]:
        """Bilinear interpolation of current field."""
        # Constrain to bounds
        x = np.clip(x, self.x_min, self.x_max - 0.1)
        y = np.clip(y, self.y_min, self.y_max - 0.1)
        
        # Grid parameters
        Nx = int((self.x_max - self.x_min) / self.resolution)
        Ny = int((self.y_max - self.y_min) / self.resolution)
        x_grid = np.linspace(self.x_min, self.x_max, Nx)
        y_grid = np.linspace(self.y_min, self.y_max, Ny)
        
        # Find grid cell
        x_idx = np.where(x >= x_grid)[0][-1]
        y_idx = np.where(y >= y_grid)[0][-1]
        x_resid = x - x_grid[x_idx]
        y_resid = y - y_grid[y_idx]
        
        # Bilinear interpolation
        def interp_2d(field):
            f11 = field[x_idx, y_idx]
            f12 = field[x_idx+1, y_idx]
            f21 = field[x_idx, y_idx+1]
            f22 = field[x_idx+1, y_idx+1]
            
            f1 = (self.resolution - x_resid) / self.resolution * f11 + \
                 x_resid / self.resolution * f12
            f2 = (self.resolution - x_resid) / self.resolution * f21 + \
                 x_resid / self.resolution * f22
            
            return (self.resolution - y_resid) / self.resolution * f1 + \
                   y_resid / self.resolution * f2
        
        u = interp_2d(self.U_field.T)  # Transpose for correct indexing
        v = interp_2d(self.V_field.T)
        
        return u, v
    
    def get_velocity_body(self, vehicle_state: np.ndarray) -> np.ndarray:
        """
        Get current velocity in vehicle body frame.
        
        Args:
            vehicle_state: Vehicle state [x, y, z, roll, pitch, yaw, ...]
            
        Returns:
            6D current velocity [u_c, v_c, w_c, 0, 0, 0]
        """
        # Extract position
        x, y, z = vehicle_state[0:3]
        
        # Get current at this position
        u_ned, v_ned = self.get_current_at_position(x, y, z)
        vel_current_ned = np.array([u_ned, v_ned, 0.0])  # Assume no vertical current
        
        # Transform to body frame
        if len(vehicle_state) >= 6:
            from ...utils import geomutils as geom
            roll, pitch, yaw = vehicle_state[3:6]
            R_body_ned = geom.Rzyx(roll, pitch, yaw)
            vel_current_body = R_body_ned.T @ vel_current_ned
        else:
            vel_current_body = vel_current_ned
        
        return np.array([*vel_current_body, 0, 0, 0])
    
    def __call__(self, vehicle_state: np.ndarray) -> np.ndarray:
        """Get body frame current velocity."""
        return self.get_velocity_body(vehicle_state)
    
    def get_current_field(
        self,
        z: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get complete current field at depth z.
        
        Args:
            z: Depth (negative value)
            
        Returns:
            Tuple of (U, V) velocity fields
        """
        if self.cache_time != self.time:
            _, phase = self._calculate_wave_field()
            self.U_field, self.V_field = self._calculate_current_field(phase, z)
            self.cache_time = self.time
        
        return self.U_field, self.V_field
    
    def get_info(self) -> dict:
        """Get current state information."""
        info = {
            'time': self.time,
            'current_strength': self.current_strength,
            'resolution': self.resolution,
            'use_terrain': self.use_terrain,
        }
        
        if self.U_field is not None:
            info['mean_speed'] = np.mean(np.sqrt(self.U_field**2 + self.V_field**2))
            info['max_speed'] = np.max(np.sqrt(self.U_field**2 + self.V_field**2))
        
        return info

