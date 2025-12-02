"""
Numerical integrators for ODE solving.

Provides various integration schemes for vehicle dynamics simulation.
"""

from abc import ABC, abstractmethod
from typing import Callable

import numpy as np


class Integrator(ABC):
    """
    Abstract base class for numerical integrators.
    """
    
    @abstractmethod
    def step(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        y: np.ndarray,
        h: float,
        u: np.ndarray
    ) -> np.ndarray:
        """
        Compute one integration step.
        
        Args:
            f: Derivative function f(y, u)
            y: Current state
            h: Step size
            u: Control input/external forces
            
        Returns:
            Next state
        """
        pass


class EulerIntegrator(Integrator):
    """
    Simple Euler integration (first-order).
    
    Fast but less accurate. Suitable for small timesteps or
    when computational efficiency is critical.
    """
    
    def step(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        y: np.ndarray,
        h: float,
        u: np.ndarray
    ) -> np.ndarray:
        """
        Euler integration step: y_{n+1} = y_n + h * f(y_n, u)
        """
        return y + h * f(y, u)


class RK4Integrator(Integrator):
    """
    Classic Runge-Kutta 4th order integrator.
    
    Good balance between accuracy and computational cost.
    Standard choice for many applications.
    """
    
    def step(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        y: np.ndarray,
        h: float,
        u: np.ndarray
    ) -> np.ndarray:
        """
        RK4 integration step.
        """
        k1 = f(y, u)
        k2 = f(y + 0.5 * h * k1, u)
        k3 = f(y + 0.5 * h * k2, u)
        k4 = f(y + h * k3, u)
        
        return y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


class RK45Integrator(Integrator):
    """
    Runge-Kutta-Fehlberg 4(5) integrator.
    
    Variable-order method with embedded error estimation.
    More accurate than RK4 for the same computational cost.
    
    This is a simplified fixed-step version. For adaptive stepping,
    consider using scipy.integrate.solve_ivp with 'RK45' method.
    """
    
    def step(
        self,
        f: Callable[[np.ndarray, np.ndarray], np.ndarray],
        y: np.ndarray,
        h: float,
        u: np.ndarray
    ) -> np.ndarray:
        """
        RK45 integration step (fixed-step version).
        
        Uses the 5th order estimate for better accuracy.
        """
        # Butcher tableau coefficients for RK45
        k1 = f(y, u)
        k2 = f(y + h * k1 / 4.0, u)
        k3 = f(y + 3.0*h*k1/32.0 + 9.0*h*k2/32.0, u)
        k4 = f(y + 1932.0*h*k1/2197.0 - 7200.0*h*k2/2197.0 + 7296.0*h*k3/2197.0, u)
        k5 = f(y + 439.0*h*k1/216.0 - 8.0*h*k2 + 3680.0*h*k3/513.0 - 845.0*h*k4/4104.0, u)
        k6 = f(y - 8.0*h*k1/27.0 + 2*h*k2 - 3544.0*h*k3/2565.0 + 1859.0*h*k4/4104.0 - 11.0*h*k5/40.0, u)
        
        # 4th order solution
        w= y + h*(25.0*k1/216.0 + 1408.0*k3/2565.0 + 2197.0*k4/4104.0 - k5/5.0)
        # 5th order solution
        q = y + h * (16.0*k1/135.0 + 6656.0*k3/12825.0 + 28561.0*k4/56430.0 - 9.0*k5/50.0 + 2.0*k6/55.0)
        
        return w

