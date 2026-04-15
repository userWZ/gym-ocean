"""
Vehicle abstraction interface.

Defines the common interface for different underwater vehicles (AUV, USV, etc.).

Standard State Representation (12D):
    state = [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
    
    Where:
        [0:3]  position [x, y, z] in NED frame (m)
        [3:6]  attitude [φ, θ, ψ] (roll, pitch, yaw) in radians
        [6:9]  linear velocity [u, v, w] in body frame (m/s)
        [9:12] angular velocity [p, q, r] in body frame (rad/s)
    
    Sub-vectors:
        eta (η) = state[0:6] = position + attitude
        nu (ν) = state[6:12] = linear_velocity + angular_velocity
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import numpy as np


class Vehicle(ABC):
    """
    Abstract base class for underwater vehicles.
    
    This interface defines the common operations and properties that all
    vehicle models must implement, regardless of their specific dynamics.
    
    Key responsibilities:
    - State representation and management
    - Actuator control interface
    - Physical properties (mass, dimensions, etc.)
    - Sensor mounting positions
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        initial_state: Optional[np.ndarray] = None
    ):
        """
        Initialize the vehicle.
        
        Args:
            config: Vehicle configuration dictionary
            initial_state: Initial state vector (optional)
        """
        self.config = config
        self._state = initial_state if initial_state is not None else self.get_default_state()
        
    @abstractmethod
    def get_default_state(self) -> np.ndarray:
        """
        Get the default initial state.
        
        Returns:
            Default state vector
        """
        pass
    
    @abstractmethod
    def reset(self, state: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Reset vehicle to initial state.

        Standard 12D state vector: [x, y, z, φ, θ, ψ, u, v, w, p, q, r]
        
        Args:
            state: 12D initial state vector. If None, use config defaults.
            
        Returns:
            12D state vector
        """
        pass
    
    @abstractmethod
    def step(
        self,
        action: np.ndarray,
        dt: float,
        external_forces: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Update vehicle state for one timestep.
        
        Args:
            action: Control input (actuator commands)
            dt: Timestep duration
            external_forces: External forces/moments (e.g., currents, waves)
            
        Returns:
            Updated state vector
        """
        pass
    
    @property
    def state(self) -> np.ndarray:
        """Get current vehicle state vector."""
        return self._state
    
    @state.setter
    def state(self, value: np.ndarray) -> None:
        """Set vehicle state vector."""
        self._state = value
    
    @property
    @abstractmethod
    def position(self) -> np.ndarray:
        """
        Get vehicle position in world frame.
        
        Returns:
            3D position vector [x, y, z] in NED coordinates
        """
        pass
    
    @property
    @abstractmethod
    def velocity(self) -> np.ndarray:
        """
        Get vehicle velocity in world frame.
        
        Returns:
            3D velocity vector [vx, vy, vz] in NED coordinates
        """
        pass
    
    @property
    @abstractmethod
    def attitude(self) -> np.ndarray:
        """
        Get vehicle attitude (Euler angles).
        
        Returns:
            3D attitude vector [roll, pitch, yaw] in radians
        """
        pass
    
    @property
    @abstractmethod
    def angular_velocity(self) -> np.ndarray:
        """
        Get vehicle angular velocity in body frame.
        
        Returns:
            3D angular velocity vector [p, q, r] in rad/s
        """
        pass
    
    @abstractmethod
    def get_transform_matrix(self) -> np.ndarray:
        """
        Get transformation matrix from body to world frame.
        
        Returns:
            3x3 rotation matrix
        """
        pass
    
    @property
    def action_spec(self) -> Dict[str, Any]:
        """返回动作空间元数据，供环境动态构建 action_space。

        子类必须覆盖此属性以描述自身执行器配置。

        Returns:
            dict 包含以下键：
            - dim (int): 总动作维度
            - low (np.ndarray): 各通道下界
            - high (np.ndarray): 各通道上界
            - channels (List[str]): 通道语义名
            - auto_channels (List[int]): AUTO 模式下由控制器自动管理的通道索引
        """
        raise NotImplementedError(
            f"{type(self).__name__} 必须实现 action_spec 属性"
        )

    @abstractmethod
    def validate_action(self, action: np.ndarray) -> np.ndarray:
        """
        Validate and clip action to physical limits.
        
        Args:
            action: Desired action
            
        Returns:
            Valid action within physical constraints
        """
        pass
    
    def get_state_dict(self) -> Dict[str, np.ndarray]:
        """
        Get vehicle state as a dictionary.
        
        Returns:
            Dictionary with named state components
        """
        return {
            'position': self.position,
            'velocity': self.velocity,
            'attitude': self.attitude,
            'angular_velocity': self.angular_velocity,
            'full_state': self.state,
        }

