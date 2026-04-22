"""
Vehicle models for gym-ocean.

This module provides implementations of various underwater vehicles
with their specific dynamics, kinematics, and actuator systems.

Available Models:
    - NTNU: Simplified AUV model from gym_auv (optimized for RL training) - Recommended
    - Remus100: High-fidelity Remus 100 AUV (Fossen's model)
    - BlueROV2 Heavy: Hover-capable fully actuated ROV/AUV hybrid model
"""

from typing import Union, Dict, Any

# Base class
from .vehicle import Vehicle

from .remus100 import (
    Remus100,
    Remus100Config,
    Remus100Dynamics,
    Remus100Actuators,
)

from .ntnu import (
    NTNU,
    NTNUConfig,
    NTNUDynamics,
    NTNUActuators,
)

from .tt_auv import (
    TTAUV,
    TTAUVConfig,
    TTAUVDynamics,
    TTAUVActuators,
)

from .bluerov2 import (
    BlueROV2Heavy,
    BlueROV2HeavyConfig,
    BlueROV2HeavyDynamics,
    BlueROV2HeavyActuators,
)

from .integrators import (
    Integrator,
    EulerIntegrator,
    RK4Integrator,
    RK45Integrator,
)


# Vehicle registry for easy lookup
VEHICLE_REGISTRY = {
    'ntnu': (NTNU, NTNUConfig),
    'remus100': (Remus100, Remus100Config),
    'tt_auv': (TTAUV, TTAUVConfig),
    'bluerov2': (BlueROV2Heavy, BlueROV2HeavyConfig),
}


def create_vehicle(
    vehicle_type: str = 'ntnu',
    config: Union[Dict[str, Any], None] = None,
    **kwargs
) -> Union[NTNU, Remus100, TTAUV, BlueROV2Heavy]:
    """
    Factory function to create vehicle instances.
    
    This function provides a unified interface for creating different vehicle types,
    making it easy to switch between NTNU and Remus100 models.
    
    Args:
        vehicle_type: Type of vehicle to create. Options:
            - 'ntnu': Lightweight AUV model from gym_auv (recommended for RL)
            - 'remus100': High-fidelity Remus100 model (for advanced simulation)
            - 'tt_auv': TT_OA-compatible torpedo AUV model
            - 'bluerov2': BlueROV2 Heavy fully actuated hover vehicle
        config: Configuration dictionary or None. If None, uses default config.
        **kwargs: Additional parameters to override in config
    
    Returns:
        Vehicle instance
    
    Examples:
        >>> # Create NTNU with default config
        >>> vehicle = create_vehicle('ntnu')
        
        >>> # Create NTNU with custom config
        >>> vehicle = create_vehicle('ntnu', config={'step_size': 0.05})
        
        >>> # Create NTNU with kwargs
        >>> vehicle = create_vehicle('ntnu', step_size=0.05)
        
        >>> # Create Remus100
        >>> vehicle = create_vehicle('remus100')
    
    Raises:
        ValueError: If vehicle_type is not recognized
    """
    vehicle_type = vehicle_type.lower()
    
    if vehicle_type not in VEHICLE_REGISTRY:
        available = ', '.join(VEHICLE_REGISTRY.keys())
        raise ValueError(
            f"Unknown vehicle type '{vehicle_type}'. "
            f"Available types: {available}"
        )
    
    VehicleClass, ConfigClass = VEHICLE_REGISTRY[vehicle_type]
    
    # Create config
    if config is None:
        config = {}
    
    # Merge kwargs into config
    config.update(kwargs)
    
    # Create config instance
    if config:
        vehicle_config = ConfigClass.from_dict(config)
    else:
        vehicle_config = ConfigClass()
    
    # Create and return vehicle
    return VehicleClass(vehicle_config)


def get_available_vehicles() -> list:
    """
    Get list of available vehicle types.
    
    Returns:
        List of vehicle type names
    """
    return list(VEHICLE_REGISTRY.keys())


def get_vehicle_info(vehicle_type: str = None) -> Dict[str, Any]:
    """
    Get information about vehicle types.
    
    Args:
        vehicle_type: Specific vehicle type to query, or None for all
    
    Returns:
        Dictionary with vehicle information
    """
    info = {
        'ntnu': {
            'name': 'NTNU AUV',
            'description': 'Lightweight 3D AUV model from gym_auv',
            'mass': 18.0,
            'length': 1.08,
            'max_thrust': 14.0,
            'max_speed': 2.0,
            'recommended_for': 'RL training, fast prototyping',
            'config_class': 'NTNUConfig'
        },
        'remus100': {
            'name': 'Remus100',
            'description': 'High-fidelity underwater vehicle model',
            'mass': 31.9,
            'length': 1.6,
            'max_thrust': 3.0,
            'max_speed': 2.5,
            'recommended_for': 'Advanced simulation, high-fidelity testing',
            'config_class': 'Remus100Config'
        },
        'tt_auv': {
            'name': 'TT-OA AUV',
            'description': 'AUV model adapted from TT_OA project dynamics',
            'mass': 167.0,
            'length': 2.38,
            'max_thrust': 500.0,
            'max_speed': 2.5,
            'recommended_for': 'TT_OA compatibility, alternative dynamics',
            'config_class': 'TTAUVConfig'
        },
        'bluerov2': {
            'name': 'BlueROV2 Heavy',
            'description': 'Fully actuated 8-thruster hover-capable vehicle',
            'mass': 13.0,
            'length': 0.457,
            'max_thrust': 20.0,
            'max_speed': 1.5,
            'recommended_for': 'Hover, station keeping, inspection-style tasks',
            'config_class': 'BlueROV2HeavyConfig'
        }
    }
    
    if vehicle_type is None:
        return info
    
    vehicle_type = vehicle_type.lower()
    if vehicle_type not in info:
        raise ValueError(f"Unknown vehicle type '{vehicle_type}'")
    
    return info[vehicle_type]


__all__ = [
    # Base class
    'Vehicle',
    # Remus100 (Fossen's high-fidelity model)
    'Remus100',
    'Remus100Config',
    'Remus100Dynamics',
    'Remus100Actuators',
    # NTNU (gym_auv simplified model)
    'NTNU',
    'NTNUConfig',
    'NTNUDynamics',
    'NTNUActuators',
    # TT-OA AUV model
    'TTAUV',
    'TTAUVConfig',
    'TTAUVDynamics',
    'TTAUVActuators',
    # BlueROV2 Heavy
    'BlueROV2Heavy',
    'BlueROV2HeavyConfig',
    'BlueROV2HeavyDynamics',
    'BlueROV2HeavyActuators',
    # Integrators (moved from simulation/)
    'Integrator',
    'EulerIntegrator',
    'RK4Integrator',
    'RK45Integrator',
    # Factory functions
    'create_vehicle',
    'get_available_vehicles',
    'get_vehicle_info',
    'VEHICLE_REGISTRY',
]
