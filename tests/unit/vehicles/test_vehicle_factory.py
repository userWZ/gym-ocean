"""
Unit tests for vehicle factory function.
"""

import pytest
import numpy as np

from gym_ocean.vehicles import (
    create_vehicle,
    get_available_vehicles,
    get_vehicle_info,
    NTNU,
    Remus100,
    BlueROV2Heavy,
)


def test_create_ntnu_default():
    """Test creating NTNU with default config."""
    vehicle = create_vehicle('ntnu')
    
    assert isinstance(vehicle, NTNU)
    assert vehicle.mass == 18.0
    assert vehicle.length == 1.08


def test_create_remus100_default():
    """Test creating Remus100 with default config."""
    vehicle = create_vehicle('remus100')
    
    assert isinstance(vehicle, Remus100)
    # Remus100 has different property access
    assert vehicle.state.shape == (12,)


def test_create_with_config_dict():
    """Test creating vehicle with config dictionary."""
    config = {'step_size': 0.05}
    vehicle = create_vehicle('ntnu', config=config)
    
    assert vehicle.config.step_size == 0.05


def test_create_bluerov2_default():
    """Test creating BlueROV2 Heavy with default config."""
    vehicle = create_vehicle('bluerov2')

    assert isinstance(vehicle, BlueROV2Heavy)
    assert vehicle.state.shape == (12,)
    assert vehicle.action_spec['dim'] == 8


def test_create_with_kwargs():
    """Test creating vehicle with kwargs."""
    vehicle = create_vehicle('ntnu', step_size=0.02)
    
    assert vehicle.config.step_size == 0.02


def test_create_invalid_type():
    """Test creating vehicle with invalid type."""
    with pytest.raises(ValueError, match="Unknown vehicle type"):
        create_vehicle('invalid_vehicle')


def test_get_available_vehicles():
    """Test getting list of available vehicles."""
    vehicles = get_available_vehicles()
    
    assert isinstance(vehicles, list)
    assert 'ntnu' in vehicles
    assert 'remus100' in vehicles
    assert 'bluerov2' in vehicles


def test_get_vehicle_info_all():
    """Test getting info for all vehicles."""
    info = get_vehicle_info()
    
    assert isinstance(info, dict)
    assert 'ntnu' in info
    assert 'remus100' in info
    assert 'bluerov2' in info
    assert 'mass' in info['ntnu']


def test_get_vehicle_info_specific():
    """Test getting info for specific vehicle."""
    info = get_vehicle_info('ntnu')
    
    assert isinstance(info, dict)
    assert info['mass'] == 18.0
    assert info['length'] == 1.08


def test_get_vehicle_info_invalid():
    """Test getting info for invalid vehicle."""
    with pytest.raises(ValueError):
        get_vehicle_info('invalid')


def test_case_insensitive():
    """Test that vehicle type is case-insensitive."""
    vehicle1 = create_vehicle('NTNU')
    vehicle2 = create_vehicle('Ntnu')
    vehicle3 = create_vehicle('ntnu')
    
    assert isinstance(vehicle1, NTNU)
    assert isinstance(vehicle2, NTNU)
    assert isinstance(vehicle3, NTNU)


def test_vehicle_functionality():
    """Test that created vehicles work correctly."""
    # Test NTNU
    ntnu = create_vehicle('ntnu')
    ntnu.reset()
    action = np.array([0.5, 0.1, -0.1])
    state = ntnu.step(action, dt=0.1)
    assert state.shape == (12,)
    
    # Test Remus100
    remus = create_vehicle('remus100')
    remus.reset()
    state = remus.step(action, dt=0.1)
    assert state.shape == (12,)

    # Test BlueROV2 Heavy
    bluerov2 = create_vehicle('bluerov2')
    bluerov2.reset()
    state = bluerov2.step(np.zeros(8), dt=0.1)
    assert state.shape == (12,)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
