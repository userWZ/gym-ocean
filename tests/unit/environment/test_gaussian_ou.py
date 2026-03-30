"""
Tests for Gaussian eddy model and OU process in mean current.
"""

import pytest
import numpy as np
from gym_ocean.environment.current import (
    Current,
    CurrentConfig,
    MeanCurrentConfig,
    EddyFieldConfig,
    EddyConfig,
    TurbulenceConfig,
)


class TestGaussianEddy:
    """Test Gaussian vortex model."""

    def test_gaussian_eddy_creation(self):
        """Test creating ocean with Gaussian eddy."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(enabled=False),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model="gaussian",
                eddies=[
                    EddyConfig(
                        center=np.array([500.0, 500.0]),
                        strength=0.3,
                        radius=200.0,
                        rotation=1,
                        depth_range=(-100.0, 0.0),
                    )
                ],
            ),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        assert len(ocean.eddy_field.eddies) == 1
        assert ocean.config.eddy_field.model == "gaussian"

    def test_gaussian_eddy_velocity_at_center(self):
        """Test that velocity at eddy center is zero."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(enabled=False),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model="gaussian",
                eddies=[
                    EddyConfig(
                        center=np.array([500.0, 500.0]),
                        strength=0.3,
                        radius=200.0,
                        rotation=1,
                    )
                ],
            ),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset()
        
        # At eddy center, velocity should be near zero
        pos_center = np.array([500.0, 500.0, -25.0])
        vel_center = ocean.get_velocity(pos_center, 0.0)
        
        assert np.linalg.norm(vel_center) < 1e-5

    def test_gaussian_eddy_decay(self):
        """Test that Gaussian eddy velocity decays with distance."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(enabled=False),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model="gaussian",
                eddies=[
                    EddyConfig(
                        center=np.array([500.0, 500.0]),
                        strength=0.3,
                        radius=200.0,  # L = 200m
                        rotation=1,
                    )
                ],
            ),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset()
        
        # Test at different distances from center (500, 500)
        # In NED: move in +y direction (East)
        positions = [
            (500.0, 600.0),   # r = 100m
            (500.0, 700.0),   # r = 200m (at L)
            (500.0, 900.0),   # r = 400m (2L)
        ]
        
        velocities = []
        for x, y in positions:
            pos = np.array([x, y, -25.0])
            vel = ocean.get_velocity(pos, 0.0)
            speed = np.linalg.norm(vel[:2])
            velocities.append(speed)
        
        # Velocity should decay with distance
        assert velocities[0] > velocities[1], f"v[0]={velocities[0]} should > v[1]={velocities[1]}"
        assert velocities[1] > velocities[2], f"v[1]={velocities[1]} should > v[2]={velocities[2]}"
        
        # At r=L, decay factor = exp(-1) ≈ 0.368
        # At r=2L, decay factor = exp(-4) ≈ 0.018
        assert velocities[2] < 0.1 * velocities[0]

    def test_gaussian_rotation_direction(self):
        """Test Gaussian eddy rotation direction."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(enabled=False),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model="gaussian",
                eddies=[
                    EddyConfig(
                        center=np.array([500.0, 500.0]),
                        strength=0.3,
                        radius=200.0,
                        rotation=1,  # Counterclockwise
                    )
                ],
            ),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset()
        
        # In NED: x=North, y=East
        # East of center means y > center_y: (500, 600)
        # For counterclockwise rotation, east of center should flow SOUTH (negative x)
        pos_east = np.array([500.0, 600.0, -25.0])
        vel_east = ocean.get_velocity(pos_east, 0.0)
        
        # East of center in CCW rotation: velocity should be southward
        assert vel_east[0] < -0.05  # u < 0 (southward)
        assert abs(vel_east[1]) < 0.05  # v ≈ 0 (no east-west component)

    def test_random_gaussian_eddies(self):
        """Test random generation of Gaussian eddies."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(enabled=False),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model="gaussian",
                count=3,
                strength_range=(0.15, 0.35),
                radius_range=(150.0, 400.0),
            ),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        assert len(ocean.eddy_field.eddies) == 3
        
        for eddy in ocean.eddy_field.eddies:
            assert 0.15 <= eddy.strength <= 0.35
            assert 150.0 <= eddy.radius <= 400.0


class TestOUProcess:
    """Test OU process in mean current."""

    def test_ou_process_enabled(self):
        """Test OU process can be enabled."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(
                enabled=True,
                strength=0.5,
                ou_enabled=True,
                ou_time_scale=300.0,
                ou_intensity=0.1,
            ),
            eddy_field=EddyFieldConfig(enabled=False),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        assert ocean.config.mean_current.ou_enabled
        assert ocean.mean_current._ou_state == 0.0

    def test_ou_process_evolution(self):
        """Test that OU process evolves over time."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(
                enabled=True,
                strength=0.5,
                direction=0.0,
                ou_enabled=True,
                ou_time_scale=100.0,
                ou_intensity=0.1,
            ),
            eddy_field=EddyFieldConfig(enabled=False),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        # Record initial state
        initial_state = ocean.mean_current._ou_state
        
        # Simulate for some steps
        for _ in range(100):
            ocean.simulate_step(0.1)
        
        # State should have changed
        final_state = ocean.mean_current._ou_state
        assert abs(final_state - initial_state) > 0.001

    def test_ou_process_statistics(self):
        """Test OU process evolution and basic statistics."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(
                enabled=True,
                strength=0.5,
                ou_enabled=True,
                ou_time_scale=10.0,  # Shorter time scale for faster convergence
                ou_intensity=0.1,
            ),
            eddy_field=EddyFieldConfig(enabled=False),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        
        # Test with multiple seeds to avoid seed-specific behavior
        all_means = []
        all_stds = []
        
        for seed in [42, 43, 44]:
            ocean.reset(seed=seed)
            
            # Collect samples
            states = []
            for _ in range(1000):  # 100 seconds simulation
                ocean.simulate_step(0.1)
                states.append(ocean.mean_current._ou_state)
            
            states = np.array(states)
            all_means.append(np.mean(states))
            all_stds.append(np.std(states))
        
        # Average across multiple runs
        mean_of_means = np.mean(all_means)
        mean_of_stds = np.mean(all_stds)
        
        # Mean should be reasonably close to 0 (averaged over multiple runs)
        assert abs(mean_of_means) < 0.3, f"Mean of means={mean_of_means} is too far from 0"
        
        # Std should be on the order of intensity
        # Theoretical std = intensity * sqrt(time_scale / 2) = 0.1 * sqrt(5) ≈ 0.224
        assert 0.05 < mean_of_stds < 0.5, f"Mean std={mean_of_stds} is out of expected range"

    def test_ou_process_affects_velocity(self):
        """Test that OU process affects the velocity output."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(
                enabled=True,
                strength=0.5,
                direction=0.0,  # North
                ou_enabled=True,
                ou_time_scale=100.0,
                ou_intensity=0.1,
            ),
            eddy_field=EddyFieldConfig(enabled=False),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        position = np.array([0.0, 0.0, -25.0])
        
        # Get initial velocity
        vel_initial = ocean.get_velocity(position, 0.0)
        speed_initial = np.linalg.norm(vel_initial[:2])
        
        # Simulate
        for _ in range(500):
            ocean.simulate_step(0.1)
        
        vel_final = ocean.get_velocity(position, ocean.current_time)
        speed_final = np.linalg.norm(vel_final[:2])
        
        # Speed should have changed
        assert abs(speed_final - speed_initial) > 0.01

    def test_ou_process_info(self):
        """Test that OU process info is returned correctly."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(
                enabled=True,
                strength=0.5,
                ou_enabled=True,
                ou_time_scale=300.0,
                ou_intensity=0.1,
            ),
            eddy_field=EddyFieldConfig(enabled=False),
            turbulence=TurbulenceConfig(enabled=False),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        # Simulate a bit
        for _ in range(100):
            ocean.simulate_step(0.1)
        
        info = ocean.mean_current.get_info()
        
        assert 'ou_enabled' in info
        assert 'ou_state' in info
        assert 'ou_time_scale' in info
        assert 'ou_intensity' in info
        assert 'effective_strength' in info
        
        assert info['ou_enabled'] == True
        assert info['effective_strength'] == pytest.approx(
            info['strength'] + info['ou_state'], abs=1e-6
        )


class TestPresets:
    """Test new presets."""

    def test_rough_dynamic_preset(self):
        """Test rough_dynamic preset."""
        ocean = Current.from_preset("rough_dynamic")
        ocean.reset(seed=42)
        
        # Should have OU enabled
        assert ocean.config.mean_current.ou_enabled
        
        # Should have Gaussian eddies
        assert ocean.config.eddy_field.model == "gaussian"
        assert len(ocean.eddy_field.eddies) > 0
        
        # Should have turbulence
        assert ocean.config.turbulence.enabled

    def test_preset_backward_compatibility(self):
        """Test that existing presets still work."""
        presets = ["calm", "moderate", "rough"]
        
        for preset_name in presets:
            ocean = Current.from_preset(preset_name)
            ocean.reset(seed=42)
            
            # Should not have OU enabled by default
            # (except if explicitly set in preset)
            if preset_name != "rough_dynamic":
                assert not ocean.config.mean_current.ou_enabled or \
                       not ocean.config.mean_current.enabled


class TestCombinedSystem:
    """Test combined Gaussian eddy + OU process."""

    def test_combined_system(self):
        """Test ocean with both Gaussian eddies and OU process."""
        config = CurrentConfig(
            mean_current=MeanCurrentConfig(
                enabled=True,
                strength=0.5,
                ou_enabled=True,
                ou_time_scale=300.0,
                ou_intensity=0.08,
            ),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model="gaussian",
                count=2,
                strength_range=(0.15, 0.30),
                radius_range=(200.0, 400.0),
            ),
            turbulence=TurbulenceConfig(
                enabled=True,
                intensity=0.05,
                time_scale=2.0,
            ),
        )
        
        ocean = Current(config, x_bounds=(0, 5000), y_bounds=(0, 5000))
        ocean.reset(seed=42)
        
        position = np.array([1000.0, 1000.0, -25.0])
        
        # Simulate and collect velocities
        velocities = []
        for _ in range(100):
            ocean.simulate_step(0.1)
            vel = ocean.get_velocity(position, ocean.current_time)
            velocities.append(vel)
        
        velocities = np.array(velocities)
        
        # Velocities should be non-zero
        assert np.any(np.abs(velocities[:, 0]) > 0.01)
        assert np.any(np.abs(velocities[:, 1]) > 0.01)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

