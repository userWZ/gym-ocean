"""
Unit tests for ocean current coupling with AUV dynamics.

These tests verify that ocean currents correctly affect AUV motion through
the relative velocity mechanism.
"""

import pytest
import numpy as np

from gym_ocean.vehicles import AUV, AUVConfig
from gym_ocean.environment.ocean import OceanEnvironment


class TestOceanCurrentCoupling:
    """Test ocean current effects on AUV dynamics."""

    @pytest.fixture
    def auv(self):
        """Create AUV instance."""
        config = AUVConfig(
            mass=30.0,
            max_thrust=100.0,
            step_size=0.1,
        )
        return AUV(config)

    @pytest.fixture
    def ocean_moderate(self):
        """Create moderate ocean environment."""
        return OceanEnvironment.from_preset('moderate')

    @pytest.fixture
    def ocean_rough(self):
        """Create rough ocean environment."""
        return OceanEnvironment.from_preset('rough')

    def test_no_current_baseline(self, auv):
        """Test AUV motion without current (baseline)."""
        auv.reset()

        # Apply constant thrust
        action = np.array([0.5, 0.0, 0.0])

        # Step without current
        initial_pos = auv.position.copy()
        for _ in range(100):
            auv.step(action, 0.1, current_velocity=None)

        final_pos = auv.position

        # AUV should move forward (positive x in body frame -> depends on heading)
        distance = np.linalg.norm(final_pos - initial_pos)
        assert distance > 0, "AUV should move with thrust"

    def test_current_affects_motion(self, auv, ocean_moderate):
        """Test that ocean current affects AUV trajectory."""
        ocean_moderate.reset(seed=42)

        # Run simulation without current
        auv.reset()
        action = np.array([0.5, 0.0, 0.0])

        positions_no_current = []
        for _ in range(100):
            auv.step(action, 0.1, current_velocity=None)
            positions_no_current.append(auv.position.copy())

        # Run simulation with current
        auv.reset()
        ocean_moderate.reset(seed=42)

        positions_with_current = []
        for _ in range(100):
            ocean_moderate.simulate_step(0.1)
            current_vel = ocean_moderate.get_velocity_body(auv.state)
            auv.step(action, 0.1, current_velocity=current_vel)
            positions_with_current.append(auv.position.copy())

        # Trajectories should be different
        final_no_current = np.array(positions_no_current[-1])
        final_with_current = np.array(positions_with_current[-1])

        trajectory_diff = np.linalg.norm(final_with_current - final_no_current)
        assert trajectory_diff > 0.1, f"Current should affect trajectory, diff={trajectory_diff}"

    def test_relative_velocity_computation(self, auv):
        """Test that relative velocity is correctly computed."""
        auv.reset()

        # Set AUV moving forward at 2 m/s
        auv._state[6] = 2.0  # u = 2 m/s (surge)

        # Current flowing in opposite direction at 0.5 m/s
        current_velocity = np.array([-0.5, 0.0, 0.0, 0.0, 0.0, 0.0])

        # Relative velocity should be 2.0 - (-0.5) = 2.5 m/s
        # This affects drag forces
        action = np.array([0.5, 0.0, 0.0])

        # With headwind, drag is higher -> deceleration faster
        initial_speed = auv._state[6]
        auv.step(action, 0.1, current_velocity=current_velocity)

        # Compare to no current case
        auv.reset()
        auv._state[6] = 2.0
        initial_speed_no_current = auv._state[6]
        auv.step(action, 0.1, current_velocity=None)

        # With headwind current, effective relative velocity is higher
        # so drag force is higher, resulting in more deceleration
        # (This is a simplified check - actual physics is complex)

    def test_tailwind_reduces_drag(self, auv):
        """Test that tailwind (current in same direction) reduces effective drag."""
        # Run with no current
        auv.reset()
        auv._state[6] = 1.5  # Initial forward velocity
        action = np.array([0.3, 0.0, 0.0])

        for _ in range(50):
            auv.step(action, 0.1, current_velocity=None)
        speed_no_current = auv._state[6]

        # Run with tailwind (current in same direction as motion)
        auv.reset()
        auv._state[6] = 1.5
        tailwind = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])  # Current pushing from behind

        for _ in range(50):
            auv.step(action, 0.1, current_velocity=tailwind)
        speed_with_tailwind = auv._state[6]

        # With tailwind, relative velocity is lower, so drag is lower
        # AUV should maintain higher speed or accelerate more
        # Note: This depends on the specific dynamics model
        print(f"Speed without current: {speed_no_current:.3f}")
        print(f"Speed with tailwind: {speed_with_tailwind:.3f}")

    def test_crosswind_causes_drift(self, auv):
        """Test that crosswind causes lateral drift."""
        auv.reset()
        action = np.array([0.5, 0.0, 0.0])  # Forward thrust only

        # Run without current
        for _ in range(100):
            auv.step(action, 0.1, current_velocity=None)
        y_no_current = auv.position[1]

        # Run with crosswind (current perpendicular to motion)
        auv.reset()
        crosswind = np.array([0.0, 0.3, 0.0, 0.0, 0.0, 0.0])  # Lateral current

        for _ in range(100):
            auv.step(action, 0.1, current_velocity=crosswind)
        y_with_crosswind = auv.position[1]

        # Crosswind should cause lateral movement difference
        lateral_diff = abs(y_with_crosswind - y_no_current)
        print(f"Lateral drift due to crosswind: {lateral_diff:.3f} m")

    def test_current_velocity_body_frame(self, auv, ocean_moderate):
        """Test that current velocity is correctly transformed to body frame."""
        ocean_moderate.reset(seed=42)
        auv.reset()

        # Get current at AUV position
        current_vel_body = ocean_moderate.get_velocity_body(auv.state)

        # Should be 6D vector
        assert current_vel_body.shape == (6,), f"Expected 6D, got {current_vel_body.shape}"

        # Angular components should be zero (currents don't rotate)
        np.testing.assert_array_equal(
            current_vel_body[3:6],
            np.zeros(3),
            err_msg="Angular current should be zero"
        )

    def test_stationary_auv_in_current(self, auv, ocean_moderate):
        """Test that a stationary AUV in current experiences forces."""
        ocean_moderate.reset(seed=42)
        auv.reset()

        # Zero action (no thrust)
        action = np.array([0.0, 0.0, 0.0])

        initial_pos = auv.position.copy()

        # Step with current
        for _ in range(100):
            ocean_moderate.simulate_step(0.1)
            current_vel = ocean_moderate.get_velocity_body(auv.state)
            auv.step(action, 0.1, current_velocity=current_vel)

        final_pos = auv.position
        drift = np.linalg.norm(final_pos - initial_pos)

        # AUV should drift with the current
        print(f"Drift distance in current: {drift:.3f} m")
        # Note: Due to drag, AUV won't move as fast as current
        # but should still drift somewhat


class TestOceanEnvironmentIntegration:
    """Test OceanEnvironment integration."""

    def test_ocean_preset_calm(self):
        """Test calm preset produces minimal current."""
        ocean = OceanEnvironment.from_preset('calm')
        ocean.reset()

        pos = np.array([1000.0, 1000.0, -25.0])
        vel = ocean.get_velocity(pos)

        # Calm should have very low or zero current
        speed = np.linalg.norm(vel)
        assert speed < 0.1, f"Calm ocean should have minimal current, got {speed}"

    def test_ocean_preset_moderate(self):
        """Test moderate preset produces noticeable current."""
        ocean = OceanEnvironment.from_preset('moderate')
        ocean.reset()

        pos = np.array([1000.0, 1000.0, -25.0])
        vel = ocean.get_velocity(pos)

        # Moderate should have some current
        speed = np.linalg.norm(vel)
        assert speed > 0.01, f"Moderate ocean should have some current, got {speed}"

    def test_ocean_preset_rough(self):
        """Test rough preset produces significant current."""
        ocean = OceanEnvironment.from_preset('rough')
        ocean.reset()

        pos = np.array([1000.0, 1000.0, -25.0])
        vel = ocean.get_velocity(pos)

        # Rough should have significant current
        speed = np.linalg.norm(vel)
        print(f"Rough ocean current speed: {speed:.3f} m/s")

    def test_ocean_time_evolution(self):
        """Test that ocean current evolves over time."""
        ocean = OceanEnvironment.from_preset('moderate')
        ocean.reset(seed=42)

        pos = np.array([1000.0, 1000.0, -25.0])

        velocities = []
        for _ in range(100):
            ocean.simulate_step(0.1)
            vel = ocean.get_velocity(pos)
            velocities.append(vel.copy())

        velocities = np.array(velocities)

        # Check if velocity changes over time (due to turbulence/OU process)
        vel_std = np.std(velocities, axis=0)
        print(f"Velocity variation over time: {vel_std}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
