"""
Unit tests for Remus100 AUV model - Physical correctness validation.

Tests the physical accuracy of the Fossen-based implementation:
1. Mass and inertia calculations (Lamb's theory)
2. Propeller thrust model (Wageningen)
3. Control surface forces
4. Dynamics integration
5. Energy conservation
"""

import numpy as np
import pytest
import math

from gym_ocean.vehicles import (
    Remus100,
    Remus100Config,
    Remus100Dynamics,
    Remus100Actuators,
)


class TestRemus100Config:
    """Test Remus100 configuration and physical parameters."""
    
    def test_basic_parameters(self):
        """Test basic physical dimensions."""
        config = Remus100Config()
        
        assert config.length == 1.6
        assert config.diameter == 0.19
        assert config.rho == 1026.0
        
    def test_mass_computation(self):
        """Test mass computation using Lamb's theory."""
        config = Remus100Config()
        
        # Mass should be around 31.9 kg for Remus100
        mass = config.mass
        assert 30.0 < mass < 35.0, f"Mass {mass} kg is out of expected range"
        
    def test_inertia_computation(self):
        """Test moment of inertia calculations."""
        config = Remus100Config()
        
        # Basic checks
        assert config.Ix > 0
        assert config.Iy > 0
        assert config.Iz > 0
        
        # For cylinder: Iy ≈ Iz > Ix
        assert config.Iy == config.Iz
        assert config.Ix < config.Iy
        
    def test_lamb_factors(self):
        """Test Lamb's k-factors computation."""
        config = Remus100Config()
        factors = config.compute_lamb_factors()
        
        # Check all factors are present
        assert 'k1' in factors
        assert 'k2' in factors
        assert 'k_prime' in factors
        assert 'e' in factors
        
        # k-factors should be positive
        assert factors['k1'] > 0
        assert factors['k2'] > 0
        assert factors['k_prime'] > 0
        
        # Eccentricity should be < 1 for ellipsoid
        assert 0 < factors['e'] < 1
        
    def test_buoyancy(self):
        """Test weight and buoyancy."""
        config = Remus100Config()
        
        # Approximately neutral buoyancy
        assert abs(config.W - config.B) < 1.0  # Within 1N


class TestRemus100Dynamics:
    """Test Remus100 dynamics model."""
    
    @pytest.fixture
    def config(self):
        return Remus100Config()
    
    @pytest.fixture
    def dynamics(self, config):
        return Remus100Dynamics(config)
    
    def test_mass_matrices(self, dynamics):
        """Test mass matrix computation."""
        M = dynamics.mass_matrix
        
        # Should be 6x6
        assert M.shape == (6, 6)
        
        # Should be positive definite (all eigenvalues > 0)
        eigenvalues = np.linalg.eigvals(M)
        assert all(eigenvalues > 0)
        
        # Should be symmetric
        assert np.allclose(M, M.T)
        
    def test_coriolis_skew_symmetry(self, dynamics):
        """Test Coriolis matrix skew-symmetry property: C + C^T = 0."""
        nu = np.array([1.0, 0.1, 0.1, 0.01, 0.01, 0.01])
        C = dynamics.compute_coriolis_matrix(nu)
        
        # C + C^T should be approximately zero (skew-symmetric)
        sum_matrix = C + C.T
        assert np.allclose(sum_matrix, np.zeros((6, 6)), atol=1e-10)
        
    def test_damping_matrix(self, dynamics):
        """Test damping matrix properties."""
        nu_r = np.array([1.5, 0.1, 0.1, 0.01, 0.01, 0.01])
        D = dynamics.compute_damping_matrix(nu_r)
        
        # Should be 6x6
        assert D.shape == (6, 6)
        
        # Diagonal elements should be positive (damping coefficients)
        # They appear as -D*nu in the dynamics equation
        assert all(np.diag(D) > 0)
        
    def test_restoring_forces_equilibrium(self, dynamics):
        """Test restoring forces at equilibrium (level attitude)."""
        eta = np.array([0, 0, -25, 0, 0, 0])  # Level at 25m depth
        g = dynamics.compute_restoring_forces(eta)
        
        # At level attitude with neutral buoyancy, forces should be small
        assert abs(g[0]) < 1.0  # X force
        assert abs(g[1]) < 1.0  # Y force
        # Z force can be non-zero due to buoyancy offset
        
    def test_hydrodynamic_forces_zero_velocity(self, dynamics):
        """Test hydrodynamic forces at zero velocity."""
        nu_r = np.zeros(6)
        tau_hydro = dynamics.compute_hydrodynamic_forces(nu_r)
        
        # No velocity -> no hydrodynamic forces
        assert np.allclose(tau_hydro, np.zeros(6))
    
    def test_dynamics_integration(self, dynamics):
        """Test that dynamics can be integrated without errors."""
        eta = np.array([0, 0, -25, 0, 0, 0])
        nu = np.array([1.0, 0, 0, 0, 0, 0])
        tau = np.zeros(6)
        
        eta_dot, nu_dot = dynamics.dynamics(eta, nu, tau)
        
        # Should return valid derivatives
        assert eta_dot.shape == (6,)
        assert nu_dot.shape == (6,)
        assert np.isfinite(eta_dot).all()
        assert np.isfinite(nu_dot).all()


class TestRemus100Actuators:
    """Test Remus100 actuators model."""
    
    @pytest.fixture
    def config(self):
        return Remus100Config()
    
    @pytest.fixture
    def actuators(self, config):
        return Remus100Actuators(config)
    
    def test_control_saturation(self, actuators):
        """Test control input saturation."""
        # Test over-range inputs
        action = np.array([1.5, -2.0, 2.0])
        n_cmd, delta_r_cmd, delta_s_cmd = actuators.set_controls(action)
        
        cfg = actuators.config
        assert 0 <= n_cmd <= cfg.max_rpm
        assert -cfg.max_rudder <= delta_r_cmd <= cfg.max_rudder
        assert -cfg.max_stern_plane <= delta_s_cmd <= cfg.max_stern_plane
        
    def test_propeller_thrust_zero_rpm(self, actuators):
        """Test propeller produces no thrust at zero rpm."""
        actuators.n = 0.0
        X_prop, K_prop = actuators.compute_propeller_thrust(U=1.5)
        
        assert X_prop == 0.0
        assert K_prop == 0.0
        
    def test_propeller_thrust_positive(self, actuators):
        """Test propeller produces forward thrust at positive rpm."""
        actuators.n = 1000.0  # Forward rotation
        X_prop, K_prop = actuators.compute_propeller_thrust(U=1.5)
        
        # Should produce forward thrust
        assert X_prop > 0
        
    def test_control_surface_forces_neutral(self, actuators):
        """Test control surfaces produce no force at zero deflection."""
        actuators.delta_r = 0.0
        actuators.delta_s = 0.0
        
        nu_r = np.array([1.5, 0, 0, 0, 0, 0])
        forces, moments = actuators.compute_control_surface_forces(nu_r)
        
        # Near-zero forces at neutral position
        assert abs(forces[1]) < 1e-6  # Y force
        assert abs(forces[2]) < 1e-6  # Z force
        
    def test_rudder_sway_force(self, actuators):
        """Test rudder generates sway force."""
        actuators.delta_r = 0.1  # 0.1 rad deflection
        actuators.delta_s = 0.0
        
        nu_r = np.array([1.5, 0, 0, 0, 0, 0])  # Forward motion
        forces, moments = actuators.compute_control_surface_forces(nu_r)
        
        # Should generate sway force
        assert forces[1] != 0
        # Should generate yaw moment
        assert moments[2] != 0
        
    def test_elevator_heave_force(self, actuators):
        """Test stern plane generates heave force."""
        actuators.delta_r = 0.0
        actuators.delta_s = 0.1  # 0.1 rad deflection
        
        nu_r = np.array([1.5, 0, 0, 0, 0, 0])  # Forward motion
        forces, moments = actuators.compute_control_surface_forces(nu_r)
        
        # Should generate heave force
        assert forces[2] != 0
        # Should generate pitch moment
        assert moments[1] != 0
        
    def test_actuator_dynamics(self, actuators):
        """Test actuator time constants."""
        n_cmd = 1000.0
        delta_r_cmd = 0.1
        delta_s_cmd = 0.1
        dt = 0.1
        
        # Initially at zero
        assert actuators.n == 0.0
        
        # Update dynamics
        actuators.update_actuator_dynamics(n_cmd, delta_r_cmd, delta_s_cmd, dt)
        
        # Should move towards command but not reach it immediately (with small tolerance)
        assert 0 < actuators.n <= n_cmd
        assert 0 < actuators.delta_r <= delta_r_cmd + 1e-10  # Tolerance for floating point
        assert 0 < actuators.delta_s <= delta_s_cmd + 1e-10
        
    def test_power_consumption(self, actuators):
        """Test power consumption model."""
        actuators.n = 1000.0
        actuators.delta_r = 0.1
        actuators.delta_s = 0.1
        
        power, energy = actuators.compute_power_consumption(dt=0.1)
        
        # Should be positive
        assert power > 0
        assert energy > 0
        
        # Total energy should accumulate
        assert actuators.total_energy == energy


class TestRemus100Integration:
    """Integration tests for complete Remus100 AUV."""
    
    @pytest.fixture
    def auv(self):
        return Remus100()
    
    def test_initialization(self, auv):
        """Test AUV initializes correctly."""
        assert auv is not None
        assert auv.state.shape == (12,)
        
    def test_reset(self, auv):
        """Test AUV reset."""
        # Modify state
        auv._state = np.random.rand(12)
        
        # Reset
        state = auv.reset()
        
        # Should return to default
        assert state.shape == (12,)
        assert np.allclose(state, auv.get_default_state())
        
    def test_step_still_water(self, auv):
        """Test step in still water (no current)."""
        auv.reset()
        action = np.array([0.5, 0.0, 0.0])  # 50% thrust, neutral rudder/elevator
        dt = 0.1
        
        state = auv.step(action, dt, current_velocity=None)
        
        # State should be valid
        assert state.shape == (12,)
        assert np.isfinite(state).all()
        
        # Should start moving forward
        u = state[6]  # Surge velocity
        assert u > 0, "AUV should accelerate forward with thrust"
        
    def test_step_with_current(self, auv):
        """Test step with ocean current."""
        auv.reset()
        action = np.array([0.5, 0.0, 0.0])
        dt = 0.1
        current = np.array([0.5, 0.2, 0, 0, 0, 0])  # Current in body frame
        
        state = auv.step(action, dt, current_velocity=current)
        
        # State should be valid
        assert state.shape == (12,)
        assert np.isfinite(state).all()
        
    def test_rudder_yaw_response(self, auv):
        """Test that rudder input causes yaw rate."""
        auv.reset()
        
        # Set higher forward speed for better control authority
        auv._state[6] = 2.0  # u = 2.0 m/s
        
        # Apply maximum rudder command for stronger effect
        action = np.array([0.8, 1.0, 0.0])  # High thrust + full right rudder
        
        # Run longer to let dynamics develop
        for _ in range(200):  # Run for 20 seconds
            auv.step(action, 0.1)
        
        # Should develop yaw rate (Remus100 has realistic, slower dynamics)
        r = auv._state[11]  # Yaw rate
        assert abs(r) > 0.0001, f"Rudder should cause yaw rate, got {r}"
        
        # Also check that heading changed
        psi = auv._state[5]
        assert abs(psi) > 0.001, f"Heading should change, got {psi}"
        
    def test_elevator_pitch_response(self, auv):
        """Test that elevator input causes pitch rate."""
        auv.reset()
        
        # Set forward speed
        auv._state[6] = 1.5  # u = 1.5 m/s
        
        # Apply elevator command
        action = np.array([0.5, 0.0, 0.5])  # Thrust + up elevator
        
        for _ in range(50):  # Run for 5 seconds
            auv.step(action, 0.1)
        
        # Should develop pitch rate
        q = auv._state[10]  # Pitch rate
        assert abs(q) > 0.01, "Elevator should cause pitch rate"
        
    def test_energy_tracking(self, auv):
        """Test energy consumption tracking."""
        auv.reset()
        action = np.array([0.8, 0.1, 0.1])  # High thrust
        
        for _ in range(10):
            auv.step(action, 0.1)
        
        # Energy should accumulate
        assert auv.total_energy_consumed > 0
        assert auv.power_consumption > 0
        
        stats = auv.get_energy_stats()
        assert stats['total_energy'] > 0
        assert stats['current_power'] > 0
        assert stats['average_power'] > 0
        
    def test_numerical_stability_long_run(self, auv):
        """Test numerical stability over long simulation."""
        auv.reset()
        action = np.array([0.6, 0.1, 0.1])
        
        # Run for 100 seconds
        for _ in range(1000):
            state = auv.step(action, 0.1)
            
            # Check for NaN/Inf
            assert np.isfinite(state).all(), "State became invalid"
            
            # Check velocity bounds
            velocity = state[6:9]
            assert np.linalg.norm(velocity) < 5.0, "Velocity exploded"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

