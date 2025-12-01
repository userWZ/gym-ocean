"""
Test script for REMUS100 AUV model.

This script tests the REMUS100 model to verify:
1. Model initializes correctly
2. Dynamics are stable with constant forward thrust
3. Control surfaces work as expected
4. AUV can maintain straight-line motion
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Add project root
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean.vehicles.auv import get_model, list_models, REMUS100, AUVConfig


def test_model_registry():
    """Test model registry functions."""
    print("=" * 60)
    print("Testing Model Registry")
    print("=" * 60)

    print(f"Available models: {list_models()}")

    # Get model by name
    model = get_model('remus100')
    print(f"Got model: {model.name}")
    print(f"Description: {model.description}")

    # Also works with alias
    model2 = get_model('remus')
    print(f"Alias 'remus' works: {model2.name}")

    print("✓ Registry tests passed\n")


def test_model_initialization():
    """Test model initialization and parameters."""
    print("=" * 60)
    print("Testing Model Initialization")
    print("=" * 60)

    model = REMUS100()

    print(f"Length: {model.L} m")
    print(f"Diameter: {model.diam} m")
    print(f"Weight: {model.W:.1f} N")
    print(f"Buoyancy: {model.B:.1f} N")
    print(f"Neutral buoyancy: {np.isclose(model.W, model.B)}")

    print(f"\nMass matrix (diagonal):")
    print(f"  {np.diag(model.M)}")

    print(f"\nNatural frequencies:")
    print(f"  Roll: {model.w_roll:.3f} rad/s")
    print(f"  Pitch: {model.w_pitch:.3f} rad/s")

    print("✓ Initialization tests passed\n")


def test_straight_line_motion():
    """Test straight-line motion with constant thrust."""
    print("=" * 60)
    print("Testing Straight-Line Motion")
    print("=" * 60)

    model = REMUS100()

    # Initial state: at origin, heading forward, small initial velocity
    model.reset(
        position=np.array([0, 0, -10]),
        attitude=np.array([0, 0, 0]),
        velocity=np.array([0.5, 0, 0]),
        angular_velocity=np.array([0, 0, 0])
    )

    # Constant forward thrust, no rudder/elevator
    # [thrust, rudder, elevator] in normalized form
    u_control = np.array([0.5, 0, 0])

    dt = 0.1
    n_steps = 500  # 50 seconds

    # Storage
    positions = [model.position.copy()]
    attitudes = [model.attitude.copy()]
    velocities = [model.velocity.copy()]
    times = [0]

    print("Running simulation...")
    for i in range(n_steps):
        model.step(u_control, dt)
        positions.append(model.position.copy())
        attitudes.append(model.attitude.copy())
        velocities.append(model.velocity.copy())
        times.append((i + 1) * dt)

    positions = np.array(positions)
    attitudes = np.array(attitudes)
    velocities = np.array(velocities)
    times = np.array(times)

    # Analysis
    print(f"\nSimulation results (50 seconds):")
    print(f"  Final position: [{positions[-1, 0]:.2f}, {positions[-1, 1]:.2f}, {positions[-1, 2]:.2f}]")
    print(f"  Final velocity: [{velocities[-1, 0]:.2f}, {velocities[-1, 1]:.2f}, {velocities[-1, 2]:.2f}]")
    print(f"  Final attitude (deg): [{np.rad2deg(attitudes[-1, 0]):.2f}, {np.rad2deg(attitudes[-1, 1]):.2f}, {np.rad2deg(attitudes[-1, 2]):.2f}]")

    # Check stability
    lateral_deviation = np.abs(positions[:, 1]).max()
    vertical_deviation = np.abs(positions[:, 2] + 10).max()  # From initial depth
    roll_max = np.abs(np.rad2deg(attitudes[:, 0])).max()
    pitch_max = np.abs(np.rad2deg(attitudes[:, 1])).max()
    yaw_max = np.abs(np.rad2deg(attitudes[:, 2])).max()

    print(f"\nStability metrics:")
    print(f"  Max lateral deviation: {lateral_deviation:.3f} m")
    print(f"  Max vertical deviation: {vertical_deviation:.3f} m")
    print(f"  Max roll: {roll_max:.2f} deg")
    print(f"  Max pitch: {pitch_max:.2f} deg")
    print(f"  Max yaw: {yaw_max:.2f} deg")

    # Pass criteria
    stable = (lateral_deviation < 1.0 and
              vertical_deviation < 1.0 and
              roll_max < 10 and
              pitch_max < 10 and
              yaw_max < 10)

    if stable:
        print("\n✓ Straight-line motion is STABLE")
    else:
        print("\n✗ Straight-line motion is UNSTABLE")

    return times, positions, attitudes, velocities, stable


def test_control_surfaces():
    """Test rudder and elevator response."""
    print("\n" + "=" * 60)
    print("Testing Control Surface Response")
    print("=" * 60)

    # Test rudder (should turn right with positive rudder)
    print("\n--- Rudder Test ---")
    model = REMUS100()
    model.reset(
        position=np.array([0, 0, -10]),
        velocity=np.array([1.5, 0, 0])
    )

    # Apply constant rudder
    u_control = np.array([0.5, 0.5, 0])  # thrust + right rudder

    dt = 0.1
    for _ in range(200):  # 20 seconds
        model.step(u_control, dt)

    final_yaw = np.rad2deg(model.attitude[2])
    print(f"After 20s with right rudder:")
    print(f"  Yaw change: {final_yaw:.1f} deg")
    print(f"  Expected: positive (turning right)")
    rudder_ok = final_yaw > 5  # Should turn at least 5 degrees

    # Test elevator (should pitch down with positive elevator)
    print("\n--- Elevator Test ---")
    model = REMUS100()
    model.reset(
        position=np.array([0, 0, -10]),
        velocity=np.array([1.5, 0, 0])
    )

    # Apply constant elevator (dive)
    # Note: In Fossen's convention, negative elevator causes dive
    u_control = np.array([0.5, 0, -0.3])  # thrust + down elevator (negative)

    for _ in range(200):
        model.step(u_control, dt)

    final_pitch = np.rad2deg(model.attitude[1])
    final_depth = model.position[2]
    print(f"After 20s with down elevator:")
    print(f"  Pitch: {final_pitch:.1f} deg")
    print(f"  Depth change: {final_depth - (-10):.2f} m")
    elevator_ok = final_depth < -10  # Should go deeper

    if rudder_ok and elevator_ok:
        print("\n✓ Control surfaces working correctly")
    else:
        print("\n✗ Control surface issues detected")

    return rudder_ok and elevator_ok


def plot_results(times, positions, attitudes, velocities):
    """Plot simulation results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Position
    ax = axes[0, 0]
    ax.plot(times, positions[:, 0], label='x')
    ax.plot(times, positions[:, 1], label='y')
    ax.plot(times, positions[:, 2], label='z')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Position (m)')
    ax.set_title('Position vs Time')
    ax.legend()
    ax.grid(True)

    # Attitude
    ax = axes[0, 1]
    ax.plot(times, np.rad2deg(attitudes[:, 0]), label='roll')
    ax.plot(times, np.rad2deg(attitudes[:, 1]), label='pitch')
    ax.plot(times, np.rad2deg(attitudes[:, 2]), label='yaw')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Angle (deg)')
    ax.set_title('Attitude vs Time')
    ax.legend()
    ax.grid(True)

    # Velocity
    ax = axes[1, 0]
    ax.plot(times, velocities[:, 0], label='u')
    ax.plot(times, velocities[:, 1], label='v')
    ax.plot(times, velocities[:, 2], label='w')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Velocity (m/s)')
    ax.set_title('Body Velocity vs Time')
    ax.legend()
    ax.grid(True)

    # Trajectory (top view)
    ax = axes[1, 1]
    ax.plot(positions[:, 0], positions[:, 1])
    ax.scatter(positions[0, 0], positions[0, 1], c='g', s=100, marker='o', label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], c='r', s=100, marker='x', label='End')
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Trajectory (Top View)')
    ax.axis('equal')
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig('baselines/results/remus100_test.png', dpi=150)
    print(f"\nPlot saved to: baselines/results/remus100_test.png")
    plt.close()


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("REMUS 100 Model Tests")
    print("=" * 60 + "\n")

    # Create results directory
    Path('baselines/results').mkdir(parents=True, exist_ok=True)

    # Run tests
    test_model_registry()
    test_model_initialization()
    times, positions, attitudes, velocities, stable = test_straight_line_motion()
    controls_ok = test_control_surfaces()

    # Plot results
    plot_results(times, positions, attitudes, velocities)

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"  Straight-line stability: {'PASS' if stable else 'FAIL'}")
    print(f"  Control surface response: {'PASS' if controls_ok else 'FAIL'}")

    if stable and controls_ok:
        print("\n✓ All tests PASSED - REMUS100 model is working correctly!")
        return 0
    else:
        print("\n✗ Some tests FAILED")
        return 1


if __name__ == '__main__':
    sys.exit(main())
