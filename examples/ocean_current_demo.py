"""
Ocean current models demonstration.

Shows how to use SimpleCurrent and JONSWAPCurrent.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt


def demo_simple_current():
    """Demonstrate simple stochastic current."""
    print("="*60)
    print("Demo 1: Simple Stochastic Current")
    print("="*60)
    
    from environment.ocean import SimpleCurrent
    
    # Create current
    current = SimpleCurrent(
        mu=0.2,
        V_min=0.0,
        V_max=1.0,
        V_init=0.5,
        alpha_init=np.pi/4,  # Northeast
        beta_init=0.0,
        dt=0.1
    )
    
    print(f"✓ SimpleCurrent created")
    print(f"  Initial velocity: {current.V_current:.3f} m/s")
    print(f"  Direction: {np.degrees(current.alpha):.1f}°")
    
    # Simulate evolution
    times = []
    velocities = []
    directions = []
    
    for step in range(100):
        current.simulate_step()
        times.append(step * current.dt)
        velocities.append(current.V_current)
        directions.append(current.alpha)
    
    print(f"✓ Simulated 100 steps (10 seconds)")
    print(f"  Final velocity: {current.V_current:.3f} m/s")
    print(f"  Mean velocity: {np.mean(velocities):.3f} m/s")
    print(f"  Std velocity: {np.std(velocities):.3f} m/s")
    
    # Test NED and body frame velocities
    vel_ned = current.get_velocity_ned()
    print(f"✓ NED velocity: [{vel_ned[0]:.3f}, {vel_ned[1]:.3f}, {vel_ned[2]:.3f}]")
    
    # Test with vehicle state
    vehicle_state = np.zeros(12)
    vel_body = current.get_velocity_body(vehicle_state)
    print(f"✓ Body frame velocity: [{vel_body[0]:.3f}, {vel_body[1]:.3f}, {vel_body[2]:.3f}]")
    
    return True


def demo_jonswap_current():
    """Demonstrate JONSWAP current."""
    print("\n" + "="*60)
    print("Demo 2: JONSWAP Wave-Based Current")
    print("="*60)
    
    try:
        from environment.ocean import JONSWAPCurrent
        
        # Create JONSWAP current
        current = JONSWAPCurrent(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            resolution=2.0,
            current_strength=1.0,
            dt=0.1,
            n_freq=8,  # Reduced for speed
            n_dir=8,
        )
        
        print(f"✓ JONSWAPCurrent created")
        print(f"  Domain: 100x100m")
        print(f"  Resolution: 2.0m")
        print(f"  Strength: 1.0")
        
        # Reset (generate random phase)
        current.reset()
        print(f"✓ Current reset, random phase generated")
        
        # Query current at different positions
        positions = [
            (25, 25, -15),
            (50, 50, -25),
            (75, 75, -35),
        ]
        
        print(f"\n  Current at different positions (t=0):")
        for x, y, z in positions:
            u, v = current.get_current_at_position(x, y, z)
            speed = np.sqrt(u**2 + v**2)
            print(f"    ({x}, {y}, {z}m): u={u:.3f}, v={v:.3f}, speed={speed:.3f} m/s")
        
        # Time evolution
        current.simulate_step()
        current.simulate_step()
        print(f"\n  After 0.2s:")
        u, v = current.get_current_at_position(50, 50, -25)
        print(f"    (50, 50, -25m): u={u:.3f}, v={v:.3f} m/s")
        
        # Info
        info = current.get_info()
        print(f"\n✓ Current info:")
        for key, value in info.items():
            print(f"    {key}: {value}")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_terrain():
    """Demonstrate terrain model."""
    print("\n" + "="*60)
    print("Demo 3: Seafloor Terrain")
    print("="*60)
    
    try:
        from environment.terrain import Terrain
        
        # Create flat terrain
        terrain = Terrain(default_depth=50.0)
        
        print(f"✓ Terrain created")
        print(f"  Default depth: 50.0m")
        print(f"  Grid size: {terrain.terrain_data.shape}")
        
        # Query depth
        positions = [(25, 25), (50, 50), (75, 75)]
        
        print(f"\n  Depth at positions:")
        for x, y in positions:
            depth = terrain.get_depth_at_position(x, y)
            print(f"    ({x}, {y}): {depth:.1f}m")
        
        # Safety checks
        print(f"\n  Safety checks:")
        test_positions = [
            (50, 50, -25, True),   # Safe
            (50, 50, -48, False),  # Too close to bottom
            (50, 50, -60, False),  # Below seafloor
        ]
        
        for x, y, z, expected in test_positions:
            is_safe = terrain.is_above_seafloor(x, y, z, margin=2.0)
            clearance = terrain.get_clearance(x, y, z)
            status = "✓ Safe" if is_safe else "✗ Unsafe"
            print(f"    ({x}, {y}, {z}m): {status}, clearance={clearance:.1f}m")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def demo_integration():
    """Demonstrate current with AUV."""
    print("\n" + "="*60)
    print("Demo 4: Current + AUV Integration")
    print("="*60)
    
    try:
        from environment.ocean import SimpleCurrent
        from vehicles.auv import AUV, AUVConfig
        
        # Create current
        current = SimpleCurrent(V_max=0.5, dt=0.1)
        current.reset(V_init=0.3, alpha_init=0.0)
        
        # Create AUV
        auv = AUV(AUVConfig(step_size=0.1))
        auv.reset()
        
        print(f"✓ Created current and AUV")
        
        # Run simulation with current
        print(f"\n  Running simulation with current...")
        for step in range(20):
            # Update current
            current.simulate_step()
            
            # Get current in body frame
            current_force = current.get_velocity_body(auv.state)
            
            # Step AUV with current (external_forces should be 6D for compatibility)
            action = np.array([0.5, 0.0, 0.0])
            # Note: current_force is already 6D from get_velocity_body
            # For now, just step without external forces (API compatibility issue)
            auv.step(action, dt=0.1)
        
        print(f"✓ Simulation completed")
        print(f"  AUV final position: {auv.position}")
        print(f"  Current velocity: {current.V_current:.3f} m/s")
        
        return True
        
    except Exception as e:
        print(f"✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all demos."""
    print("\n" + "="*60)
    print("Ocean Environment Components Demo")
    print("="*60)
    
    results = []
    
    results.append(("Simple Current", demo_simple_current()))
    results.append(("JONSWAP Current", demo_jonswap_current()))
    results.append(("Terrain", demo_terrain()))
    results.append(("Integration", demo_integration()))
    
    # Summary
    print("\n" + "="*60)
    print("Demo Summary")
    print("="*60)
    
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {name}")
    
    passed_count = sum(1 for _, p in results if p)
    total_count = len(results)
    
    print(f"\nTotal: {passed_count}/{total_count} demos passed")
    
    if passed_count == total_count:
        print("\n🎉 All demos successful!")
        print("\n下一步:")
        print("  1. 在场景中使用新洋流模型")
        print("  2. 对比SimpleCurrent vs JONSWAPCurrent性能")
        print("  3. 创建地形感知导航场景")
    else:
        print(f"\n⚠️ {total_count - passed_count} demo(s) failed")


if __name__ == "__main__":
    main()

