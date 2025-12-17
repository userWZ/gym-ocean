"""
Demonstration of Gaussian eddy model and OU process in mean current.

This example shows:
1. Gaussian vortex model for eddies
2. OU process for slow temporal variation in mean current
3. Comparison with other vortex models
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from gym_ocean.environment.ocean import (
    OceanEnvironment,
    OceanConfig,
    MeanCurrentConfig,
    EddyFieldConfig,
    EddyConfig,
    TurbulenceConfig,
)


def demo_gaussian_eddy():
    """Demonstrate Gaussian eddy model."""
    print("=" * 60)
    print("Demo 1: Gaussian Eddy Model")
    print("=" * 60)
    
    # Create ocean with single Gaussian eddy
    config = OceanConfig(
        mean_current=MeanCurrentConfig(enabled=False),
        eddy_field=EddyFieldConfig(
            enabled=True,
            model="gaussian",
            eddies=[
                EddyConfig(
                    center=np.array([500.0, 500.0]),
                    strength=0.3,  # V_max = 0.3 m/s
                    radius=200.0,  # L = 200 m
                    rotation=1,    # counterclockwise
                    depth_range=(-100.0, 0.0),
                )
            ],
        ),
        turbulence=TurbulenceConfig(enabled=False),
        bounds=((0, 1000), (0, 1000)),
    )
    
    ocean = OceanEnvironment(config)
    ocean.reset(seed=42)
    
    # Get velocity field
    X, Y, U, V, speed = ocean.get_field(
        x_range=(0, 1000),
        y_range=(0, 1000),
        depth=-25.0,
        resolution=20.0,
    )
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Velocity vectors
    ax = axes[0]
    skip = 2
    ax.quiver(X[::skip, ::skip], Y[::skip, ::skip],
              U[::skip, ::skip], V[::skip, ::skip],
              speed[::skip, ::skip], cmap='viridis', scale=5)
    ax.plot(500, 500, 'r*', markersize=15, label='Eddy center')
    circle = plt.Circle((500, 500), 200, fill=False, color='r', 
                        linestyle='--', label='Length scale L')
    ax.add_patch(circle)
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Gaussian Eddy Velocity Field')
    ax.set_aspect('equal')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Velocity profile along x-axis
    ax = axes[1]
    x_line = np.linspace(0, 1000, 100)
    velocities = []
    for x in x_line:
        pos = np.array([x, 500.0, -25.0])
        vel = ocean.get_velocity(pos, 0.0)
        speed_val = np.linalg.norm(vel[:2])
        velocities.append(speed_val)
    
    ax.plot(x_line, velocities, 'b-', linewidth=2)
    ax.axvline(500, color='r', linestyle='--', alpha=0.5, label='Eddy center')
    ax.axvline(300, color='g', linestyle=':', alpha=0.5, label='L from center')
    ax.axvline(700, color='g', linestyle=':', alpha=0.5)
    ax.set_xlabel('X position (m)')
    ax.set_ylabel('Velocity magnitude (m/s)')
    ax.set_title('Gaussian Decay Profile')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'ocean_gaussian_eddy.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()
    
    # Print velocity at key points
    print("\nVelocity at key positions:")
    for dist, x in [(0, 500), (100, 600), (200, 700), (400, 900)]:
        pos = np.array([x, 500.0, -25.0])
        vel = ocean.get_velocity(pos, 0.0)
        speed_val = np.linalg.norm(vel[:2])
        print(f"  r={dist:3d}m: speed={speed_val:.3f} m/s "
              f"(exp(-{dist}²/200²) = {np.exp(-(dist/200)**2):.3f})")


def demo_ou_process():
    """Demonstrate OU process in mean current."""
    print("\n" + "=" * 60)
    print("Demo 2: OU Process in Mean Current")
    print("=" * 60)
    
    # Create ocean with OU process
    config = OceanConfig(
        mean_current=MeanCurrentConfig(
            enabled=True,
            strength=0.5,
            direction=0.0,  # Fixed direction (North)
            tidal_enabled=False,
            ou_enabled=True,
            ou_time_scale=300.0,   # 5 minutes
            ou_intensity=0.1,      # ±0.1 m/s variation
        ),
        eddy_field=EddyFieldConfig(enabled=False),
        turbulence=TurbulenceConfig(enabled=False),
        dt=1.0,  # 1 second timestep
    )
    
    ocean = OceanEnvironment(config)
    ocean.reset(seed=42)
    
    # Simulate and record
    n_steps = 3000  # 50 minutes
    times = []
    strengths = []
    ou_states = []
    
    position = np.array([0.0, 0.0, -25.0])
    
    for step in range(n_steps):
        ocean.simulate_step(1.0)
        
        vel = ocean.get_velocity(position, ocean.current_time)
        strength = np.linalg.norm(vel[:2])
        info = ocean.mean_current.get_info()
        
        times.append(ocean.current_time / 60.0)  # Convert to minutes
        strengths.append(strength)
        ou_states.append(info['ou_state'])
    
    times = np.array(times)
    strengths = np.array(strengths)
    ou_states = np.array(ou_states)
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Current strength over time
    ax = axes[0]
    ax.plot(times, strengths, 'b-', linewidth=1.5, alpha=0.7)
    ax.axhline(0.5, color='r', linestyle='--', alpha=0.5, label='Base strength')
    ax.fill_between(times, 0.5 - 0.1, 0.5 + 0.1, color='r', alpha=0.1, 
                     label='±1σ range')
    ax.set_xlabel('Time (minutes)')
    ax.set_ylabel('Current strength (m/s)')
    ax.set_title('Mean Current with OU Process (τ=300s, σ=0.1 m/s)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # OU state
    ax = axes[1]
    ax.plot(times, ou_states, 'g-', linewidth=1.5, alpha=0.7)
    ax.axhline(0, color='k', linestyle='-', alpha=0.3)
    ax.fill_between(times, -0.1, 0.1, color='g', alpha=0.1, 
                     label='±1σ range')
    ax.set_xlabel('Time (minutes)')
    ax.set_ylabel('OU state (m/s)')
    ax.set_title('OU Process Deviation from Base Strength')
    ax.grid(True, alpha=0.3)
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'ocean_ou_process.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}
    plt.tight_layout()
    plt.savefig('ocean_ou_process.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: ocean_ou_process.png")
    plt.close()
    
    # Print statistics
    print("\nOU Process Statistics:")
    print(f"  Mean: {np.mean(ou_states):.4f} m/s (theoretical: 0)")
    print(f"  Std:  {np.std(ou_states):.4f} m/s (theoretical: {0.1 * np.sqrt(300/2):.4f})")
    print(f"  Min:  {np.min(ou_states):.4f} m/s")
    print(f"  Max:  {np.max(ou_states):.4f} m/s")


def compare_vortex_models():
    """Compare Rankine, Lamb-Oseen, and Gaussian vortex models."""
    print("\n" + "=" * 60)
    print("Demo 3: Comparison of Vortex Models")
    print("=" * 60)
    
    models = ["rankine", "lamb_oseen", "gaussian"]
    colors = ['b', 'r', 'g']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for model, color in zip(models, colors):
        config = OceanConfig(
            mean_current=MeanCurrentConfig(enabled=False),
            eddy_field=EddyFieldConfig(
                enabled=True,
                model=model,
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
        
        ocean = OceanEnvironment(config)
        ocean.reset()
        
        # Get velocity along radial line
        r_values = np.linspace(0, 800, 200)
        speeds = []
        
        for r in r_values:
            x = 500.0 + r
            y = 500.0
            pos = np.array([x, y, -25.0])
            vel = ocean.get_velocity(pos, 0.0)
            speed = np.linalg.norm(vel[:2])
            speeds.append(speed)
        
        ax.plot(r_values, speeds, color=color, linewidth=2, 
                label=model.replace('_', '-').title())
    
    ax.axvline(200, color='k', linestyle='--', alpha=0.3, label='Radius/Length scale')
    ax.set_xlabel('Distance from center (m)')
    ax.set_ylabel('Velocity magnitude (m/s)')
    ax.set_title('Comparison of Vortex Models (V_max=0.3 m/s, R=L=200m)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'ocean_vortex_comparison.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}
    plt.tight_layout()
    plt.savefig('ocean_vortex_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: ocean_vortex_comparison.png")
    plt.close()
    
    print("\nModel characteristics:")
    print("  • Rankine: Piecewise (solid body + potential flow)")
    print("  • Lamb-Oseen: Smooth with viscous diffusion")
    print("  • Gaussian: Exponential decay, no singularity")


def demo_combined_system():
    """Demonstrate combined system with all features."""
    print("\n" + "=" * 60)
    print("Demo 4: Combined System (OU + Gaussian Eddies)")
    print("=" * 60)
    
    # Use the "rough_dynamic" preset
    ocean = OceanEnvironment.from_preset("rough_dynamic")
    ocean.reset(seed=42)
    
    print("\nConfiguration:")
    print(f"  Mean current: OU enabled, strength={ocean.config.mean_current.strength} m/s")
    print(f"  Eddy field: {len(ocean.eddy_field.eddies)} Gaussian eddies")
    print(f"  Turbulence: intensity={ocean.config.turbulence.intensity} m/s")
    
    # Simulate for a short period
    n_steps = 1000
    position = np.array([1000.0, 1000.0, -25.0])
    
    velocities = []
    for _ in range(n_steps):
        ocean.simulate_step(0.1)
        vel = ocean.get_velocity(position, ocean.current_time)
        velocities.append(vel)
    
    velocities = np.array(velocities)
    
    # Plot time series
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    
    time_vec = np.arange(n_steps) * 0.1 / 60.0  # minutes
    
    for i, (label, color) in enumerate([('North (u)', 'b'), 
                                        ('East (v)', 'r'), 
                                        ('Down (w)', 'g')]):
        ax = axes[i]
        ax.plot(time_vec, velocities[:, i], color=color, linewidth=1, alpha=0.7)
        ax.set_ylabel(f'{label} (m/s)')
        ax.grid(True, alpha=0.3)
        if i < 2:
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'ocean_combined_system.png'
    plt.savefig(str(output_path), dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {output_path}
    axes[-1].set_xlabel('Time (minutes)')
    axes[0].set_title('Combined Ocean Environment (OU Process + Gaussian Eddies + Turbulence)')
    
    plt.tight_layout()
    plt.savefig('ocean_combined_system.png', dpi=150, bbox_inches='tight')
    print("✓ Saved: ocean_combined_system.png")
    plt.close()
    
    print("\nVelocity statistics:")
    for i, comp in enumerate(['u', 'v', 'w']):
        mean = np.mean(velocities[:, i])
        std = np.std(velocities[:, i])
        print(f"  {comp}: mean={mean:.3f} m/s, std={std:.3f} m/s")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Gaussian Eddy & OU Process Demonstration")
    print("=" * 60)
    
    try:
        demo_gaussian_eddy()
        demo_ou_process()
        compare_vortex_models()
        demo_combined_system()
        
        print("\n" + "=" * 60)
        print("✓ All demonstrations completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()


