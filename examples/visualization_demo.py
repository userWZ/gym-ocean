"""
Visualization System Demo for Gym-Ocean.

This script demonstrates the new modular visualization system:
- Task-specific visualizers (PathFollowing, Hover, TrajectoryTracking, Docking, AreaCoverage)
- Reusable components (VehicleRenderer, OceanRenderer, MetricsPanel)
- Multiple view modes (3D, top view, side view, info panel)

Run with:
    python examples/visualization_demo.py [task_name]

Where task_name is one of:
    - path_following (default)
    - hover
    - trajectory_tracking
    - docking
    - area_coverage
    - all (show all tasks)
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Import visualization components
from gym_ocean.visualization import (
    get_task_visualizer,
    list_task_visualizers,
    VisualizationConfig,
    VehicleRenderer,
    OceanRenderer,
    MetricsPanel,
)

# Import environments
from gym_ocean import (
    PathFollowingEnv,
    HoverEnv,
    TrajectoryTrackingEnv,
    DockingEnv,
    AreaCoverageEnv,
)
from gym_ocean.config import EnvironsConfig, PathConfig


def create_demo_env(task_name: str):
    """Create a demo environment for the specified task."""
    if task_name == 'path_following':
        waypoints = np.array([
            [0.0, 0.0, -10.0],
            [20.0, 10.0, -12.0],
            [40.0, 5.0, -15.0],
            [60.0, 15.0, -10.0],
            [80.0, 10.0, -8.0],
        ])
        path_config = PathConfig(type='waypoints', waypoints=waypoints)
        environs_config = EnvironsConfig(path=path_config)
        env = PathFollowingEnv(env=environs_config)

    elif task_name == 'hover':
        path_config = PathConfig(type='hover', hover_position=[30.0, 20.0, -15.0])
        environs_config = EnvironsConfig(path=path_config)
        env = HoverEnv(env=environs_config)

    elif task_name == 'trajectory_tracking':
        waypoints = np.array([
            [0.0, 0.0, -10.0],
            [25.0, 15.0, -12.0],
            [50.0, 10.0, -15.0],
            [75.0, 20.0, -10.0],
        ])
        path_config = PathConfig(
            type='waypoints',
            waypoints=waypoints,
            trajectory_duration=100.0  # Set trajectory duration
        )
        environs_config = EnvironsConfig(path=path_config)
        env = TrajectoryTrackingEnv(env=environs_config)

    elif task_name == 'docking':
        # Docking task uses hover_position for target
        path_config = PathConfig(
            type='hover',
            hover_position=[50.0, 30.0, -12.0]
        )
        environs_config = EnvironsConfig(path=path_config)
        env = DockingEnv(env=environs_config)

    elif task_name == 'area_coverage':
        # Area coverage uses custom waypoints to define coverage area
        waypoints = np.array([
            [0.0, 0.0, -10.0],
            [100.0, 0.0, -10.0],
            [100.0, 100.0, -10.0],
            [0.0, 100.0, -10.0],
        ])
        path_config = PathConfig(type='waypoints', waypoints=waypoints)
        environs_config = EnvironsConfig(path=path_config)
        env = AreaCoverageEnv(env=environs_config)

    else:
        raise ValueError(f"Unknown task: {task_name}")

    return env


def run_simulation(env, num_steps: int = 100):
    """Run simulation and collect data."""
    obs, info = env.reset(seed=42)

    history = {
        'time': [],
        'position': [],
        'attitude': [],
        'velocity': [],
        'reward': [],
    }

    for step in range(num_steps):
        # Simple control: small random actions
        action = np.random.uniform(-0.1, 0.1, env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)

        # Record history
        history['time'].append(step * env.dt if hasattr(env, 'dt') else step * 0.1)
        history['position'].append(env.vehicle.position.copy())
        history['attitude'].append(env.vehicle.attitude.copy())
        history['velocity'].append(env.vehicle.velocity.copy())
        history['reward'].append(reward)

        if terminated or truncated:
            break

    # Convert to numpy arrays
    for key in history:
        history[key] = np.array(history[key])

    return history


def visualize_task(task_name: str, save_fig: bool = False):
    """Visualize a single task with full rendering."""
    print(f"\n{'=' * 60}")
    print(f"Visualizing: {task_name.upper()}")
    print(f"{'=' * 60}")

    # Create environment
    try:
        env = create_demo_env(task_name)
    except Exception as e:
        print(f"Error creating environment for {task_name}: {e}")
        return

    # Run simulation
    print("Running simulation...")
    history = run_simulation(env, num_steps=100)
    print(f"  Collected {len(history['time'])} steps")

    # Get visualizer
    viz = get_task_visualizer(task_name)
    print(f"  Using visualizer: {viz.__class__.__name__}")

    # Create components
    vehicle_renderer = VehicleRenderer()
    ocean_renderer = OceanRenderer()
    metrics_panel = MetricsPanel()

    # Update vehicle trajectory
    for pos in history['position']:
        vehicle_renderer.update(pos)

    # Update metrics
    for i, t in enumerate(history['time']):
        metrics_panel.update(
            time=t,
            position=history['position'][i],
            velocity=history['velocity'][i],
            reward=history['reward'][i]
        )

    # Create figure with 2x3 layout
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle(f'Gym-Ocean Visualization: {task_name.replace("_", " ").title()}',
                 fontsize=14, fontweight='bold')

    # 3D View
    ax3d = fig.add_subplot(231, projection='3d')
    ax3d.set_title('3D View')

    # Top View (XY)
    ax_top = fig.add_subplot(232)
    ax_top.set_title('Top View (XY)')
    ax_top.set_xlabel('X [m]')
    ax_top.set_ylabel('Y [m]')
    ax_top.set_aspect('equal')

    # Side View (XZ)
    ax_side = fig.add_subplot(233)
    ax_side.set_title('Side View (XZ)')
    ax_side.set_xlabel('X [m]')
    ax_side.set_ylabel('Z [m]')

    # Info Panel
    ax_info = fig.add_subplot(234)
    ax_info.set_title('Task Info')

    # Position Metrics
    ax_pos = fig.add_subplot(235)
    ax_pos.set_title('Position History')

    # Reward Metrics
    ax_reward = fig.add_subplot(236)
    ax_reward.set_title('Reward History')

    # Get current state
    current_pos = history['position'][-1]
    current_att = history['attitude'][-1]
    current_vel = history['velocity'][-1]

    # Get bounds for ocean renderer
    bounds = viz.get_bounds(env)
    if bounds is None:
        # Default bounds based on trajectory
        x_range = [history['position'][:, 0].min() - 20, history['position'][:, 0].max() + 20]
        y_range = [history['position'][:, 1].min() - 20, history['position'][:, 1].max() + 20]
        z_range = [history['position'][:, 2].min() - 10, 5]
        bounds = {'x': tuple(x_range), 'y': tuple(y_range), 'z': tuple(z_range)}

    # === Draw 3D View ===
    try:
        # Draw water surface
        ocean_renderer.draw_water_surface_3d(ax3d, bounds)

        # Draw task elements
        viz.draw_3d(ax3d, env)

        # Draw vehicle
        vehicle_renderer.draw_3d(ax3d, current_pos, current_att, current_vel)

        ax3d.set_xlabel('X [m]')
        ax3d.set_ylabel('Y [m]')
        ax3d.set_zlabel('Z [m]')
        ax3d.legend(loc='upper left', fontsize=8)
    except Exception as e:
        ax3d.text(0.5, 0.5, 0.5, f'Error: {e}', ha='center')
        print(f"  Warning: 3D view error - {e}")

    # === Draw Top View ===
    try:
        viz.draw_top_view(ax_top, env)
        vehicle_renderer.draw_top_view(ax_top, current_pos, current_att, current_vel)
        ax_top.legend(loc='upper right', fontsize=8)
        ax_top.grid(True, alpha=0.3)
    except Exception as e:
        ax_top.text(0.5, 0.5, f'Error: {e}', ha='center', transform=ax_top.transAxes)
        print(f"  Warning: Top view error - {e}")

    # === Draw Side View ===
    try:
        viz.draw_side_view(ax_side, env)
        vehicle_renderer.draw_side_view(ax_side, current_pos, current_att, current_vel)
        ax_side.grid(True, alpha=0.3)
    except Exception as e:
        ax_side.text(0.5, 0.5, f'Error: {e}', ha='center', transform=ax_side.transAxes)
        print(f"  Warning: Side view error - {e}")

    # === Draw Info Panel ===
    try:
        viz.draw_info_panel(ax_info, env)
    except Exception as e:
        ax_info.axis('off')
        ax_info.text(0.5, 0.5, f'Error: {e}', ha='center', transform=ax_info.transAxes)
        print(f"  Warning: Info panel error - {e}")

    # === Draw Metrics ===
    try:
        metrics_panel.draw_position(ax_pos, component='all')
    except Exception as e:
        ax_pos.text(0.5, 0.5, f'Error: {e}', ha='center', transform=ax_pos.transAxes)
        print(f"  Warning: Position metrics error - {e}")

    try:
        metrics_panel.draw_rewards(ax_reward, show_cumulative=True)
    except Exception as e:
        ax_reward.text(0.5, 0.5, f'Error: {e}', ha='center', transform=ax_reward.transAxes)
        print(f"  Warning: Reward metrics error - {e}")

    plt.tight_layout()

    if save_fig:
        filename = f'visualization_{task_name}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"  Saved to: {filename}")

    env.close()
    return fig


def demo_all_tasks():
    """Demo all available task visualizers."""
    tasks = list_task_visualizers()
    print(f"\nAvailable task visualizers: {tasks}")

    for task in tasks:
        try:
            fig = visualize_task(task, save_fig=True)
            plt.show(block=False)
            plt.pause(1)
        except Exception as e:
            print(f"Error visualizing {task}: {e}")

    print("\n" + "=" * 60)
    print("All tasks visualized!")
    print("=" * 60)
    plt.show()


def demo_single_task(task_name: str):
    """Demo a single task."""
    if task_name not in list_task_visualizers():
        print(f"Unknown task: {task_name}")
        print(f"Available tasks: {list_task_visualizers()}")
        return

    fig = visualize_task(task_name, save_fig=True)
    plt.show()


def demo_interactive():
    """Interactive demo with realtime updates."""
    print("\n" + "=" * 60)
    print("Interactive Visualization Demo")
    print("=" * 60)

    task_name = 'path_following'
    print(f"Task: {task_name}")

    # Create environment
    env = create_demo_env(task_name)
    obs, info = env.reset(seed=42)

    # Create visualizer and components
    viz = get_task_visualizer(task_name)
    vehicle_renderer = VehicleRenderer()
    metrics_panel = MetricsPanel()

    # Setup interactive figure
    plt.ion()
    fig = plt.figure(figsize=(14, 8))

    ax3d = fig.add_subplot(221, projection='3d')
    ax_top = fig.add_subplot(222)
    ax_info = fig.add_subplot(223)
    ax_metrics = fig.add_subplot(224)

    print("Running interactive simulation (100 steps)...")
    print("Close the window to stop.")

    try:
        for step in range(100):
            # Random action
            action = np.random.uniform(-0.1, 0.1, env.action_space.shape)
            obs, reward, terminated, truncated, step_info = env.step(action)

            # Update data
            pos = env.vehicle.position
            att = env.vehicle.attitude
            vel = env.vehicle.velocity
            vehicle_renderer.update(pos)
            metrics_panel.update(step * 0.1, pos, vel, reward)

            # Update visualization every 5 steps
            if step % 5 == 0:
                for ax in [ax3d, ax_top, ax_info, ax_metrics]:
                    ax.clear()

                # Draw
                viz.draw_3d(ax3d, env)
                vehicle_renderer.draw_3d(ax3d, pos, att, vel)
                ax3d.set_title(f'3D View (Step {step})')

                viz.draw_top_view(ax_top, env)
                vehicle_renderer.draw_top_view(ax_top, pos, att, vel)
                ax_top.set_title('Top View')
                ax_top.set_aspect('equal')

                viz.draw_info_panel(ax_info, env)

                metrics_panel.draw_position(ax_metrics, component='all')

                plt.tight_layout()
                plt.pause(0.05)

            if terminated or truncated:
                print(f"Episode ended at step {step}")
                break

    except KeyboardInterrupt:
        print("\nStopped by user")

    plt.ioff()
    env.close()
    print("Done!")


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("Gym-Ocean Visualization System Demo")
    print("=" * 60)
    print(f"Available visualizers: {list_task_visualizers()}")

    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg == 'all':
            demo_all_tasks()
        elif arg == 'interactive':
            demo_interactive()
        else:
            demo_single_task(arg)
    else:
        # Default: show path_following
        print("\nUsage: python visualization_demo.py [task_name|all|interactive]")
        print("\nRunning default demo (path_following)...")
        demo_single_task('path_following')


if __name__ == "__main__":
    main()
