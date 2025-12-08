"""
Data Collection Visualization Demo.

Demonstrates the new visualization components:
1. EpisodeRecorder - Record episode data for offline visualization
2. ModelRenderer - Render 3D AUV models
3. DataCollectionVisualizer - Enhanced visualization with trajectory and waypoints

Usage:
    python examples/data_collection_viz_demo.py
    python examples/data_collection_viz_demo.py --frames  # Generate video frames
    python examples/data_collection_viz_demo.py --preview 50  # Preview specific frame
"""

import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from gym_ocean.visualization import (
    EpisodeRecorder,
    ModelRenderer,
    DataCollectionVisualizer,
    get_angles_from_trajectory,
)


def create_mock_episode(n_steps: int = 200, n_nodes: int = 10, seed: int = 42) -> EpisodeRecorder:
    """
    Create mock episode data simulating data collection task.

    This simulates an AUV navigating between sensor nodes.
    """
    np.random.seed(seed)

    recorder = EpisodeRecorder()

    # Environment parameters
    border = np.array([200.0, 200.0, 100.0])
    step_size = 1.0
    collection_radius = 15.0

    # Generate sensor nodes
    lambda_options = [4, 6, 9, 12]
    sensor_nodes = []
    for _ in range(n_nodes):
        pos = np.array([
            np.random.uniform(20, border[0] - 20),
            np.random.uniform(20, border[1] - 20),
            np.random.uniform(15, 50),
        ])
        sensor_nodes.append({
            'position': pos.tolist(),
            'lambda_rate': int(np.random.choice(lambda_options)),
            'buffer_capacity': 5000.0,
        })

    # Setup metadata
    recorder.metadata = {
        'episode': 1,
        'task_name': 'data_collection',
        'step_size': step_size,
        'border': border.tolist(),
        'sensor_nodes': sensor_nodes,
        'n_nodes': n_nodes,
        'collection_radius': collection_radius,
    }

    # Target sequence
    target_sequence = [2, 5, 8, 1, 7, 3]

    # Simulation
    current_pos = np.array([30.0, 30.0, 25.0])
    current_time = 0.0
    target_idx = 0

    from gym_ocean.visualization.components.recorder import EpisodeFrame

    for step in range(n_steps):
        # Current target
        if target_idx < len(target_sequence):
            node_idx = target_sequence[target_idx]
            target_pos = np.array(sensor_nodes[node_idx]['position'])
        else:
            target_pos = current_pos + np.random.randn(3) * 10
            target_pos = np.clip(target_pos, [10, 10, 10], border - 10)
            node_idx = -1

        # Move towards target
        direction = target_pos - current_pos
        distance = np.linalg.norm(direction)
        if distance > 0:
            direction = direction / distance

        speed = 1.5 + 0.5 * np.sin(step * 0.1)
        move = direction * speed * step_size + np.random.randn(3) * 0.2
        new_pos = np.clip(current_pos + move, [5, 5, 10], border - 5)

        # Attitude from movement
        dx, dy, dz = move
        yaw = np.arctan2(dy, dx)
        pitch = np.arctan2(-dz, np.sqrt(dx**2 + dy**2))
        attitude = np.array([0.0, pitch, yaw])

        # Frame data
        frame = EpisodeFrame(
            time=current_time,
            step=step,
            position=new_pos.copy(),
            velocity=np.array([speed, 0.0, 0.0]),
            attitude=attitude,
            angular_velocity=np.zeros(3),
            state=np.concatenate([new_pos, attitude, [speed, 0, 0], np.zeros(3)]),
            action=np.array([0.5, direction[1] * 0.5, direction[2] * 0.5]),
            current_velocity=np.array([0.1 * np.sin(step * 0.05), 0.05 * np.cos(step * 0.03), 0.0]),
            task_info={
                'target_node': node_idx,
                'collection_count': target_idx,
            },
            reward=-distance / 100.0,
        )

        # Check collection
        if target_idx < len(target_sequence):
            if np.linalg.norm(new_pos - target_pos) < collection_radius:
                frame.task_info['collected'] = True
                frame.task_info['data_collected'] = np.random.uniform(500, 2000)
                frame.reward = 10.0
                target_idx += 1

        recorder.frames.append(frame)
        current_pos = new_pos
        current_time += step_size

    # Finalize
    recorder.metadata['total_steps'] = n_steps
    recorder.metadata['total_time'] = current_time
    recorder.metadata['success'] = target_idx >= len(target_sequence)
    recorder.metadata['collection_events'] = recorder.get_collection_waypoints()

    return recorder


class MockEnv:
    """Mock environment for visualization."""
    def __init__(self, recorder: EpisodeRecorder):
        self._border_x = recorder.metadata['border'][0]
        self._border_y = recorder.metadata['border'][1]
        self._border_z = recorder.metadata['border'][2]
        self._collection_radius = recorder.metadata.get('collection_radius', 15.0)
        self._n_nodes = recorder.metadata['n_nodes']
        self._max_collections = 5
        self._collection_count = len(recorder.get_collection_waypoints())
        self._overflow_count = 0
        self._sensor_nodes = []
        self._target_node_idx = 0
        self.vehicle = None


def demo_2d(recorder: EpisodeRecorder, frame_idx: int = -1) -> plt.Figure:
    """2D top view visualization demo."""
    print("\n>>> 2D Top View Demo")

    viz = DataCollectionVisualizer()
    viz.set_recorder(recorder)
    env = MockEnv(recorder)

    if frame_idx < 0:
        frame_idx = recorder.num_frames - 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Top view
    ax1 = axes[0]
    viz.draw_top_view(ax1, env, frame_idx=frame_idx)
    ax1.set_xlabel('X [m]')
    ax1.set_ylabel('Y [m]')
    ax1.set_title(f'Data Collection - Top View (t={recorder.frames[frame_idx].time:.0f}s)')
    ax1.set_aspect('equal')

    # Collection progress
    ax2 = axes[1]
    times = recorder.times
    collection_indices = recorder.get_collection_indices()
    progress = np.zeros(len(times))
    for idx in collection_indices:
        progress[idx:] += 1

    ax2.plot(times, progress, 'g-', linewidth=2, label='Collections')
    ax2.axhline(y=5, color='r', linestyle='--', alpha=0.5, label='Target')
    for idx in collection_indices:
        ax2.axvline(x=times[idx], color='g', alpha=0.3)
    ax2.set_xlabel('Time [s]')
    ax2.set_ylabel('Collections')
    ax2.set_title('Collection Progress')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def demo_3d(recorder: EpisodeRecorder, frame_idx: int = -1, use_model: bool = True) -> plt.Figure:
    """3D visualization demo with optional AUV model."""
    print(f"\n>>> 3D View Demo (model={'ON' if use_model else 'OFF'})")

    viz = DataCollectionVisualizer()
    viz.set_recorder(recorder)
    env = MockEnv(recorder)

    if frame_idx < 0:
        frame_idx = recorder.num_frames - 1

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    viz.draw_3d(ax, env, frame_idx=frame_idx, use_3d_model=use_model)

    ax.view_init(elev=25, azim=135)
    border = recorder.metadata['border']
    ax.set_xlim(0, border[0])
    ax.set_ylim(0, border[1])
    ax.set_zlim(-border[2], 10)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Depth [m]')
    ax.set_title(f'Data Collection - 3D View (t={recorder.frames[frame_idx].time:.0f}s)')

    plt.tight_layout()
    return fig


def demo_model_renderer() -> plt.Figure:
    """Standalone 3D model rendering demo."""
    print("\n>>> Model Renderer Demo")

    renderer = ModelRenderer()

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Multiple AUVs
    configs = [
        (np.array([50, 50, -20]), np.array([0, 0, 0]), '#006FBF'),
        (np.array([100, 80, -30]), np.array([0, 0, np.pi/4]), '#BF006F'),
        (np.array([150, 120, -25]), np.array([0, 0.2, np.pi/2]), '#00BF6F'),
    ]

    for pos, att, color in configs:
        renderer.draw_auv(ax, pos, att, color=color, border=np.array([200, 200, 100]))
        yaw = att[2]
        ax.quiver(pos[0], pos[1], pos[2],
                  15*np.cos(yaw), 15*np.sin(yaw), 0,
                  color=color, arrow_length_ratio=0.3, alpha=0.8)

    ax.set_xlim(0, 200)
    ax.set_ylim(0, 200)
    ax.set_zlim(-60, 10)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_zlabel('Depth [m]')
    ax.set_title('3D AUV Model Rendering')
    ax.view_init(elev=20, azim=135)

    plt.tight_layout()
    return fig


def generate_frames(recorder: EpisodeRecorder, output_dir: str, speed: int = 5) -> str:
    """Generate video frames."""
    print(f"\n>>> Generating frames (speed={speed}x)")

    viz = DataCollectionVisualizer()
    viz.set_recorder(recorder)
    env = MockEnv(recorder)

    os.makedirs(output_dir, exist_ok=True)

    total = recorder.num_frames
    indices = range(0, total, speed)
    n_frames = len(list(indices))

    print(f"    Generating {n_frames} frames...")

    for i, frame_idx in enumerate(indices):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111)

        viz.draw_top_view(ax, env, frame_idx=frame_idx)
        ax.set_title(f'Data Collection (t={recorder.frames[frame_idx].time:.0f}s)')
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')

        plt.tight_layout()
        plt.savefig(f'{output_dir}/frame_{i:04d}.png', dpi=150)
        plt.close(fig)

        if (i + 1) % 10 == 0:
            print(f"    {i + 1}/{n_frames} frames done")

    print(f"    Frames saved to {output_dir}/")
    print(f"    Create video: ffmpeg -framerate 20 -i {output_dir}/frame_%04d.png -c:v libx264 output.mp4")

    return output_dir


def main():
    parser = argparse.ArgumentParser(description='Data Collection Visualization Demo')
    parser.add_argument('--preview', type=int, default=-1, help='Preview frame index')
    parser.add_argument('--frames', action='store_true', help='Generate video frames')
    parser.add_argument('--no-model', action='store_true', help='Disable 3D model')
    parser.add_argument('--output', type=str, default='demo_output', help='Output directory')
    args = parser.parse_args()

    print("=" * 60)
    print("Data Collection Visualization Demo")
    print("=" * 60)

    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    # Create mock data
    print("\n>>> Creating mock episode data...")
    recorder = create_mock_episode(n_steps=200, n_nodes=10)
    print(f"    Frames: {recorder.num_frames}")
    print(f"    Duration: {recorder.duration:.1f}s")
    print(f"    Collections: {len(recorder.get_collection_waypoints())}")

    # Save
    recorder.save(output_dir / 'episode.pkl')
    print(f"    Saved: {output_dir / 'episode.pkl'}")

    frame_idx = args.preview if args.preview >= 0 else -1

    if args.frames:
        generate_frames(recorder, str(output_dir / 'frames'))
    else:
        # 2D demo
        fig_2d = demo_2d(recorder, frame_idx)
        fig_2d.savefig(output_dir / 'demo_2d.png', dpi=150)
        print(f"    Saved: {output_dir / 'demo_2d.png'}")

        # 3D demo
        fig_3d = demo_3d(recorder, frame_idx, use_model=not args.no_model)
        fig_3d.savefig(output_dir / 'demo_3d.png', dpi=150)
        print(f"    Saved: {output_dir / 'demo_3d.png'}")

        # Model demo
        fig_model = demo_model_renderer()
        fig_model.savefig(output_dir / 'demo_model.png', dpi=150)
        print(f"    Saved: {output_dir / 'demo_model.png'}")

        print("\n>>> Opening preview...")
        plt.show()

    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)


if __name__ == '__main__':
    main()
