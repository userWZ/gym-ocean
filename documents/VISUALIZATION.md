# Gym-Ocean Visualization System

## Overview

The Gym-Ocean library provides comprehensive visualization capabilities for AUV simulation, including real-time monitoring, 3D trajectory visualization, and performance analysis. The visualization system is designed to help researchers and developers understand AUV behavior, debug control algorithms, and analyze training performance.

## Features

### 1. Real-time Visualization (`utils/realtime_visualization.py`)

The real-time visualization system provides live monitoring of AUV simulation with multiple synchronized views:

#### Main Components:

- **3D Trajectory View**: Real-time 3D path visualization showing:
  - AUV current position (red marker)
  - Historical trajectory (blue line)
  - Reference path (green dashed line)
  - Obstacles (red semi-transparent spheres)
  - Waypoints (green triangles)

- **State Monitoring Panels**:
  - **Attitude**: Roll, pitch, yaw angles over time
  - **Velocity**: Linear velocities (u, v, w) in body frame
  - **Control Inputs**: Thrust, rudder, elevator commands
  - **Tracking Errors**: Cross-track and vertical errors
  - **Cumulative Reward**: Total reward accumulation

- **Performance Metrics Display**:
  - Episode count
  - Total reward
  - Collision count
  - Success rate
  - Average speed
  - Path progress percentage

#### Interactive Controls:

- **Pause/Resume**: Pause visualization at any time
- **Reset View**: Reset 3D camera to default position
- **Record**: Record simulation data for later playback

### 2. Static Visualization (`utils/visualization.py`)

Comprehensive post-simulation analysis tools:

- **3D Environment Plotting**: Complete scene visualization
- **Multi-trajectory Comparison**: Compare multiple runs
- **Time-series Analysis**: Detailed state evolution plots
- **Performance Metrics**: IAE calculation and comparison

### 3. Interactive Visualization (Optional - requires plotly)

Interactive 3D visualizations with:
- Rotatable/zoomable 3D views
- Hover information
- Exportable HTML dashboards

## Installation

Basic visualization (matplotlib only):
```bash
# Already included in base installation
pip install matplotlib numpy pandas
```

For interactive features:
```bash
pip install plotly
```

## Usage

### Quick Start

```python
import gymnasium as gym
import gym_ocean
from gym_ocean.utils.realtime_visualization import RealtimeVisualizer

# Create environment
env = gym.make('Ocean-beginner-v0')

# Initialize real-time visualizer
viz = RealtimeVisualizer(env)
viz.start()

# Run simulation
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()  # Your control policy here
    obs, reward, terminated, truncated, info = env.step(action)

    # Update visualization
    viz.update(obs, action, reward, info)

    if terminated or truncated:
        break

viz.stop()
```

### Using the Demo Script

Run the comprehensive demonstration:

```bash
# Basic static visualization
python examples/visualization_demo.py --static

# Real-time visualization
python examples/visualization_demo.py --realtime --episodes 3

# Interactive visualization (requires plotly)
python examples/visualization_demo.py --interactive

# Specific scenario
python examples/visualization_demo.py --scenario expert --realtime
```

### Advanced Usage

#### Custom Visualization with Data Collection

```python
from gym_ocean.utils.visualization import UnifiedVisualizer
import pandas as pd

# Create visualizer
viz = UnifiedVisualizer()

# Collect simulation data
data = {
    'Time': [],
    r'$N$': [], r'$E$': [], r'$D$': [],  # Position
    r'$\phi$': [], r'$\theta$': [], r'$\psi$': [],  # Attitude
    # ... more data fields
}

# Run simulation and collect data
# ... your simulation loop ...

# Convert to DataFrame
sim_df = pd.DataFrame(data)

# Generate complete analysis
axes = viz.plot_complete_simulation_analysis(env, sim_df)
```

#### Performance Monitoring During Training

```python
from gym_ocean.utils.realtime_visualization import PerformanceMonitor

# Create performance monitor
monitor = PerformanceMonitor(window_size=100)
monitor.setup_figure()

# During training loop
for episode in range(num_episodes):
    # Run episode
    total_reward, steps, success, collision = run_episode()

    # Update monitor
    monitor.update(total_reward, steps, success, collision)
```

## Visualization Modes

### 1. Development/Debugging Mode

Best for understanding AUV behavior and debugging control algorithms:

```python
# Use real-time visualization with pause capability
viz = RealtimeVisualizer(env, update_interval=100)
viz.start()
# Can pause at any time to inspect state
```

### 2. Training Analysis Mode

Best for monitoring RL training progress:

```python
# Use performance monitor
monitor = PerformanceMonitor()
monitor.setup_figure()
# Updates show moving averages and trends
```

### 3. Publication/Presentation Mode

Best for creating publication-quality figures:

```python
# Use static visualization with customization
from gym_ocean.utils.visualization import SimulationVisualizer

SimulationVisualizer.set_default_plot_style()
# Create individual plots with full control
ax = SimulationVisualizer.plot_attitude(sim_df)
ax.set_title("AUV Attitude Evolution")
plt.savefig("attitude.pdf", dpi=300)
```

## Customization

### Custom Color Schemes

```python
from cycler import cycler
import matplotlib.pyplot as plt

# Set custom colors
colors = cycler(color=['#1f77b4', '#ff7f0e', '#2ca02c'])
plt.rc('axes', prop_cycle=colors)
```

### Custom 3D View Settings

```python
# Adjust 3D view angle
viz.axes['3d'].view_init(elev=30, azim=45)

# Set axis limits
viz.axes['3d'].set_xlim([-100, 100])
viz.axes['3d'].set_ylim([-100, 100])
viz.axes['3d'].set_zlim([-50, 0])
```

### Export Options

```python
# Save static plots
plt.savefig('trajectory.png', dpi=150)

# Save interactive plots (requires plotly)
fig = viz.plot_interactive_3d_trajectory(env, sim_df)
fig.write_html('trajectory.html')

# Record simulation data
viz.toggle_recording()  # Start recording
# ... run simulation ...
viz.toggle_recording()  # Stop and save
```

## Troubleshooting

### Common Issues

1. **Visualization window doesn't appear**
   - Ensure matplotlib backend is set correctly
   - Try: `plt.switch_backend('TkAgg')`

2. **Slow performance**
   - Increase update interval: `RealtimeVisualizer(env, update_interval=200)`
   - Reduce history length: `RealtimeVisualizer(env, history_length=200)`

3. **Memory issues with long simulations**
   - Use bounded history: `deque(maxlen=1000)`
   - Clear old data periodically: `viz.reset()`

4. **Interactive features not working**
   - Install plotly: `pip install plotly`
   - Check browser compatibility for HTML exports

## Examples Gallery

### Example 1: Training Progress Dashboard
Shows episode rewards, success rates, and collision statistics over training.

### Example 2: 3D Path Comparison
Compares multiple trajectory attempts through the same obstacle field.

### Example 3: Control Analysis
Detailed view of control inputs and their effects on AUV state.

### Example 4: Sensor Visualization
Debug view showing sonar sensor readings and obstacle detection.

## Performance Tips

1. **For real-time visualization**:
   - Use lower update rates for complex scenarios
   - Disable unused plot panels
   - Use simpler rendering for obstacles

2. **For large datasets**:
   - Use data decimation for plotting
   - Plot every nth point: `data[::n]`
   - Use line simplification algorithms

3. **For publication figures**:
   - Use vector formats (PDF, SVG)
   - Increase DPI for raster formats
   - Use LaTeX rendering for labels

## API Reference

### RealtimeVisualizer

```python
class RealtimeVisualizer:
    def __init__(self, env, history_length=500, update_interval=50)
    def setup_figure()
    def update(obs, action, reward, info)
    def start()
    def stop()
    def reset()
    def toggle_pause()
    def toggle_recording()
```

### PerformanceMonitor

```python
class PerformanceMonitor:
    def __init__(self, window_size=100)
    def setup_figure()
    def update(episode_reward, episode_length, success, collision)
```

### UnifiedVisualizer

```python
class UnifiedVisualizer:
    def plot_complete_simulation_analysis(env, sim_df, show_plots=True)
    def plot_multi_simulation_comparison(env, sim_dfs, labels=None)
    def plot_interactive_3d_trajectory(env, sim_df)
    def create_interactive_dashboard(env, sim_dfs, labels=None)
```

## Future Enhancements

Planned features for future versions:

- VR/AR visualization support
- Real-time sensor data overlay
- Multi-agent visualization
- Web-based visualization server
- ROS integration for hardware-in-the-loop
- Video export capabilities
- Custom shader support for advanced rendering

## Contributing

To add new visualization features:

1. Extend the base visualizer classes
2. Follow the existing API patterns
3. Add examples to the demo script
4. Update this documentation

## License

Same as gym-ocean main package.