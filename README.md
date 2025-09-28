# gym-ocean

A Gymnasium-compatible reinforcement learning environment for training Autonomous Underwater Vehicles (AUVs) in 3D path following and obstacle avoidance tasks.

## Features

- **3D AUV Dynamics**: Complete 6-DOF underwater vehicle simulation
- **Path Following**: Support for complex 3D path tracking tasks
- **Obstacle Avoidance**: Dynamic and static obstacle detection using sonar sensors
- **Ocean Currents**: Realistic ocean current modeling and disturbances
- **Energy Management**: Power consumption modeling and energy efficiency optimization
- **Multiple Scenarios**: Progressive difficulty levels from beginner to expert
- **Visualization**: Real-time 3D visualization of AUV, path, and obstacles

## Installation

### From Source (Recommended)

```bash
# Clone the repository
git clone https://github.com/yourusername/gym-ocean.git
cd gym-ocean

# Install in development mode
pip install -e .
```

### Install Dependencies Only

```bash
pip install -r requirements.txt
```

### For Training with RL Algorithms

```bash
# Install with training extras (includes stable-baselines3, torch, etc.)
pip install -e ".[training]"
```

## Quick Start

### Basic Usage

```python
import gymnasium as gym
import gym_ocean

# Create environment
env = gym.make('OceanPathColav-v0')

# Run a single episode
obs, info = env.reset()
done = False

while not done:
    # Your agent policy here (random action for demonstration)
    action = env.action_space.sample()

    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

env.close()
```

### Using Different Scenarios

```python
# Beginner scenario (no obstacles, no currents)
env = gym.make('OceanPathColav-beginner-v0')

# Intermediate scenario (some obstacles, weak currents)
env = gym.make('OceanPathColav-intermediate-v0')

# Expert scenario (many obstacles, strong currents)
env = gym.make('OceanPathColav-expert-v0')
```

### Custom Configuration

```python
from gym_ocean import PathColav3d
from gym_ocean.config import get_default_config

# Get default configuration
config = get_default_config()

# Modify configuration
config['enable_energy_constraint'] = False  # Disable energy constraints
config['max_t_steps'] = 3000  # Increase episode length
config['sensor_suite'] = [20, 20]  # Higher resolution sensors

# Create environment with custom config
env = PathColav3d(env_config=config, scenario='proficient')
```

## Environment Details

### Observation Space

The environment provides a 252-dimensional observation vector containing:
- **AUV State** (12 dims): Position, velocity, attitude, angular velocity
- **Path Errors** (2 dims): Heading error, pitch error
- **Sensor Data** (237 dims): 15×15 sonar array readings
- **Energy State** (3 dims): Current power, total energy, efficiency (optional)

### Action Space

3-dimensional continuous action vector:
- **Thrust** [0, 1]: Forward propulsion
- **Rudder** [-1, 1]: Horizontal steering
- **Elevator** [-1, 1]: Vertical steering

### Reward Structure

Multi-objective reward function balancing:
- Path following accuracy
- Obstacle avoidance
- Motion stability
- Control efficiency
- Energy consumption (optional)

## Visualization

### Real-time Visualization

```python
# Run interactive visualization
python utils/interactive_visualization.py

# Visualize ocean environment
python utils/ocean_visualization.py

# Analyze energy consumption
python utils/energy_analysis.py
```

### Plotting Trajectory

```python
from gym_ocean.utils.visualization import plot_3d_environment

# After running an episode
plot_3d_environment(env.path, env.obstacles, show_waypoints=True)
```

## Training Example

```python
from stable_baselines3 import PPO

# Create environment
env = gym.make('OceanPathColav-v0')

# Initialize PPO agent
model = PPO('MlpPolicy', env, verbose=1)

# Train
model.learn(total_timesteps=1000000)

# Save model
model.save("auv_ppo_model")

# Test trained model
obs, _ = env.reset()
for _ in range(1000):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env.step(action)
    if done:
        obs, _ = env.reset()
```

## Project Structure

```
gym_ocean/
├── envs/              # Environment implementations
│   ├── pathcolav3d.py # Main environment class
│   └── scenarios.py   # Scenario configurations
├── objects/           # Physical objects
│   ├── auv3d.py      # AUV dynamics model
│   ├── obstacle3d.py # Obstacle models
│   └── path3d.py     # Path representations
├── utils/            # Utilities
│   ├── visualization.py # Visualization tools
│   └── controllers.py   # Control algorithms
└── config.py         # Configuration system
```

## Documentation

For detailed documentation, see the `documents/` directory:
- `GYM_ENVIRONMENT_DOCUMENTATION.md`: Complete environment documentation
- `GYMNASIUM_ENVIRONMENT_REGISTRATION_GUIDE.md`: Registration guide

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this environment in your research, please cite:

```bibtex
@software{gym_ocean,
  title = {gym-ocean: A Gymnasium Environment for Underwater Vehicle Navigation},
  author = {Wang Zihao},
  year = {2024},
  url = {https://github.com/yourusername/gym-ocean}
}
```

## Contact

For questions or issues, please open an issue on GitHub or contact the maintainer.