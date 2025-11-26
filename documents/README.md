# Gym-Ocean Examples

This directory contains example scripts demonstrating how to use gym-ocean.

## Files

### basic_usage.py
Basic usage examples covering:
- Legacy PathColav3d environment
- New AUV class usage
- Navigation components
- Task system
- **NEW**: Task-based environments

**Run:**
```bash
cd /Users/wangzihao/Projects/gym_ocean
python3 examples/basic_usage.py
```

### task_environments_demo.py ✨ NEW
Comprehensive demo of the new Task × Scenario environment registration system:
- All available task environments (PathFollowing, ObstacleAvoidance, EnergyEfficiency)
- Task × Scenario matrix combinations
- Task comparison on same scenario
- Programmatic task selection

**Run:**
```bash
cd /Users/wangzihao/Projects/gym_ocean
python3 examples/task_environments_demo.py
```

### control_methods_demo.py ✨ NEW
Complete guide to implementing control methods for solving tasks:
- **Classical control**: PID controller, LOS guidance
- **Reinforcement learning**: PPO training and evaluation
- **Hybrid methods**: Combining traditional control with RL
- Performance comparison and best practices

**Run:**
```bash
cd /Users/wangzihao/Projects/gym_ocean
python3 examples/control_methods_demo.py
```

**Note**: For RL demos, install `stable-baselines3`:
```bash
pip install stable-baselines3[extra]
```

### ocean_current_demo.py
Demonstrates ocean current simulation:
- SimpleCurrent and JONSWAPCurrent
- Effect on vehicle dynamics

**Run:**
```bash
cd /Users/wangzihao/Projects/gym_ocean
python3 examples/ocean_current_demo.py
```

### render_demo.py
Visualization examples:
- Real-time 3D rendering
- RGB array capture for video recording

**Run:**
```bash
cd /Users/wangzihao/Projects/gym_ocean
python3 examples/render_demo.py
```

## Task-based Environments 🎯

Each task type is now available as a separate Gymnasium environment!

### Available Task Environments

**Task-only (with default 'beginner' scenario):**
- `gym_ocean/Ocean-PathFollowing-v0`
- `gym_ocean/Ocean-ObstacleAvoidance-v0`
- `gym_ocean/Ocean-EnergyEfficiency-v0`

**Task × Scenario combinations:**
- `gym_ocean/Ocean-{TaskName}-{scenario}-v0`
- Example: `gym_ocean/Ocean-PathFollowing-expert-v0`

**Available scenarios:** beginner, intermediate, proficient, advanced, expert, moving_linear, energy_efficient, horizontal

### Quick Start

```python
import gymnasium as gym

# Create a PathFollowing task environment
env = gym.make('gym_ocean/Ocean-PathFollowing-v0')

# Or with specific scenario
env = gym.make('gym_ocean/Ocean-ObstacleAvoidance-intermediate-v0')

# Run episode
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
env.close()
```

## More Examples (Coming Soon)

- Training with PPO/SAC/TD3
- Custom task creation
- Multi-vehicle coordination
- Curriculum learning

