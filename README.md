# Gym-Ocean

A Gymnasium environment for underwater vehicle (AUV) navigation and control using reinforcement learning.

## Installation

```bash
pip install -e .
```

## Quick Start

```python
import gymnasium as gym

env = gym.make('gym_ocean/Ocean-PathFollowing-beginner-v0')
obs, info = env.reset()

for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```
