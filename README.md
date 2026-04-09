# Gym-Ocean

A Gymnasium environment for underwater vehicle (AUV) navigation and control using reinforcement learning.

`gym_ocean/` 负责环境、Gym 接口与通用基础能力；训练、评估与算法实现统一位于根目录 `algorithms/`。

## Features

- **10 Task Environments**: Path following, trajectory tracking, terrain following, hover, docking, data collection, tidal navigation, waypoint navigation, depth tracking, target tracking
- **Multiple AUV Models**: NTNU, Remus100, TT-AUV
- **Ocean Environment**: Ocean currents, eddies, turbulence, bathymetric terrain
- **Terrain Integration**: GEBCO bathymetric data support
- **Flexible Configuration**: YAML-based configuration system
- **Gymnasium Compatible**: Standard Gymnasium interface
- **Research Workflow**: Baseline RL, Safe RL, Residual RL, PINN entry points in `algorithms/`

## Installation

```bash
pip install -e .
pip install -e ".[dev]"
pip install -e ".[training]"
```

## Quick Start

```python
import gymnasium as gym
import gym_ocean

# Method 1: Using registered environments
env = gym.make('Ocean-PathFollowing-v0')

# Method 2: Recommended factory
env = gym_ocean.make('path_following/curriculum/beginner')

# Training loop
obs, info = env.reset()
for _ in range(1000):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        obs, info = env.reset()

env.close()
```

## Project Structure

```
gym_ocean/
├── environment/   # Ocean environment models (currents, terrain)
├── envs/          # Gymnasium task environments and wrappers
├── vehicles/      # Vehicle dynamics models
├── utils/         # Utilities
└── config/        # YAML configuration files

algorithms/
├── baseline/      # PPO/SAC baselines, validation, evaluation
├── safe_rl/       # Safe RL training and evaluation
├── residual_rl/   # Residual RL experiments
└── pinn/          # PINN-related training and evaluation
```

## Documentation

See `documents/` for detailed documentation on:
- Architecture and design decisions
- Task definitions
- Vehicle models
- Configuration system
- Development guides

Key references:
- `documents/architecture/04_envs.md`
- `documents/guides/06_developer_guide.md`
- `documents/guides/testing_guide.md`

## Research Entry Points

```bash
python algorithms/baseline/validate_env.py --config path_following/curriculum/beginner
python algorithms/baseline/train.py --scenario path_following/curriculum/beginner
python algorithms/baseline/evaluate.py --model <model_path> --scenario path_following/curriculum/beginner
python algorithms/safe_rl/train_omnisafe.py --help
```

## Citation

```bibtex
@software{gym_ocean2025,
  title={Gym-Ocean: A Gymnasium Environment for AUV Navigation},
  author={Wang, Zihao and others},
  year={2025}
}
```

## License

MIT License
