# Gym-Ocean

A Gymnasium environment for underwater vehicle (AUV) navigation and control using reinforcement learning.

> **Note**: This package provides the environment only. For Safe RL and curriculum learning algorithms, see the [safe-curriculum-learning](https://github.com/yourusername/safe-curriculum-learning) project.

## Features

- **Multiple Tasks**: Path following, trajectory tracking, hover, docking, area coverage
- **Realistic AUV Models**: NTNU AUV, Remus100 with 6-DOF dynamics
- **Ocean Environment**: JONSWAP wave spectrum, ocean currents, eddies, turbulence
- **Terrain Integration**: GEBCO bathymetric data support
- **Flexible Configuration**: YAML-based configuration system
- **Gymnasium Compatible**: Standard Gymnasium interface

## Installation

```bash
pip install -e .
```

## GPU Support

This project supports GPU acceleration via PyTorch:

- **Apple Silicon (M1/M2/M3)**: Automatic MPS (Metal Performance Shaders) backend
- **NVIDIA GPUs**: CUDA support (requires CUDA-enabled PyTorch)
- **CPU Fallback**: Automatic fallback if GPU unavailable

Check your GPU setup:
```bash
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'MPS: {torch.backends.mps.is_available() if hasattr(torch.backends, \"mps\") else False}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

## TensorBoard Integration

All training scripts include TensorBoard logging for real-time monitoring:

```bash
# Start TensorBoard
./scripts/start_tensorboard.sh

# Or with custom settings
tensorboard --logdir=./algorithms/baseline/output --port=6006
```

Access at: **http://localhost:6006**

Training logs are automatically saved to `algorithms/*/output/*/logs/`

## Quick Start

```python
import gymnasium as gym
from gym_ocean import PathFollowingEnv

# Method 1: Using registered environments
env = gym.make('Ocean-PathFollowing-v0')

# Method 2: Direct instantiation
env = PathFollowingEnv()

# Method 3: With YAML config
from gym_ocean.config import Config
config = Config.from_yaml('path_following/curriculum/beginner')
env = PathFollowingEnv(env_config=config)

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
├── environment/      # Ocean environment models (currents, waves, terrain)
├── envs/            # Gymnasium environments
├── tasks/           # Task definitions (path following, hover, etc.)
├── vehicles/        # Vehicle models (NTNU, Remus100)
├── utils/           # Utilities (visualization, coordinate transforms)
└── config/          # YAML configuration files
```

## Related Projects

- **[safe-curriculum-learning](../safe-curriculum-learning/)**: Safe RL algorithms and curriculum learning for AUV navigation
  - Progressive Constraint Tightening (PCT)
  - Adaptive Tightening Rate (ATR)
  - FOCOPS, PPO-Lagrangian baselines
  - Experiment scripts for paper reproduction

## Documentation

See `documents/` for detailed documentation on:
- Architecture and design decisions
- Task definitions
- Vehicle models
- Configuration system
- Development guides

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
