# Residual RL Baseline Quality Report

| Task | Difficulty | Controller | Status | Return | Unsafe | Key issues |
|------|------------|------------|--------|--------|--------|------------|
| path_following | calm | pid | ready | 394.30 | 0.0% | - |
| path_following | moderate | pid | ready | 163.11 | 0.0% | - |
| path_following | rough | pid | ready | 96.46 | 0.0% | - |
| hover | calm | hover_pid | ready | 1943.83 | 0.0% | - |
| hover | moderate | hover_pid | ready | 2145.89 | 0.0% | - |
| hover | rough | hover_pid | needs_tuning | 303.90 | 66.7% | unsafe termination rate 66.7% > 5% |
| trajectory_tracking | calm | trajectory_tracking | ready | -2257.62 | 0.0% | - |
| trajectory_tracking | moderate | trajectory_tracking | ready | -2618.93 | 0.0% | - |
| trajectory_tracking | rough | trajectory_tracking | needs_tuning | 0.00 | 66.7% | unsafe termination rate 66.7% > 5% |
| terrain_following | calm | los_pid | ready | -713.59 | 0.0% | - |
| terrain_following | moderate | los_pid | ready | -437.86 | 0.0% | - |
| terrain_following | rough | los_pid | ready | -317.87 | 0.0% | - |

## Interpretation

- `ready`: 当前 classical baseline 可作为 Residual RL prior。
- `needs_tuning`: 先调 baseline，再进入 residual 训练。
- `stress_test`: 保留为压力测试，可用于分析失败模式，但不直接支撑主结论。
