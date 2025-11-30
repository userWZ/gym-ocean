# Safe RL Experiments for AUV Navigation

This directory contains the implementation of PPO-Lagrangian for safe autonomous underwater vehicle (AUV) navigation.

## Overview

The goal is to train an AUV controller that:
1. **Maximizes task performance** (path following, reaching goals)
2. **Satisfies safety constraints** (collision avoidance, velocity limits, attitude bounds)

We use the **PPO-Lagrangian** algorithm, which extends PPO with Lagrangian relaxation for constraint handling.

## Directory Structure

```
experiments/safe_rl/
├── algorithms/
│   ├── __init__.py
│   ├── ppo_lagrangian.py    # PPO-Lagrangian implementation
│   └── buffer.py            # Rollout buffer with cost tracking
├── configs/
│   └── default.yaml         # Default experiment configuration
├── analysis/
│   ├── __init__.py
│   ├── plot_results.py      # Training curve visualization
│   └── compare_methods.py   # Method comparison utilities
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
└── README.md                # This file
```

## Quick Start

### Training

```bash
# Train with default configuration
python experiments/safe_rl/train.py --config configs/default.yaml

# Train with custom seed
python experiments/safe_rl/train.py --config configs/default.yaml --seed 123

# Train for fewer timesteps (quick test)
python experiments/safe_rl/train.py --config configs/default.yaml --total_timesteps 50000
```

### Evaluation

```bash
# Evaluate trained model
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt

# Evaluate with rendering
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --render

# Evaluate with more episodes
python experiments/safe_rl/evaluate.py --model results/xxx/best_model.pt --n_episodes 50 --verbose
```

### Analysis

```bash
# Plot training curves
python experiments/safe_rl/analysis/plot_results.py --log_dir results/xxx

# Compare multiple experiments
python experiments/safe_rl/analysis/plot_results.py --log_dir results/exp1 results/exp2 --labels "Exp1" "Exp2"

# Compare with baseline
python experiments/safe_rl/analysis/compare_methods.py --model results/xxx/best_model.pt --baseline pid
```

## Configuration

The configuration file (`configs/default.yaml`) contains:

### Environment Settings
- `task`: Task type (`path_following`, `obstacle_avoidance`, etc.)
- `scenario`: Difficulty level (`beginner`, `intermediate`, `expert`)

### Constraint Settings
- `collision.safety_distance`: Minimum distance to obstacles (m)
- `velocity.max_linear`: Maximum linear velocity (m/s)
- `velocity.max_angular`: Maximum angular velocity (rad/s)
- `attitude.max_roll`: Maximum roll angle (degrees)
- `attitude.max_pitch`: Maximum pitch angle (degrees)

### Cost Settings
- `cost_limit`: Per-episode cost budget (constraint threshold)
- `weights`: Relative importance of different constraint violations

### Algorithm Settings
- PPO hyperparameters (learning rate, clip range, etc.)
- Lagrangian settings (multiplier initialization, learning rate)
- Network architecture (hidden dimensions, activation)

### Training Settings
- `total_timesteps`: Total training timesteps
- `n_steps`: Steps per rollout
- `eval_freq`: Evaluation frequency
- `save_freq`: Checkpoint save frequency

## PPO-Lagrangian Algorithm

### Objective

The algorithm solves the constrained optimization problem:

```
max_π J(π)  s.t.  Jc(π) ≤ d
```

Where:
- `J(π)`: Expected cumulative reward
- `Jc(π)`: Expected cumulative cost
- `d`: Cost limit (constraint threshold)

### Lagrangian Relaxation

We convert this to an unconstrained problem using Lagrangian relaxation:

```
max_π min_λ≥0  L(π, λ) = J(π) - λ(Jc(π) - d)
```

The policy is updated to maximize `L`, while `λ` (Lagrange multiplier) is updated via gradient ascent on the constraint violation.

### Key Components

1. **Actor-Critic Network**: Shared backbone with separate heads for:
   - Policy (action distribution)
   - Value function (reward prediction)
   - Cost value function (cost prediction)

2. **Rollout Buffer**: Stores transitions with both reward and cost, computes GAE for both.

3. **Lagrange Multiplier**: Automatically adjusts to enforce constraints:
   - Increases when cost exceeds limit
   - Decreases when cost is below limit

## Constraints

| Constraint | Threshold | Cost Weight |
|------------|-----------|-------------|
| Collision | d < 3m | 1.0 |
| Linear Velocity | v > 3 m/s | 0.5 |
| Roll Angle | \|φ\| > 30° | 0.5 |
| Pitch Angle | \|θ\| > 45° | 0.5 |
| Energy | P > 150W | 0.3 |

## Output

Training produces the following outputs in the results directory:

```
results/ppo_lag_YYYYMMDD_HHMMSS/
├── config.yaml           # Copy of configuration
├── progress.csv          # Training metrics
├── tensorboard/          # TensorBoard logs
├── best_model.pt         # Best model checkpoint
├── final_model.pt        # Final model checkpoint
└── checkpoint_*.pt       # Periodic checkpoints
```

## Metrics

### Training Metrics
- `policy_loss`: PPO policy loss
- `value_loss`: Value function loss
- `cost_value_loss`: Cost value function loss
- `entropy`: Policy entropy
- `lagrangian_multiplier`: Current λ value
- `mean_episode_cost`: Average episode cost

### Evaluation Metrics
- `mean_reward`: Average episode reward
- `mean_cost`: Average episode cost
- `success_rate`: Task completion rate
- `constraint_satisfaction`: Rate of staying within cost limit

## Tips

1. **Start with high cost limit**: Use a permissive cost limit initially, then tighten.

2. **Monitor λ**: If λ grows unboundedly, constraints may be too strict.

3. **Tune cost weights**: Adjust weights to prioritize different constraints.

4. **Use curriculum**: Start with `beginner` scenario, progress to `expert`.

## References

- Ray et al., "Benchmarking Safe Exploration in Deep Reinforcement Learning"
- Achiam et al., "Constrained Policy Optimization"
- Schulman et al., "Proximal Policy Optimization Algorithms"
