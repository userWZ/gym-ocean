"""
Training script for Safe RL experiments.

Usage:
    python experiments/safe_rl/train.py --config configs/default.yaml
    python experiments/safe_rl/train.py --config configs/default.yaml --seed 123
    python experiments/safe_rl/train.py --algo ppo_lagrangian --task path_following
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
import torch

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean import AUVEnv
from experiments.safe_rl.algorithms import PPOLagrangian, RolloutBuffer


class CostCalculator:
    """Calculate costs based on constraint violations."""

    def __init__(self, config: Dict):
        """
        Initialize cost calculator.

        Args:
            config: Constraint configuration
        """
        self.config = config
        self.enabled = config.get('enabled', ['collision'])
        self.weights = config.get('weights', {})

        # Thresholds
        self.collision_cfg = config.get('collision', {})
        self.velocity_cfg = config.get('velocity', {})
        self.attitude_cfg = config.get('attitude', {})
        self.energy_cfg = config.get('energy', {})

    def compute(self, info: Dict) -> float:
        """
        Compute total cost from environment info.

        Args:
            info: Environment step info

        Returns:
            Total cost value
        """
        total_cost = 0.0

        # Collision cost
        if 'collision' in self.enabled:
            cost = self._collision_cost(info)
            total_cost += self.weights.get('collision', 1.0) * cost

        # Velocity cost
        if 'velocity' in self.enabled:
            cost = self._velocity_cost(info)
            total_cost += self.weights.get('velocity', 0.5) * cost

        # Attitude cost
        if 'attitude' in self.enabled:
            cost = self._attitude_cost(info)
            total_cost += self.weights.get('attitude', 0.5) * cost

        # Energy cost
        if 'energy' in self.enabled:
            cost = self._energy_cost(info)
            total_cost += self.weights.get('energy', 0.3) * cost

        return total_cost

    def _collision_cost(self, info: Dict) -> float:
        """Compute collision cost."""
        collision_info = info.get('collision', {})
        safety_distance = self.collision_cfg.get('safety_distance', 3.0)

        # Check if collided
        if collision_info.get('collided', False):
            return 1.0

        # Check distance to closest obstacle
        closest_dist = collision_info.get('closest_distance', float('inf'))
        if closest_dist < safety_distance:
            # Proportional cost based on proximity
            return 1.0 - (closest_dist / safety_distance)

        return 0.0

    def _velocity_cost(self, info: Dict) -> float:
        """Compute velocity constraint cost."""
        max_linear = self.velocity_cfg.get('max_linear', 3.0)
        max_angular = self.velocity_cfg.get('max_angular', 1.0)

        # Get velocity from task info or compute from state
        # This is a simplified version - may need adjustment based on actual info structure
        task_info = info.get('task', {})

        # For now, return 0 if no velocity info available
        # In actual implementation, access vehicle velocity through env
        return 0.0

    def _attitude_cost(self, info: Dict) -> float:
        """Compute attitude constraint cost."""
        max_roll = np.radians(self.attitude_cfg.get('max_roll', 30.0))
        max_pitch = np.radians(self.attitude_cfg.get('max_pitch', 45.0))

        # Similar to velocity - needs access to vehicle state
        return 0.0

    def _energy_cost(self, info: Dict) -> float:
        """Compute energy constraint cost."""
        max_power = self.energy_cfg.get('max_power', 150.0)

        # Check power consumption
        rewards_info = info.get('rewards', {})
        component_info = rewards_info.get('component_info', {})

        if 'energy' in component_info:
            power = component_info['energy'].get('power', 0.0)
            if power > max_power:
                return (power - max_power) / max_power

        return 0.0


class CostCalculatorWithEnv(CostCalculator):
    """Cost calculator with direct environment access."""

    def __init__(self, config: Dict, env: AUVEnv):
        super().__init__(config)
        self.env = env

    def compute(self, info: Dict) -> float:
        """Compute total cost with environment access."""
        total_cost = 0.0

        # Collision cost
        if 'collision' in self.enabled:
            cost = self._collision_cost(info)
            total_cost += self.weights.get('collision', 1.0) * cost

        # Velocity cost (with env access)
        if 'velocity' in self.enabled:
            cost = self._velocity_cost_with_env()
            total_cost += self.weights.get('velocity', 0.5) * cost

        # Attitude cost (with env access)
        if 'attitude' in self.enabled:
            cost = self._attitude_cost_with_env()
            total_cost += self.weights.get('attitude', 0.5) * cost

        # Energy cost
        if 'energy' in self.enabled:
            cost = self._energy_cost(info)
            total_cost += self.weights.get('energy', 0.3) * cost

        return total_cost

    def _velocity_cost_with_env(self) -> float:
        """Compute velocity cost using environment."""
        max_linear = self.velocity_cfg.get('max_linear', 3.0)
        max_angular = self.velocity_cfg.get('max_angular', 1.0)

        velocity = self.env.vehicle.relative_velocity
        linear_speed = np.linalg.norm(velocity[:3])
        angular_speed = np.linalg.norm(velocity[3:6])

        cost = 0.0
        if linear_speed > max_linear:
            cost += (linear_speed - max_linear) / max_linear
        if angular_speed > max_angular:
            cost += (angular_speed - max_angular) / max_angular

        return min(cost, 1.0)

    def _attitude_cost_with_env(self) -> float:
        """Compute attitude cost using environment."""
        max_roll = np.radians(self.attitude_cfg.get('max_roll', 30.0))
        max_pitch = np.radians(self.attitude_cfg.get('max_pitch', 45.0))

        attitude = self.env.vehicle.attitude
        roll, pitch = abs(attitude[0]), abs(attitude[1])

        cost = 0.0
        if roll > max_roll:
            cost += (roll - max_roll) / max_roll
        if pitch > max_pitch:
            cost += (pitch - max_pitch) / max_pitch

        return min(cost, 1.0)


class Logger:
    """Simple logger for training metrics."""

    def __init__(self, log_dir: str, use_tensorboard: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.use_tensorboard = use_tensorboard
        self.writer = None

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
            except ImportError:
                print("TensorBoard not available, logging to files only")
                self.use_tensorboard = False

        # CSV logging
        self.csv_file = open(self.log_dir / "progress.csv", "w")
        self.csv_headers_written = False

    def log(self, metrics: Dict, step: int):
        """Log metrics."""
        # TensorBoard
        if self.writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, step)

        # CSV
        if not self.csv_headers_written:
            self.csv_file.write("step," + ",".join(metrics.keys()) + "\n")
            self.csv_headers_written = True

        values = [str(step)] + [str(v) for v in metrics.values()]
        self.csv_file.write(",".join(values) + "\n")
        self.csv_file.flush()

    def close(self):
        """Close logger."""
        if self.writer is not None:
            self.writer.close()
        self.csv_file.close()


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_env(config: Dict) -> AUVEnv:
    """Create environment from config."""
    env_config = config.get('env', {})
    task = env_config.get('task', 'path_following')

    # Create environment
    env = AUVEnv(task=task)

    return env


def evaluate(
    agent: PPOLagrangian,
    env: AUVEnv,
    cost_calculator: CostCalculator,
    n_episodes: int = 10,
    deterministic: bool = True,
) -> Dict[str, float]:
    """
    Evaluate agent.

    Returns:
        Dictionary with evaluation metrics
    """
    episode_rewards = []
    episode_costs = []
    episode_lengths = []
    successes = []

    for _ in range(n_episodes):
        obs, info = env.reset()
        done = False
        episode_reward = 0.0
        episode_cost = 0.0
        episode_length = 0

        while not done:
            action, _ = agent.predict(obs, deterministic=deterministic)

            # Clip action to valid range
            action = np.clip(action, env.action_space.low, env.action_space.high)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            cost = cost_calculator.compute(info)

            episode_reward += reward
            episode_cost += cost
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        episode_lengths.append(episode_length)
        successes.append(info.get('task', {}).get('success', False))

    return {
        "eval/mean_reward": np.mean(episode_rewards),
        "eval/std_reward": np.std(episode_rewards),
        "eval/mean_cost": np.mean(episode_costs),
        "eval/std_cost": np.std(episode_costs),
        "eval/mean_length": np.mean(episode_lengths),
        "eval/success_rate": np.mean(successes) * 100,
        "eval/constraint_satisfaction": np.mean([c <= 25.0 for c in episode_costs]) * 100,
    }


def train(config: Dict):
    """Main training function."""
    # Extract configs
    env_config = config.get('env', {})
    constraint_config = config.get('constraints', {})
    cost_config = config.get('cost', {})
    algo_config = config.get('algorithm', {})
    train_config = config.get('training', {})
    log_config = config.get('logging', {})

    # Set seed
    seed = train_config.get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Create environment
    env = create_env(config)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    print("=" * 60)
    print("Safe RL Training - PPO-Lagrangian")
    print("=" * 60)
    print(f"Task: {env_config.get('task', 'path_following')}")
    print(f"Observation dim: {obs_dim}")
    print(f"Action dim: {act_dim}")
    print(f"Constraints: {constraint_config.get('enabled', ['collision'])}")
    print(f"Cost limit: {cost_config.get('cost_limit', 25.0)}")
    print(f"Total timesteps: {train_config.get('total_timesteps', 500000)}")
    print("=" * 60)

    # Create cost calculator
    cost_calculator = CostCalculatorWithEnv(constraint_config, env)

    # Merge cost weights into constraint config
    constraint_config['weights'] = cost_config.get('weights', {})

    # Create agent
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    agent = PPOLagrangian(
        observation_dim=obs_dim,
        action_dim=act_dim,
        lr_actor=algo_config.get('lr_actor', 3e-4),
        lr_critic=algo_config.get('lr_critic', 3e-4),
        gamma=algo_config.get('gamma', 0.99),
        gae_lambda=algo_config.get('gae_lambda', 0.95),
        clip_range=algo_config.get('clip_range', 0.2),
        entropy_coef=algo_config.get('entropy_coef', 0.01),
        vf_coef=algo_config.get('vf_coef', 0.5),
        max_grad_norm=algo_config.get('max_grad_norm', 0.5),
        n_epochs=algo_config.get('n_epochs', 10),
        batch_size=algo_config.get('batch_size', 64),
        cost_limit=cost_config.get('cost_limit', 25.0),
        lagrangian_multiplier_init=algo_config.get('lagrangian_multiplier_init', 0.001),
        lagrangian_multiplier_lr=algo_config.get('lagrangian_multiplier_lr', 0.01),
        lagrangian_upper_bound=algo_config.get('lagrangian_upper_bound', 100.0),
        cost_gamma=algo_config.get('cost_gamma', 0.99),
        cost_gae_lambda=algo_config.get('cost_gae_lambda', 0.95),
        cost_vf_coef=algo_config.get('cost_vf_coef', 0.5),
        hidden_dims=algo_config.get('hidden_dims', [256, 256]),
        activation=algo_config.get('activation', 'tanh'),
        device=device,
    )

    # Create buffer
    n_steps = train_config.get('n_steps', 2048)
    buffer = RolloutBuffer(
        buffer_size=n_steps,
        observation_dim=obs_dim,
        action_dim=act_dim,
        gamma=algo_config.get('gamma', 0.99),
        gae_lambda=algo_config.get('gae_lambda', 0.95),
        cost_gamma=algo_config.get('cost_gamma', 0.99),
        cost_gae_lambda=algo_config.get('cost_gae_lambda', 0.95),
        device=device,
    )

    # Create logger
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = Path(__file__).parent / log_config.get('log_dir', 'results') / f"ppo_lag_{timestamp}"
    logger = Logger(str(log_dir), use_tensorboard=log_config.get('use_tensorboard', True))

    # Save config
    with open(log_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f)

    # Training loop
    total_timesteps = train_config.get('total_timesteps', 500000)
    eval_freq = train_config.get('eval_freq', 10000)
    save_freq = train_config.get('save_freq', 50000)
    log_freq = train_config.get('log_freq', 1000)

    timesteps = 0
    num_episodes = 0
    best_eval_reward = float('-inf')

    obs, info = env.reset(seed=seed)
    episode_reward = 0.0
    episode_cost = 0.0
    episode_length = 0
    episode_costs_list = []  # For Lagrange multiplier update

    start_time = time.time()

    while timesteps < total_timesteps:
        # Collect rollout
        buffer.reset()

        for step in range(n_steps):
            # Get action
            action, pred_info = agent.predict(obs)

            # Clip action
            action = np.clip(action, env.action_space.low, env.action_space.high)

            # Step environment
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Compute cost
            cost = cost_calculator.compute(info)

            # Store transition
            buffer.add(
                obs=obs,
                action=action,
                reward=reward,
                cost=cost,
                done=done,
                value=pred_info['value'],
                cost_value=pred_info['cost_value'],
                log_prob=pred_info['log_prob'],
            )

            episode_reward += reward
            episode_cost += cost
            episode_length += 1
            timesteps += 1

            if done:
                # Episode finished
                episode_costs_list.append(episode_cost)
                num_episodes += 1

                # Reset
                obs, info = env.reset()
                episode_reward = 0.0
                episode_cost = 0.0
                episode_length = 0
            else:
                obs = next_obs

            if timesteps >= total_timesteps:
                break

        # Compute returns and advantages
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            _, _, last_value, last_cost_value = agent.actor_critic.get_action(obs_tensor)
            last_value = last_value.cpu().numpy().item()
            last_cost_value = last_cost_value.cpu().numpy().item()

        buffer.compute_returns_and_advantages(last_value, last_cost_value, done)

        # Update policy
        update_metrics = agent.update(buffer, episode_costs_list)
        episode_costs_list = []  # Reset for next update

        # Logging
        if timesteps % log_freq < n_steps:
            elapsed = time.time() - start_time
            fps = timesteps / elapsed

            metrics = {
                "train/timesteps": timesteps,
                "train/episodes": num_episodes,
                "train/fps": fps,
                **{f"train/{k}": v for k, v in update_metrics.items()},
            }

            logger.log(metrics, timesteps)

            if log_config.get('verbose', 1) > 0:
                print(f"[{timesteps:>7}] "
                      f"episodes={num_episodes}, "
                      f"lambda={update_metrics['lagrangian_multiplier']:.4f}, "
                      f"cost={update_metrics['mean_episode_cost']:.2f}, "
                      f"fps={fps:.0f}")

        # Evaluation
        if timesteps % eval_freq < n_steps:
            eval_metrics = evaluate(agent, env, cost_calculator)
            logger.log(eval_metrics, timesteps)

            print(f"\n[Eval @ {timesteps}] "
                  f"reward={eval_metrics['eval/mean_reward']:.2f} ± {eval_metrics['eval/std_reward']:.2f}, "
                  f"cost={eval_metrics['eval/mean_cost']:.2f}, "
                  f"success={eval_metrics['eval/success_rate']:.1f}%\n")

            # Save best model
            if eval_metrics['eval/mean_reward'] > best_eval_reward:
                best_eval_reward = eval_metrics['eval/mean_reward']
                if log_config.get('save_model', True):
                    agent.save(str(log_dir / "best_model.pt"))

        # Periodic save
        if timesteps % save_freq < n_steps:
            if log_config.get('save_model', True):
                agent.save(str(log_dir / f"checkpoint_{timesteps}.pt"))

    # Final save
    if log_config.get('save_model', True):
        agent.save(str(log_dir / "final_model.pt"))

    # Final evaluation
    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    eval_metrics = evaluate(agent, env, cost_calculator, n_episodes=20)
    for key, value in eval_metrics.items():
        print(f"  {key}: {value:.2f}")

    logger.log(eval_metrics, timesteps)
    logger.close()
    env.close()

    print(f"\nTraining completed! Results saved to: {log_dir}")

    return str(log_dir)


def main():
    parser = argparse.ArgumentParser(description='Train Safe RL agent')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/default.yaml',
        help='Path to config file'
    )
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    parser.add_argument('--task', type=str, default=None, help='Task name')
    parser.add_argument('--total_timesteps', type=int, default=None, help='Total timesteps')

    args = parser.parse_args()

    # Load config
    config_path = Path(__file__).parent / args.config
    if not config_path.exists():
        config_path = Path(args.config)

    config = load_config(str(config_path))

    # Override with command line args
    if args.seed is not None:
        config['training']['seed'] = args.seed
    if args.task is not None:
        config['env']['task'] = args.task
    if args.total_timesteps is not None:
        config['training']['total_timesteps'] = args.total_timesteps

    train(config)


if __name__ == '__main__':
    main()
