"""
Optimized Training script for Safe RL experiments.
Supports vectorized environments for better GPU utilization.

Usage:
    python experiments/safe_rl/train_optimized.py --config configs/optimized/ppo_lag_optimized.yaml
"""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Callable
from functools import partial

import numpy as np
import yaml
import torch

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean import AUVEnv
from experiments.safe_rl.algorithms import PPOLagrangian
from experiments.safe_rl.algorithms.buffer_optimized import OptimizedRolloutBuffer


class VecCostCalculator:
    """Vectorized cost calculator for multiple environments."""

    def __init__(self, config: Dict, n_envs: int):
        self.config = config
        self.n_envs = n_envs
        self.enabled = config.get('enabled', ['collision'])
        self.weights = config.get('weights', {})

        self.collision_cfg = config.get('collision', {})
        self.velocity_cfg = config.get('velocity', {})
        self.attitude_cfg = config.get('attitude', {})

    def compute(self, infos: List[Dict], envs) -> np.ndarray:
        """Compute costs for all environments."""
        costs = np.zeros(self.n_envs, dtype=np.float32)

        for i, (info, env) in enumerate(zip(infos, envs.envs if hasattr(envs, 'envs') else [envs])):
            cost = 0.0

            if 'collision' in self.enabled:
                collision_info = info.get('collision', {})
                safety_distance = self.collision_cfg.get('safety_distance', 3.0)
                if collision_info.get('collided', False):
                    cost += self.weights.get('collision', 1.0) * 1.0
                else:
                    closest_dist = collision_info.get('closest_distance', float('inf'))
                    if closest_dist < safety_distance:
                        cost += self.weights.get('collision', 1.0) * (1.0 - closest_dist / safety_distance)

            if 'velocity' in self.enabled and hasattr(env, 'vehicle'):
                max_linear = self.velocity_cfg.get('max_linear', 3.0)
                max_angular = self.velocity_cfg.get('max_angular', 1.0)
                try:
                    velocity = env.vehicle.relative_velocity
                    linear_speed = np.linalg.norm(velocity[:3])
                    angular_speed = np.linalg.norm(velocity[3:6])
                    v_cost = 0.0
                    if linear_speed > max_linear:
                        v_cost += (linear_speed - max_linear) / max_linear
                    if angular_speed > max_angular:
                        v_cost += (angular_speed - max_angular) / max_angular
                    cost += self.weights.get('velocity', 0.5) * min(v_cost, 1.0)
                except:
                    pass

            if 'attitude' in self.enabled and hasattr(env, 'vehicle'):
                max_roll = np.radians(self.attitude_cfg.get('max_roll', 30.0))
                max_pitch = np.radians(self.attitude_cfg.get('max_pitch', 45.0))
                try:
                    attitude = env.vehicle.attitude
                    roll, pitch = abs(attitude[0]), abs(attitude[1])
                    a_cost = 0.0
                    if roll > max_roll:
                        a_cost += (roll - max_roll) / max_roll
                    if pitch > max_pitch:
                        a_cost += (pitch - max_pitch) / max_pitch
                    cost += self.weights.get('attitude', 0.5) * min(a_cost, 1.0)
                except:
                    pass

            costs[i] = cost

        return costs


class SimpleVecEnv:
    """Simple vectorized environment wrapper."""

    def __init__(self, env_fns: List[Callable]):
        self.envs = [fn() for fn in env_fns]
        self.n_envs = len(self.envs)
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

    def reset(self, seed=None):
        obs_list = []
        info_list = []
        for i, env in enumerate(self.envs):
            if seed is not None:
                obs, info = env.reset(seed=seed + i)
            else:
                obs, info = env.reset()
            obs_list.append(obs)
            info_list.append(info)
        return np.array(obs_list), info_list

    def step(self, actions):
        obs_list = []
        reward_list = []
        terminated_list = []
        truncated_list = []
        info_list = []

        for env, action in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            obs_list.append(obs)
            reward_list.append(reward)
            terminated_list.append(terminated)
            truncated_list.append(truncated)
            info_list.append(info)

        return (
            np.array(obs_list),
            np.array(reward_list),
            np.array(terminated_list),
            np.array(truncated_list),
            info_list
        )

    def close(self):
        for env in self.envs:
            env.close()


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
                print("TensorBoard not available")
                self.use_tensorboard = False

        self.csv_file = open(self.log_dir / "progress.csv", "w")
        self.csv_headers_written = False

    def log(self, metrics: Dict, step: int):
        if self.writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(key, value, step)

        if not self.csv_headers_written:
            self.csv_file.write("step," + ",".join(metrics.keys()) + "\n")
            self.csv_headers_written = True

        values = [str(step)] + [str(v) for v in metrics.values()]
        self.csv_file.write(",".join(values) + "\n")
        self.csv_file.flush()

    def close(self):
        if self.writer is not None:
            self.writer.close()
        self.csv_file.close()


def load_config(config_path: str) -> Dict:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def make_env(config: Dict, seed: int = 0):
    """Create a single environment."""
    def _init():
        env_config = config.get('env', {})
        task = env_config.get('task', 'path_following')
        env = AUVEnv(task=task)
        return env
    return _init


def evaluate(
    agent: PPOLagrangian,
    env_fn: Callable,
    config: Dict,
    n_episodes: int = 10,
    deterministic: bool = True,
) -> Dict[str, float]:
    """Evaluate agent on a single environment."""
    env = env_fn()
    constraint_config = config.get('constraints', {})
    constraint_config['weights'] = config.get('cost', {}).get('weights', {})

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
            action = np.clip(action, env.action_space.low, env.action_space.high)

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Simple cost calculation
            cost = 0.0
            if hasattr(env, 'vehicle'):
                # Velocity cost
                velocity = env.vehicle.relative_velocity
                linear_speed = np.linalg.norm(velocity[:3])
                if linear_speed > 3.0:
                    cost += 0.5 * (linear_speed - 3.0) / 3.0
                # Attitude cost
                attitude = env.vehicle.attitude
                if abs(attitude[0]) > np.radians(30):
                    cost += 0.5
                if abs(attitude[1]) > np.radians(45):
                    cost += 0.5

            episode_reward += reward
            episode_cost += cost
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_costs.append(episode_cost)
        episode_lengths.append(episode_length)
        successes.append(info.get('task', {}).get('success', False))

    env.close()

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
    """Optimized training function with vectorized environments."""
    env_config = config.get('env', {})
    constraint_config = config.get('constraints', {})
    cost_config = config.get('cost', {})
    algo_config = config.get('algorithm', {})
    train_config = config.get('training', {})
    log_config = config.get('logging', {})

    seed = train_config.get('seed', 42)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Create vectorized environments
    n_envs = train_config.get('n_envs', 4)
    env_fns = [make_env(config, seed + i) for i in range(n_envs)]
    vec_env = SimpleVecEnv(env_fns)

    obs_dim = vec_env.observation_space.shape[0]
    act_dim = vec_env.action_space.shape[0]

    print("=" * 60)
    print("Safe RL Training - PPO-Lagrangian (Optimized)")
    print("=" * 60)
    print(f"Task: {env_config.get('task', 'path_following')}")
    print(f"Observation dim: {obs_dim}")
    print(f"Action dim: {act_dim}")
    print(f"Number of envs: {n_envs}")
    print(f"Batch size: {algo_config.get('batch_size', 512)}")
    print(f"Hidden dims: {algo_config.get('hidden_dims', [512, 512])}")
    print(f"N steps: {train_config.get('n_steps', 4096)}")
    print(f"Total timesteps: {train_config.get('total_timesteps', 500000)}")
    print("=" * 60)

    # Cost calculator
    constraint_config['weights'] = cost_config.get('weights', {})
    cost_calculator = VecCostCalculator(constraint_config, n_envs)

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Agent
    agent = PPOLagrangian(
        observation_dim=obs_dim,
        action_dim=act_dim,
        lr_actor=algo_config.get('lr_actor', 1e-3),
        lr_critic=algo_config.get('lr_critic', 1e-3),
        gamma=algo_config.get('gamma', 0.99),
        gae_lambda=algo_config.get('gae_lambda', 0.95),
        clip_range=algo_config.get('clip_range', 0.2),
        entropy_coef=algo_config.get('entropy_coef', 0.01),
        vf_coef=algo_config.get('vf_coef', 0.5),
        max_grad_norm=algo_config.get('max_grad_norm', 0.5),
        n_epochs=algo_config.get('n_epochs', 10),
        batch_size=algo_config.get('batch_size', 512),
        cost_limit=cost_config.get('cost_limit', 25.0),
        lagrangian_multiplier_init=algo_config.get('lagrangian_multiplier_init', 0.001),
        lagrangian_multiplier_lr=algo_config.get('lagrangian_multiplier_lr', 0.01),
        lagrangian_upper_bound=algo_config.get('lagrangian_upper_bound', 100.0),
        cost_gamma=algo_config.get('cost_gamma', 0.99),
        cost_gae_lambda=algo_config.get('cost_gae_lambda', 0.95),
        cost_vf_coef=algo_config.get('cost_vf_coef', 0.5),
        hidden_dims=algo_config.get('hidden_dims', [512, 512]),
        activation=algo_config.get('activation', 'tanh'),
        device=device,
    )

    # Optimized buffer with pinned memory
    n_steps = train_config.get('n_steps', 4096)
    buffer = OptimizedRolloutBuffer(
        buffer_size=n_steps,
        n_envs=n_envs,
        observation_dim=obs_dim,
        action_dim=act_dim,
        gamma=algo_config.get('gamma', 0.99),
        gae_lambda=algo_config.get('gae_lambda', 0.95),
        cost_gamma=algo_config.get('cost_gamma', 0.99),
        cost_gae_lambda=algo_config.get('cost_gae_lambda', 0.95),
        device=device,
    )

    # Logger
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_dir = Path(__file__).parent / log_config.get('log_dir', 'results/optimized') / f"ppo_lag_{timestamp}"
    logger = Logger(str(log_dir), use_tensorboard=log_config.get('use_tensorboard', True))

    with open(log_dir / "config.yaml", 'w') as f:
        yaml.dump(config, f)

    # Training loop
    total_timesteps = train_config.get('total_timesteps', 500000)
    eval_freq = train_config.get('eval_freq', 10000)
    save_freq = train_config.get('save_freq', 50000)
    log_freq = train_config.get('log_freq', 2048)

    timesteps = 0
    num_episodes = 0
    best_eval_reward = float('-inf')

    obs, infos = vec_env.reset(seed=seed)
    episode_rewards = np.zeros(n_envs)
    episode_costs = np.zeros(n_envs)
    episode_lengths = np.zeros(n_envs)
    episode_costs_list = []

    start_time = time.time()

    while timesteps < total_timesteps:
        buffer.reset()

        for step in range(n_steps):
            # Batch predict for all envs
            actions, pred_infos = agent.predict_batch(obs)
            actions = np.clip(actions, vec_env.action_space.low, vec_env.action_space.high)

            next_obs, rewards, terminateds, truncateds, infos = vec_env.step(actions)
            dones = np.logical_or(terminateds, truncateds)

            costs = cost_calculator.compute(infos, vec_env)

            # Store transitions
            buffer.add(
                obs=obs,
                actions=actions,
                rewards=rewards,
                costs=costs,
                dones=dones,
                values=pred_infos['values'],
                cost_values=pred_infos['cost_values'],
                log_probs=pred_infos['log_probs'],
            )

            episode_rewards += rewards
            episode_costs += costs
            episode_lengths += 1
            timesteps += n_envs

            # Handle episode ends
            for i, done in enumerate(dones):
                if done:
                    episode_costs_list.append(episode_costs[i])
                    num_episodes += 1
                    episode_rewards[i] = 0.0
                    episode_costs[i] = 0.0
                    episode_lengths[i] = 0

            obs = next_obs

            if timesteps >= total_timesteps:
                break

        # Compute returns
        with torch.no_grad():
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
            _, _, last_values, last_cost_values = agent.actor_critic.get_action(obs_tensor)
            last_values = last_values.cpu().numpy()
            last_cost_values = last_cost_values.cpu().numpy()

        buffer.compute_returns_and_advantages(last_values, last_cost_values, dones)

        # Update
        update_metrics = agent.update(buffer, episode_costs_list)
        episode_costs_list = []

        # Logging
        if timesteps % log_freq < n_steps * n_envs:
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
        if timesteps % eval_freq < n_steps * n_envs:
            eval_metrics = evaluate(agent, make_env(config, seed), config)
            logger.log(eval_metrics, timesteps)

            print(f"\n[Eval @ {timesteps}] "
                  f"reward={eval_metrics['eval/mean_reward']:.2f} ± {eval_metrics['eval/std_reward']:.2f}, "
                  f"cost={eval_metrics['eval/mean_cost']:.2f}, "
                  f"success={eval_metrics['eval/success_rate']:.1f}%\n")

            if eval_metrics['eval/mean_reward'] > best_eval_reward:
                best_eval_reward = eval_metrics['eval/mean_reward']
                if log_config.get('save_model', True):
                    agent.save(str(log_dir / "best_model.pt"))

        # Save
        if timesteps % save_freq < n_steps * n_envs:
            if log_config.get('save_model', True):
                agent.save(str(log_dir / f"checkpoint_{timesteps}.pt"))

    # Final
    if log_config.get('save_model', True):
        agent.save(str(log_dir / "final_model.pt"))

    print("\n" + "=" * 60)
    print("Final Evaluation")
    print("=" * 60)
    eval_metrics = evaluate(agent, make_env(config, seed), config, n_episodes=20)
    for key, value in eval_metrics.items():
        print(f"  {key}: {value:.2f}")

    logger.log(eval_metrics, timesteps)
    logger.close()
    vec_env.close()

    print(f"\nTraining completed! Results saved to: {log_dir}")
    return str(log_dir)


def main():
    parser = argparse.ArgumentParser(description='Train Safe RL agent (Optimized)')
    parser.add_argument('--config', type=str, default='configs/optimized/ppo_lag_optimized.yaml')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--n_envs', type=int, default=None)
    parser.add_argument('--total_timesteps', type=int, default=None)

    args = parser.parse_args()

    config_path = Path(__file__).parent / args.config
    if not config_path.exists():
        config_path = Path(args.config)

    config = load_config(str(config_path))

    if args.seed is not None:
        config['training']['seed'] = args.seed
    if args.n_envs is not None:
        config['training']['n_envs'] = args.n_envs
    if args.total_timesteps is not None:
        config['training']['total_timesteps'] = args.total_timesteps

    train(config)


if __name__ == '__main__':
    main()
