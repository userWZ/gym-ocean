"""
PINN-RL对比实验训练脚本

运行三组对比实验:
1. baseline: 无PINN特征的RL
2. oracle: 使用真实流速的RL（性能上界）
3. pinn_full: 使用PINN预测特征的RL

用法:
    # 训练基线
    python pinn/train_rl_comparison.py --mode baseline
    
    # 训练Oracle
    python pinn/train_rl_comparison.py --mode oracle
    
    # 训练PINN
    python pinn/train_rl_comparison.py --mode pinn_full --pinn_path pinn/checkpoints/pinn_model.pt

输出:
    - 训练好的RL模型
    - 训练曲线
    - 评估指标
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

import numpy as np

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed

from gym_ocean.envs import TrajectoryTrackingEnv
from gym_ocean.envs.wrappers import PINNObservationWrapper
from gym_ocean.config import Config


def create_env(
    mode: str = "baseline",
    pinn_predictor=None,
    online_adapt: bool = False,
    config_path: str = None,
    ocean_preset: str = "moderate",
):
    """
    创建环境
    
    Args:
        mode: "baseline", "oracle", "pinn_velocity", "pinn_full"
        pinn_predictor: PINN预测器（mode为pinn时需要）
        online_adapt: 是否启用在线适应
        config_path: 环境配置路径
        ocean_preset: 洋流预设 (calm/moderate/rough/eddy_rich/extreme_eddy)
    
    Returns:
        Wrapped environment
    """
    from gym_ocean.config import EnvironsConfig
    
    # 加载配置
    if config_path:
        config = Config.from_yaml(config_path)
    else:
        # 使用默认配置创建TrajectoryTracking环境
        config = Config.from_yaml('trajectory_tracking/default')
        # 覆盖部分参数
        config.max_steps = 500
    
    # 设置洋流环境配置
    config.env = EnvironsConfig.create(ocean=ocean_preset)

    
    # 创建基础环境
    env = TrajectoryTrackingEnv(env_config=config)
    
    # 添加PINN wrapper
    if mode != "baseline":
        env = PINNObservationWrapper(
            env,
            pinn_predictor=pinn_predictor,
            mode=mode if mode != "baseline" else "none",
            online_adapt=online_adapt,
            adapt_interval=10,
            sensor_noise_std=0.05,
        )
    
    # Monitor wrapper
    env = Monitor(env)
    
    return env


def train_rl(
    mode: str = "baseline",
    pinn_path: str = None,
    online_adapt: bool = False,
    total_timesteps: int = 500000,
    n_envs: int = 8,
    eval_freq: int = 10000,
    save_dir: str = None,
    seed: int = 42,
    ocean_preset: str = "moderate",
):
    """
    训练RL智能体
    
    Args:
        mode: 实验模式
        pinn_path: PINN模型路径
        online_adapt: 是否在线适应
        total_timesteps: 训练总步数
        n_envs: 并行环境数量
        eval_freq: 评估频率
        save_dir: 保存目录
        seed: 随机种子
        ocean_preset: 洋流预设 (calm/moderate/rough/eddy_rich/extreme_eddy)
    """
    print("=" * 60)
    print(f"PINN-RL对比实验: {mode}")
    print("=" * 60)
    
    # 加载PINN（如果需要）
    pinn_predictor = None
    if mode in ["pinn_velocity", "pinn_full"] and pinn_path:
        from gym_ocean.pinn import OceanPredictor, FlowFieldPINN
        
        print(f"加载PINN模型: {pinn_path}")
        pinn_predictor = OceanPredictor.from_pretrained(
            pinn_path,
            hidden_dim=256,
            num_layers=5,
        )
    
    # 设置保存目录
    if save_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"pinn/results/{mode}_{ocean_preset}_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    print(f"保存目录: {save_dir}")
    print(f"洋流预设: {ocean_preset}")
    
    # 创建训练环境
    def make_env(rank: int = 0):
        def _init():
            env = create_env(
                mode=mode,
                pinn_predictor=pinn_predictor,
                online_adapt=online_adapt,
                ocean_preset=ocean_preset,
            )
            env.reset(seed=seed + rank)
            return env
        set_random_seed(seed + rank)
        return _init
    
    print(f"并行环境数: {n_envs}")
    
    if n_envs == 1:
        train_env = DummyVecEnv([make_env(0)])
    else:
        train_env = SubprocVecEnv([make_env(i) for i in range(n_envs)])
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)
    
    # 创建评估环境
    eval_env = DummyVecEnv([make_env(1000)])
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=save_dir,
        eval_freq=max(eval_freq // n_envs, 1),
        deterministic=True,
        render=False,
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=eval_freq * 2,
        save_path=save_dir,
        name_prefix="rl_model",
    )
    
    # 创建模型
    print(f"观测空间维度: {train_env.observation_space.shape}")
    print(f"动作空间维度: {train_env.action_space.shape}")
    
    model = SAC(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        verbose=1,
        seed=seed,
        tensorboard_log=f"{save_dir}/tensorboard",
    )
    
    # 训练
    print(f"\n开始训练: {total_timesteps}步")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True,
    )
    
    # 保存最终模型
    model.save(f"{save_dir}/final_model")
    train_env.save(f"{save_dir}/vec_normalize.pkl")
    
    print(f"\n训练完成！模型保存至: {save_dir}")
    
    return model, save_dir


def evaluate_model(
    model_path: str,
    mode: str = "baseline",
    pinn_path: str = None,
    n_episodes: int = 20,
):
    """
    评估训练好的模型
    
    Args:
        model_path: 模型路径
        mode: 实验模式
        pinn_path: PINN模型路径
        n_episodes: 评估轮数
    """
    from stable_baselines3 import SAC
    
    print("=" * 60)
    print(f"评估模型: {model_path}")
    print("=" * 60)
    
    # 加载PINN
    pinn_predictor = None
    if mode in ["pinn_velocity", "pinn_full"] and pinn_path:
        from gym_ocean.pinn import OceanPredictor
        pinn_predictor = OceanPredictor.from_pretrained(
            pinn_path,
            hidden_dim=256,
            num_layers=5,
        )
    
    # 创建环境
    env = create_env(mode=mode, pinn_predictor=pinn_predictor)
    
    # 加载模型
    model = SAC.load(model_path)
    
    # 评估
    episode_rewards = []
    episode_lengths = []
    tracking_errors = []
    
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        errors = []
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            total_reward += reward
            steps += 1
            
            if 'position_error' in info:
                errors.append(info['position_error'])
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        if errors:
            tracking_errors.append(np.mean(errors))
    
    # 统计
    print(f"\n评估结果 ({n_episodes}轮):")
    print(f"  平均奖励: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  平均步数: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    if tracking_errors:
        print(f"  平均跟踪误差: {np.mean(tracking_errors):.3f} ± {np.std(tracking_errors):.3f}")
    
    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'tracking_errors': tracking_errors,
    }


def main():
    parser = argparse.ArgumentParser(description="PINN-RL对比实验")
    parser.add_argument("--mode", type=str, default="baseline",
                        choices=["baseline", "oracle", "pinn_velocity", "pinn_full"],
                        help="实验模式")
    parser.add_argument("--pinn_path", type=str, default=None,
                        help="PINN模型路径")
    parser.add_argument("--online_adapt", action="store_true",
                        help="启用PINN在线适应")
    parser.add_argument("--total_timesteps", type=int, default=500000,
                        help="训练总步数")
    parser.add_argument("--n_envs", type=int, default=8,
                        help="并行环境数量 (默认: 8)")
    parser.add_argument("--ocean_preset", type=str, default="moderate",
                        choices=["calm", "moderate", "rough", "eddy_rich", "extreme_eddy"],
                        help="洋流预设 (默认: moderate)")
    parser.add_argument("--eval_freq", type=int, default=10000,
                        help="评估频率")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="保存目录")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--evaluate", type=str, default=None,
                        help="评估模式：指定模型路径")
    
    args = parser.parse_args()
    
    if args.evaluate:
        # 评估模式
        evaluate_model(
            model_path=args.evaluate,
            mode=args.mode,
            pinn_path=args.pinn_path,
        )
    else:
        # 训练模式
        train_rl(
            mode=args.mode,
            pinn_path=args.pinn_path,
            online_adapt=args.online_adapt,
            total_timesteps=args.total_timesteps,
            n_envs=args.n_envs,
            eval_freq=args.eval_freq,
            save_dir=args.save_dir,
            seed=args.seed,
            ocean_preset=args.ocean_preset,
        )


if __name__ == "__main__":
    main()
