"""
Control Methods Demo - 不同控制方法求解 Task 的示例

本脚本演示如何使用不同的控制方法来解决 Gym-Ocean 的任务：
1. 基于规则的控制器（PID、LOS）
2. 强化学习（RL）方法
3. 混合控制方法

Usage:
    python examples/control_methods_demo.py
"""

import numpy as np
import gymnasium as gym
import gym_ocean


# ============================================================================
# 方法 1: 基于规则的 PID 控制器
# ============================================================================

class PIDController:
    """
    简单的 PID 控制器用于 AUV 路径跟踪
    """
    
    def __init__(
        self,
        kp_heading: float = 2.0,
        ki_heading: float = 0.1,
        kd_heading: float = 0.5,
        kp_pitch: float = 1.5,
        ki_pitch: float = 0.05,
        kd_pitch: float = 0.3,
        kp_thrust: float = 0.5,
    ):
        """
        初始化 PID 控制器
        
        Args:
            kp_heading: 航向比例增益
            ki_heading: 航向积分增益
            kd_heading: 航向微分增益
            kp_pitch: 俯仰比例增益
            ki_pitch: 俯仰积分增益
            kd_pitch: 俯仰微分增益
            kp_thrust: 推力增益
        """
        # 航向 PID 参数
        self.kp_heading = kp_heading
        self.ki_heading = ki_heading
        self.kd_heading = kd_heading
        
        # 俯仰 PID 参数
        self.kp_pitch = kp_pitch
        self.ki_pitch = ki_pitch
        self.kd_pitch = kd_pitch
        
        # 推力控制
        self.kp_thrust = kp_thrust
        
        # 状态
        self.reset()
    
    def reset(self):
        """重置控制器状态"""
        self.heading_integral = 0.0
        self.heading_prev_error = 0.0
        self.pitch_integral = 0.0
        self.pitch_prev_error = 0.0
        self.dt = 0.1
    
    def compute_action(self, observation: np.ndarray) -> np.ndarray:
        """
        从观测计算控制动作
        
        Args:
            observation: 环境观测（需要包含跟踪误差信息）
            
        Returns:
            action: [thrust, rudder, elevator] in [-1, 1] or [0, 1]
        """
        # 从观测中提取关键信息
        # 注意：这里的索引需要根据实际的 observation_manager 配置调整
        # 假设观测包含归一化的误差信息
        
        # 简化版本：假设我们可以从环境获取误差
        # 实际使用时可能需要解析观测向量
        heading_error = observation[10] if len(observation) > 10 else 0.0  # 示例
        pitch_error = observation[11] if len(observation) > 11 else 0.0    # 示例
        
        # PID 控制 - 航向
        heading_p = self.kp_heading * heading_error
        self.heading_integral += heading_error * self.dt
        heading_i = self.ki_heading * self.heading_integral
        heading_d = self.kd_heading * (heading_error - self.heading_prev_error) / self.dt
        rudder = np.clip(heading_p + heading_i + heading_d, -1.0, 1.0)
        self.heading_prev_error = heading_error
        
        # PID 控制 - 俯仰
        pitch_p = self.kp_pitch * pitch_error
        self.pitch_integral += pitch_error * self.dt
        pitch_i = self.ki_pitch * self.pitch_integral
        pitch_d = self.kd_pitch * (pitch_error - self.pitch_prev_error) / self.dt
        elevator = np.clip(pitch_p + pitch_i + pitch_d, -1.0, 1.0)
        self.pitch_prev_error = pitch_error
        
        # 推力控制（简单版本：恒定推力）
        thrust = 0.7  # 70% 推力
        
        return np.array([thrust, rudder, elevator])


class LOSController:
    """
    Line-of-Sight (LOS) 引导律控制器
    
    这个控制器直接使用 PathFollower 提供的引导信息
    """
    
    def __init__(self, cruise_thrust: float = 0.6):
        self.cruise_thrust = cruise_thrust
    
    def compute_action(self, env) -> np.ndarray:
        """
        使用 LOS 引导律计算控制动作
        
        Args:
            env: 环境实例（需要访问 path_follower）
            
        Returns:
            action: [thrust, rudder, elevator]
        """
        # 获取 PathFollower 的引导命令
        path_follower = env.path_follower
        
        # 获取当前车辆状态
        vehicle = env.vehicle
        current_heading = vehicle.heading
        current_pitch = vehicle.pitch
        
        # 计算控制动作（简单比例控制）
        heading_error = path_follower.heading_error
        pitch_error = path_follower.pitch_error
        
        # 比例控制
        rudder = np.clip(-2.0 * heading_error, -1.0, 1.0)
        elevator = np.clip(-1.5 * pitch_error, -1.0, 1.0)
        
        # 恒定推力
        thrust = self.cruise_thrust
        
        return np.array([thrust, rudder, elevator])


def demo_pid_controller():
    """演示 PID 控制器"""
    print("\n" + "=" * 70)
    print("Demo 1: PID Controller for PathFollowing Task")
    print("=" * 70)
    
    # 创建环境
    env = gym.make('Ocean-PathFollowing-beginner-v0')
    controller = PIDController()
    
    obs, info = env.reset(seed=42)
    controller.reset()
    
    total_reward = 0
    steps = 0
    max_steps = 500
    
    print("\nRunning PID controller...")
    
    for step in range(max_steps):
        # PID 控制器计算动作
        action = controller.compute_action(obs)
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # 打印进度
        if step % 100 == 0:
            progress = info.get('progress', 0.0)
            print(f"  Step {step}: Progress={progress:.2f}, Reward={total_reward:.2f}")
        
        if terminated or truncated:
            break
    
    print(f"\n✓ Episode finished:")
    print(f"  Total steps: {steps}")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Success: {terminated and not info.get('collision', {}).get('collided', False)}")
    
    env.close()


def demo_los_controller():
    """演示 LOS 控制器"""
    print("\n" + "=" * 70)
    print("Demo 2: LOS Controller for PathFollowing Task")
    print("=" * 70)
    
    # 创建环境
    env = gym.make('Ocean-PathFollowing-beginner-v0')
    controller = LOSController(cruise_thrust=0.7)
    
    obs, info = env.reset(seed=42)
    
    total_reward = 0
    steps = 0
    max_steps = 500
    
    print("\nRunning LOS controller...")
    
    for step in range(max_steps):
        # LOS 控制器计算动作（注意：需要传入 unwrapped 环境）
        action = controller.compute_action(env.unwrapped)
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        # 打印进度
        if step % 100 == 0:
            progress = info.get('progress', 0.0)
            cte = env.unwrapped.path_follower.cross_track_error
            print(f"  Step {step}: Progress={progress:.2f}, CTE={cte:.2f}m, Reward={total_reward:.2f}")
        
        if terminated or truncated:
            break
    
    print(f"\n✓ Episode finished:")
    print(f"  Total steps: {steps}")
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Final cross-track error: {env.unwrapped.path_follower.cross_track_error:.2f}m")
    print(f"  Success: {terminated}")
    
    env.close()


# ============================================================================
# 方法 2: 强化学习（使用 Stable-Baselines3）
# ============================================================================

def demo_rl_training():
    """演示如何训练 RL 智能体"""
    print("\n" + "=" * 70)
    print("Demo 3: Reinforcement Learning (PPO) Training")
    print("=" * 70)
    
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.env_util import make_vec_env
        from stable_baselines3.common.vec_env import VecNormalize, VecCheckNan
    except ImportError:
        print("\n⚠️  Stable-Baselines3 not installed.")
        print("   Install with: pip install stable-baselines3")
        return
    
    # 创建向量化环境（用于并行训练）
    print("\nCreating vectorized training environment...")
    # 减少并行环境数量，避免数值不稳定
    env = make_vec_env(
        'Ocean-PathFollowing-beginner-v0',
        n_envs=2,  # 减少到 2 个并行环境
        seed=42
    )
    
    # 添加 NaN 检查 wrapper
    env = VecCheckNan(env, raise_exception=False, warn_once=True)
    
    # 添加观测和奖励归一化（重要：防止数值爆炸）
    env = VecNormalize(
        env,
        norm_obs=True,
        norm_reward=True,
        clip_obs=10.0,
        clip_reward=10.0,
        gamma=0.99,
    )
    
    # 创建 PPO 模型
    print("Initializing PPO model...")
    model = PPO(
        'MlpPolicy',
        env,
        verbose=1,
        learning_rate=1e-4,  # 降低学习率
        n_steps=1024,  # 减少步数
        batch_size=64,
        n_epochs=5,  # 减少 epochs
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,  # 增加熵，鼓励探索
        max_grad_norm=0.5,  # 梯度裁剪
        tensorboard_log="./tensorboard_logs/"
    )
    
    # 训练模型（短时间演示）
    print("\nTraining for 20,000 steps (this may take a few minutes)...")
    print("Note: Using normalized environment to prevent numerical instability")
    try:
        model.learn(total_timesteps=20000, progress_bar=True)
    except Exception as e:
        print(f"\n⚠️  Training interrupted: {e}")
        print("This can happen due to numerical instability in the environment.")
        print("The baselines framework handles this better with observation normalization.")
        env.close()
        return
    
    # 保存模型和归一化统计
    model.save("ppo_pathfollowing_demo")
    env.save("vec_normalize_demo.pkl")
    print("\n✓ Model saved as 'ppo_pathfollowing_demo.zip'")
    print("✓ Normalization stats saved as 'vec_normalize_demo.pkl'")
    
    # 测试训练好的模型
    print("\nTesting trained model...")
    test_env = gym.make('Ocean-PathFollowing-beginner-v0')
    # 包装测试环境
    test_env_vec = make_vec_env(lambda: test_env, n_envs=1)
    test_env_vec = VecNormalize(test_env_vec, norm_obs=True, norm_reward=False, training=False)
    # 加载归一化统计
    test_env_vec = VecNormalize.load("vec_normalize_demo.pkl", test_env_vec)
    test_env_vec.training = False
    test_env_vec.norm_reward = False
    
    obs = test_env_vec.reset()
    total_reward = 0
    for step in range(500):
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, done, info = test_env_vec.step(action)
        total_reward += reward[0]
        
        if done[0]:
            break
    
    print(f"\n✓ Test episode finished:")
    print(f"  Total steps: {step + 1}")
    print(f"  Total reward: {total_reward:.2f}")
    
    test_env_vec.close()
    env.close()


def demo_rl_evaluation():
    """演示如何加载和评估已训练的 RL 模型"""
    print("\n" + "=" * 70)
    print("Demo 4: Evaluating Pre-trained RL Model")
    print("=" * 70)
    
    try:
        from stable_baselines3 import PPO
    except ImportError:
        print("\n⚠️  Stable-Baselines3 not installed.")
        return
    
    try:
        # 加载模型
        print("\nLoading pre-trained model...")
        model = PPO.load("ppo_pathfollowing_demo")
        
        # 在不同任务上测试
        tasks = [
            'Ocean-PathFollowing-beginner-v0',
            'Ocean-ObstacleAvoidance-beginner-v0',
        ]
        
        for task_name in tasks:
            print(f"\nTesting on {task_name}...")
            env = gym.make(task_name)
            obs, info = env.reset(seed=42)
            
            total_reward = 0
            for step in range(500):
                action, _states = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                
                if terminated or truncated:
                    break
            
            print(f"  Steps: {step + 1}, Reward: {total_reward:.2f}, Success: {terminated}")
            env.close()
            
    except FileNotFoundError:
        print("\n⚠️  Pre-trained model not found. Run demo_rl_training() first.")


# ============================================================================
# 方法 3: 混合控制方法
# ============================================================================

class HybridController:
    """
    混合控制器：结合传统控制和学习方法
    
    - 使用 LOS 作为基础控制
    - 使用 RL 进行微调和优化
    """
    
    def __init__(self, los_weight: float = 0.7, rl_weight: float = 0.3):
        self.los_controller = LOSController()
        self.los_weight = los_weight
        self.rl_weight = rl_weight
        self.rl_model = None
    
    def set_rl_model(self, model):
        """设置 RL 模型"""
        self.rl_model = model
    
    def compute_action(self, obs, env) -> np.ndarray:
        """
        计算混合动作
        
        Args:
            obs: 观测
            env: 环境实例
            
        Returns:
            混合控制动作
        """
        # LOS 基础控制
        los_action = self.los_controller.compute_action(env)
        
        # RL 修正（如果有模型）
        if self.rl_model is not None:
            rl_action, _ = self.rl_model.predict(obs, deterministic=True)
            # 加权组合
            action = self.los_weight * los_action + self.rl_weight * rl_action
        else:
            action = los_action
        
        return np.clip(action, [0, -1, -1], [1, 1, 1])


def demo_hybrid_controller():
    """演示混合控制方法"""
    print("\n" + "=" * 70)
    print("Demo 5: Hybrid Controller (LOS + RL)")
    print("=" * 70)
    
    env = gym.make('Ocean-PathFollowing-beginner-v0')
    controller = HybridController(los_weight=0.8, rl_weight=0.2)
    
    # 尝试加载 RL 模型（如果存在）
    try:
        from stable_baselines3 import PPO
        model = PPO.load("ppo_pathfollowing_demo")
        controller.set_rl_model(model)
        print("✓ RL model loaded for hybrid control")
    except:
        print("⚠️  No RL model available, using LOS only")
    
    obs, info = env.reset(seed=42)
    total_reward = 0
    
    print("\nRunning hybrid controller...")
    
    for step in range(500):
        action = controller.compute_action(obs, env.unwrapped)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        
        if step % 100 == 0:
            print(f"  Step {step}: Reward={total_reward:.2f}")
        
        if terminated or truncated:
            break
    
    print(f"\n✓ Episode finished: Steps={step+1}, Reward={total_reward:.2f}")
    env.close()


# ============================================================================
# 主函数
# ============================================================================

def main():
    """运行所有演示"""
    print("\n" + "=" * 70)
    print("Gym-Ocean Control Methods Demo")
    print("=" * 70)
    print("\nThis demo shows different control methods for solving tasks:")
    print("  1. PID Controller (classical control)")
    print("  2. LOS Controller (guidance-based)")
    print("  3. RL Training (Stable-Baselines3 PPO)")
    print("  4. RL Evaluation")
    print("  5. Hybrid Controller (LOS + RL)")
    
    # 运行演示
    demo_pid_controller()
    demo_los_controller()
    
    # RL 演示（可选，因为需要安装额外库）
    print("\n" + "=" * 70)
    print("Reinforcement Learning Demos (requires stable-baselines3)")
    print("=" * 70)
    
    user_input = input("\nRun RL training demo? (y/n): ").lower()
    if user_input == 'y':
        demo_rl_training()
        demo_rl_evaluation()
        demo_hybrid_controller()
    else:
        print("\nSkipping RL demos.")
    
    print("\n" + "=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    print("\n💡 Next steps:")
    print("  - Tune PID parameters for better performance")
    print("  - Train RL agents for longer (1M+ steps)")
    print("  - Try different RL algorithms (SAC, TD3, DQN)")
    print("  - Test on harder scenarios (intermediate, expert)")
    print("  - Implement your own custom controller")


if __name__ == "__main__":
    main()


