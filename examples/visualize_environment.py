"""
可视化 gym_ocean 环境

展示：
- AUV 轨迹
- 路径/航点
- 障碍物（静态和动态）
- 洋流场（如果存在）

使用方法:
    python examples/visualize_environment.py
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import gym_ocean


def visualize_environment(env_id: str, n_steps: int = 100, seed: int = 42):
    """
    可视化指定环境。

    Args:
        env_id: 环境ID
        n_steps: 仿真步数
        seed: 随机种子
    """
    print(f"\n{'='*60}")
    print(f"可视化环境: {env_id}")
    print(f"{'='*60}")

    # 创建环境
    env = gym.make(env_id)
    obs, info = env.reset(seed=seed)

    # 获取环境属性
    has_obstacles = hasattr(env.unwrapped, 'obstacles') and len(env.unwrapped.obstacles) > 0
    has_current = hasattr(env.unwrapped, 'current') and env.unwrapped.current is not None
    has_path = hasattr(env.unwrapped, 'path') and env.unwrapped.path is not None

    print(f"路径: {'有' if has_path else '无'}")
    print(f"障碍物: {len(env.unwrapped.obstacles) if has_obstacles else 0} 个")
    if has_obstacles:
        moving = sum(1 for obs in env.unwrapped.obstacles if hasattr(obs, 'update'))
        print(f"  - 静态: {len(env.unwrapped.obstacles) - moving}")
        print(f"  - 动态: {moving}")
    print(f"洋流: {'有' if has_current else '无'}")
    if has_current:
        print(f"  - 类型: {env.unwrapped.current.__class__.__name__}")

    # 收集轨迹数据
    positions = []
    obstacle_positions_over_time = []

    vehicle_pos = env.unwrapped.vehicle.position.copy()
    positions.append(vehicle_pos)

    print(f"\n运行仿真 {n_steps} 步...")

    for step in range(n_steps):
        # 简单的随机动作（实际使用时替换为控制器）
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        # 记录位置
        vehicle_pos = env.unwrapped.vehicle.position.copy()
        positions.append(vehicle_pos)

        # 记录动态障碍物位置
        if has_obstacles:
            obs_pos = []
            for obstacle in env.unwrapped.obstacles:
                obs_pos.append(obstacle.position.copy())
            obstacle_positions_over_time.append(obs_pos)

        if terminated or truncated:
            print(f"Episode 在步骤 {step} 结束")
            break

    positions = np.array(positions)

    # 创建图形
    fig = plt.figure(figsize=(16, 6))

    # === 子图1: 3D 环境视图 ===
    ax1 = fig.add_subplot(131, projection='3d')

    # 绘制 AUV 轨迹
    ax1.plot(positions[:, 0], positions[:, 1], positions[:, 2],
             'b-', linewidth=2, label='AUV 轨迹')
    ax1.scatter(positions[0, 0], positions[0, 1], positions[0, 2],
                c='g', s=100, marker='o', label='起点')
    ax1.scatter(positions[-1, 0], positions[-1, 1], positions[-1, 2],
                c='r', s=100, marker='x', label='终点')

    # 绘制参考路径
    if has_path:
        path = env.unwrapped.path
        if hasattr(path, 'waypoints'):
            wps = path.waypoints
        elif hasattr(path, 'wps'):
            wps = path.wps
        else:
            # 采样路径点
            path_length = getattr(path, 'length', 100)
            s_values = np.linspace(0, path_length, 50)
            wps = np.array([path(s) for s in s_values])

        ax1.plot(wps[:, 0], wps[:, 1], wps[:, 2],
                 'g--', linewidth=2, alpha=0.7, label='参考路径')
        ax1.scatter(wps[:, 0], wps[:, 1], wps[:, 2],
                    c='g', s=30, alpha=0.5)

    # 绘制障碍物
    if has_obstacles:
        for i, obstacle in enumerate(env.unwrapped.obstacles):
            # 创建球体
            u = np.linspace(0, 2 * np.pi, 15)
            v = np.linspace(0, np.pi, 10)
            r = obstacle.radius
            x = r * np.outer(np.cos(u), np.sin(v)) + obstacle.position[0]
            y = r * np.outer(np.sin(u), np.sin(v)) + obstacle.position[1]
            z = r * np.outer(np.ones(np.size(u)), np.cos(v)) + obstacle.position[2]

            # 动态障碍物用不同颜色
            color = 'orange' if hasattr(obstacle, 'update') else 'red'
            alpha = 0.6 if hasattr(obstacle, 'update') else 0.4
            ax1.plot_surface(x, y, z, color=color, alpha=alpha)

    ax1.set_xlabel('X (North) [m]')
    ax1.set_ylabel('Y (East) [m]')
    ax1.set_zlabel('Z (Down) [m]')
    ax1.set_title(f'3D 环境视图\n{env_id}')
    ax1.legend(loc='upper left')

    # 反转 Z 轴（水下为负）
    ax1.invert_zaxis()

    # === 子图2: XY 平面视图（俯视图） ===
    ax2 = fig.add_subplot(132)

    ax2.plot(positions[:, 0], positions[:, 1], 'b-', linewidth=2, label='AUV 轨迹')
    ax2.scatter(positions[0, 0], positions[0, 1], c='g', s=100, marker='o', label='起点')
    ax2.scatter(positions[-1, 0], positions[-1, 1], c='r', s=100, marker='x', label='终点')

    if has_path:
        ax2.plot(wps[:, 0], wps[:, 1], 'g--', linewidth=2, alpha=0.7, label='参考路径')

    if has_obstacles:
        for obstacle in env.unwrapped.obstacles:
            color = 'orange' if hasattr(obstacle, 'update') else 'red'
            circle = plt.Circle((obstacle.position[0], obstacle.position[1]),
                               obstacle.radius, color=color, alpha=0.5)
            ax2.add_patch(circle)

    ax2.set_xlabel('X (North) [m]')
    ax2.set_ylabel('Y (East) [m]')
    ax2.set_title('XY 平面视图（俯视图）')
    ax2.legend()
    ax2.axis('equal')
    ax2.grid(True, alpha=0.3)

    # === 子图3: XZ 平面视图（侧视图） ===
    ax3 = fig.add_subplot(133)

    ax3.plot(positions[:, 0], positions[:, 2], 'b-', linewidth=2, label='AUV 轨迹')
    ax3.scatter(positions[0, 0], positions[0, 2], c='g', s=100, marker='o', label='起点')
    ax3.scatter(positions[-1, 0], positions[-1, 2], c='r', s=100, marker='x', label='终点')

    if has_path:
        ax3.plot(wps[:, 0], wps[:, 2], 'g--', linewidth=2, alpha=0.7, label='参考路径')

    if has_obstacles:
        for obstacle in env.unwrapped.obstacles:
            color = 'orange' if hasattr(obstacle, 'update') else 'red'
            circle = plt.Circle((obstacle.position[0], obstacle.position[2]),
                               obstacle.radius, color=color, alpha=0.5)
            ax3.add_patch(circle)

    ax3.set_xlabel('X (North) [m]')
    ax3.set_ylabel('Z (Depth) [m]')
    ax3.set_title('XZ 平面视图（侧视图）')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.invert_yaxis()  # 深度向下

    plt.tight_layout()
    env.close()

    return fig


def visualize_all_scenarios():
    """可视化所有主要场景。"""
    scenarios = [
        ('Ocean-TrajectoryTracking-beginner-v0', 'Beginner: 无障碍物，无洋流'),
        ('Ocean-TrajectoryTracking-intermediate-v0', 'Intermediate: 5个静态障碍物'),
        ('Ocean-TrajectoryTracking-expert-v0', 'Expert: 8个障碍物 + JONSWAP洋流'),
        ('Ocean-TrajectoryTracking-moving_obstacles-v0', 'Moving: 动态+静态障碍物'),
    ]

    print("\n" + "="*70)
    print("gym_ocean 环境可视化")
    print("="*70)

    for env_id, description in scenarios:
        print(f"\n{description}")
        try:
            fig = visualize_environment(env_id, n_steps=100)
            plt.savefig(f'env_visualization_{env_id.split("-")[2]}.png', dpi=150, bbox_inches='tight')
            print(f"已保存: env_visualization_{env_id.split('-')[2]}.png")
        except Exception as e:
            print(f"错误: {e}")

    plt.show()


def visualize_single_environment():
    """交互式选择并可视化单个环境。"""
    print("\n" + "="*70)
    print("可用环境:")
    print("="*70)

    envs = [
        ('1', 'Ocean-TrajectoryTracking-beginner-v0', 'Beginner (无障碍物)'),
        ('2', 'Ocean-TrajectoryTracking-intermediate-v0', 'Intermediate (静态障碍物)'),
        ('3', 'Ocean-TrajectoryTracking-expert-v0', 'Expert (障碍物+JONSWAP洋流)'),
        ('4', 'Ocean-TrajectoryTracking-moving_obstacles-v0', 'Moving Obstacles (动态障碍物)'),
        ('5', 'Ocean-PathFollowing-expert-v0', 'Path Following Expert'),
    ]

    for key, env_id, desc in envs:
        print(f"  [{key}] {desc}")
        print(f"      {env_id}")

    print("\n输入编号选择环境 (或直接输入环境ID):")
    choice = input("> ").strip()

    # 解析选择
    env_id = None
    for key, eid, _ in envs:
        if choice == key:
            env_id = eid
            break

    if env_id is None:
        env_id = choice  # 假设用户直接输入了环境ID

    try:
        fig = visualize_environment(env_id, n_steps=200)
        plt.show()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == '--all':
            visualize_all_scenarios()
        else:
            # 直接指定环境ID
            visualize_environment(sys.argv[1], n_steps=200)
            plt.show()
    else:
        visualize_single_environment()
