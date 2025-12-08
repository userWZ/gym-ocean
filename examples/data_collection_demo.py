"""
数据采集任务演示。

演示 DataCollectionEnv 的基本用法：AUV 前往传感器节点收集数据。
"""

import numpy as np

from gym_ocean.envs import DataCollectionEnv, AUVEnv
from gym_ocean.envs.world import WorldConfig


def main():
    """运行数据采集任务演示。"""
    print("=" * 60)
    print("数据采集任务演示 (Data Collection Task Demo)")
    print("=" * 60)

    # 方式 1：直接创建 DataCollectionEnv
    print("\n[1] 直接创建 DataCollectionEnv")

    task_config = {
        'n_nodes': 8,  # 8 个传感器节点
        'collection_radius': 15.0,  # 收集半径
        'max_collections': 3,  # 目标收集 3 次
        'border_x': 150.0,
        'border_y': 150.0,
        'border_z': 80.0,
        # 调整奖励权重以便演示
        'w_distance': -5.0,  # 降低距离惩罚
    }

    # 环境配置（基于默认配置修改）
    from gym_ocean.config import get_default_config
    config = get_default_config()
    config['min_reward'] = -500.0  # 提高最低奖励阈值
    config['max_t_steps'] = 1000   # 允许更多步数

    world = WorldConfig.create(
        path='random_3d',
        ocean='calm',
        obstacles='none',
        terrain='flat'
    )

    env = DataCollectionEnv(
        task_config=task_config,
        world=world,
        thrust_mode='manual',
        config=config
    )

    # 重置环境
    obs, info = env.reset(seed=42)

    print(f"\n环境信息:")
    print(f"  - 观测空间: {env.observation_space.shape}")
    print(f"  - 动作空间: {env.action_space.shape}")
    print(f"  - 传感器节点数: {info['task']['n_nodes']}")
    print(f"  - 收集半径: {info['task']['collection_radius']}m")
    print(f"  - 目标收集次数: {info['task']['max_collections']}")
    print(f"  - 初始目标节点: {info['task']['target_node']}")
    print(f"  - 目标位置: {info['task']['target_position']}")

    # 获取传感器节点信息
    nodes_info = env.get_sensor_nodes_info()
    print(f"\n传感器节点信息:")
    for i, node in enumerate(nodes_info):
        print(f"  节点 {i}: 位置={np.round(node['position'], 1)}, "
              f"缓冲={node['buffer_ratio']:.1%}, λ={node['lambda_rate']}")

    # 运行几步
    print("\n运行仿真...")
    total_reward = 0.0
    collections = 0

    for step in range(500):
        # 简单策略：朝目标方向移动
        target_info = env.get_target_node_info()
        target_pos = np.array(target_info['position'])
        current_pos = env.vehicle.position

        direction = target_pos - current_pos
        distance = np.linalg.norm(direction)
        direction_norm = direction / (distance + 1e-6)

        # 计算期望航向和俯仰
        desired_yaw = np.arctan2(direction[1], direction[0])
        current_yaw = env.vehicle.attitude[2]
        yaw_error = desired_yaw - current_yaw
        # 归一化航向误差到 [-pi, pi]
        while yaw_error > np.pi:
            yaw_error -= 2 * np.pi
        while yaw_error < -np.pi:
            yaw_error += 2 * np.pi

        desired_pitch = np.arctan2(-direction[2], np.sqrt(direction[0]**2 + direction[1]**2))

        # 动作：[thrust, rudder, elevator]
        thrust = 0.7
        rudder = np.clip(yaw_error / np.pi, -1.0, 1.0)
        elevator = np.clip(desired_pitch / (np.pi/4), -1.0, 1.0)

        action = np.array([thrust, rudder, elevator], dtype=np.float32)
        action = np.clip(action, env.action_space.low, env.action_space.high)

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # 检查是否收集了数据
        if info.get('collected', False):
            collections += 1
            print(f"  步骤 {step}: 收集数据! 新目标节点 {info.get('target_node', '?')}, "
                  f"数据量={info.get('data_collected', 0):.0f}")

        if terminated or truncated:
            if truncated:
                collision = info.get('collision', {})
                print(f"  步骤 {step}: 仿真被截断")
                print(f"    碰撞信息: {collision}")
                print(f"    AUV位置: {env.vehicle.position}")
            break

    print(f"\n仿真结束:")
    print(f"  - 总步数: {step + 1}")
    print(f"  - 总奖励: {total_reward:.2f}")
    print(f"  - 收集次数: {collections}")
    print(f"  - 是否成功: {terminated and not truncated}")

    env.close()

    # 方式 2：通过 AUVEnv 工厂创建
    print("\n" + "=" * 60)
    print("[2] 通过 AUVEnv(task='data_collection') 创建")

    env2 = AUVEnv(
        task='data_collection',
        task_config={'n_nodes': 5, 'max_collections': 2},
    )

    obs, info = env2.reset()
    print(f"  - 任务类型: {info['task']['task_name']}")
    print(f"  - 传感器节点数: {info['task']['n_nodes']}")

    env2.close()

    print("\n演示完成!")


if __name__ == '__main__':
    main()
