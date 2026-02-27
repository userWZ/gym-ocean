#!/usr/bin/env python3
"""直接检查传感器读数"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import gym_ocean


def check_sensors():
    scenario = "terrain_following/curriculum/stage5_full"
    
    print(f"\n{'='*80}")
    print(f"传感器读数检查")
    print(f"{'='*80}")
    
    env = gym_ocean.make(scenario, render_mode=None)
    unwrapped = env.unwrapped
    
    obs, info = env.reset(seed=42)
    
    print(f"\n环境状态:")
    print(f"  obstacles count: {len(unwrapped.obstacles)}")
    print(f"  terrain: {type(unwrapped.terrain).__name__}")
    print(f"  vehicle position: {unwrapped.vehicle.position}")
    
    # 检查 sensor_system 的 nearby_obstacles
    ss = unwrapped.sensor_system
    print(f"\n传感器系统状态:")
    print(f"  nearby_obstacles count: {len(ss.nearby_obstacles)}")
    
    # 获取传感器读数
    readings = ss.get_sensor_readings()
    print(f"  sensor_readings shape: {readings.shape}")
    print(f"  sensor_readings min: {readings.min():.4f}")
    print(f"  sensor_readings max: {readings.max():.4f}")
    print(f"  sensor_readings mean: {readings.mean():.4f}")
    print(f"  non-zero readings: {(readings > 0).sum()}/{readings.size}")
    
    # 手动更新传感器
    print(f"\n手动更新传感器...")
    ss.update_nearby_obstacles(unwrapped.vehicle, unwrapped.obstacles)
    print(f"  after update - nearby_obstacles count: {len(ss.nearby_obstacles)}")
    
    ss.update_sensor_readings(unwrapped.vehicle)
    readings = ss.get_sensor_readings()
    print(f"  after update - sensor_readings min: {readings.min():.4f}")
    print(f"  after update - sensor_readings max: {readings.max():.4f}")
    print(f"  after update - non-zero readings: {(readings > 0).sum()}/{readings.size}")
    
    # 检查障碍物与车辆距离
    print(f"\n障碍物距离分析:")
    for i, obs in enumerate(unwrapped.obstacles):
        dist = np.linalg.norm(obs.position - unwrapped.vehicle.position)
        print(f"  obstacle {i}: pos={obs.position}, dist={dist:.2f}m, radius={obs.radius:.2f}m")
        print(f"    in_range = {dist - obs.radius <= ss.sonar_range}")
    
    # 执行一步，再检查
    print(f"\n执行随机动作...")
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    
    readings = ss.get_sensor_readings()
    print(f"  after step - nearby_obstacles count: {len(ss.nearby_obstacles)}")
    print(f"  after step - sensor_readings min: {readings.min():.4f}")
    print(f"  after step - sensor_readings max: {readings.max():.4f}")
    print(f"  after step - non-zero readings: {(readings > 0).sum()}/{readings.size}")
    
    # 测试修复后的奖励函数
    print(f"\n测试修复后的奖励函数:")
    
    # 模拟不同的传感器读数场景
    from gym_ocean.envs.terrain_following.rewards import TerrainFollowingReward
    
    # 创建一个测试用的 reward model
    test_reward = TerrainFollowingReward(
        tracking_cfg={},
        clearance_cfg={},
        obstacle_cfg={'danger_zone': 0.35, 'collision_penalty': -10.0, 'safe_distance_bonus': 1.0},
        target_clearance=7.0,
        accept_rad=5.0
    )
    
    test_cases = [
        ("无障碍物（全0）", np.zeros((15, 15))),
        ("远距离障碍物", np.full((15, 15), 0.1)),
        ("中等距离障碍物", np.full((15, 15), 0.5)),
        ("接近危险区域", np.full((15, 15), 0.7)),
        ("非常接近", np.full((15, 15), 0.9)),
        ("前方有障碍物", np.concatenate([np.zeros((15, 6)), np.full((15, 3), 0.8), np.zeros((15, 6))], axis=1)),
    ]
    
    for name, readings in test_cases:
        reward = test_reward._compute_obstacle_avoidance_reward(
            readings, False, 25.0, [140, 140], [15, 15]
        )
        print(f"  {name}: reward={reward:.3f}")
    
    env.close()


if __name__ == "__main__":
    check_sensors()
