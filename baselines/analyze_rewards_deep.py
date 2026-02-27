#!/usr/bin/env python3
"""深入分析避障奖励函数的问题"""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from stable_baselines3 import PPO
import gym_ocean


def analyze_rewards():
    model_path = "baselines/results/terrain_following/curriculum/stage5_full_ppo_20260114_162747/best_model.zip"
    scenario = "terrain_following/curriculum/stage5_full"
    
    print(f"\n{'='*80}")
    print(f"避障奖励深度分析")
    print(f"{'='*80}")
    
    model = PPO.load(model_path)
    env = gym_ocean.make(scenario, render_mode=None)
    
    # 获取环境的 unwrapped 版本来访问内部状态
    unwrapped = env.unwrapped
    
    obs, info = env.reset(seed=42)
    
    print(f"\n配置信息:")
    # 从 reward_configs 获取参数
    if hasattr(unwrapped, 'obstacle_avoidance_config'):
        obs_config = unwrapped.obstacle_avoidance_config
        print(f"  obstacle_avoidance_config: {obs_config}")
    
    # 获取 sensor_system 配置
    if hasattr(unwrapped, 'sensor_system'):
        ss = unwrapped.sensor_system
        print(f"  sensor_system.sonar_range: {ss.sonar_range}")
        print(f"  sensor_system.sensor_span: {ss.sensor_span}")
        print(f"  sensor_system.sensor_suite: {ss.sensor_suite}")
    
    # 获取障碍物列表
    if hasattr(unwrapped, 'obstacles'):
        print(f"  obstacles count: {len(unwrapped.obstacles)}")
        for i, obs in enumerate(unwrapped.obstacles[:3]):
            print(f"    obstacle {i}: pos={obs.position}, radius={obs.radius}")
    
    # 获取地形信息
    if hasattr(unwrapped, 'terrain'):
        print(f"  terrain: {type(unwrapped.terrain).__name__}")
    
    # 收集传感器读数统计
    sensor_mins = []
    sensor_means = []
    front_mins = []
    obstacle_rewards = []
    
    print(f"\n前 50 步的传感器和奖励分析:")
    print("-" * 100)
    
    done = False
    step = 0
    while not done and step < 100:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        step += 1
        
        # 从环境获取最新的传感器读数
        if hasattr(unwrapped, 'sensor_system') and unwrapped.sensor_system is not None:
            readings = unwrapped.sensor_system.get_sensor_readings()
            if readings is None:
                continue
            min_reading = np.min(readings)
            mean_reading = np.mean(readings)
            
            # 分析前方扇区
            sensor_suite = [21, 15]  # 从配置
            n_horizontal = sensor_suite[0]
            center_start = max(0, n_horizontal // 2 - 2)
            center_end = min(n_horizontal, n_horizontal // 2 + 3)
            
            if readings.ndim == 2:
                front_readings = readings[:, center_start:center_end]
            else:
                front_readings = readings[center_start:center_end]
            front_min = np.min(front_readings)
            
            sensor_mins.append(min_reading)
            sensor_means.append(mean_reading)
            front_mins.append(front_min)
            
            # 获取 obstacle_avoidance 奖励
            reward_info = info.get('rewards', {})
            obs_rew = reward_info.get('raw_obstacle_avoidance', 0)
            obstacle_rewards.append(obs_rew)
            
            if step <= 20 or step % 20 == 0 or done:
                print(f"Step {step:3d}: sensor_min={min_reading:.4f}, sensor_mean={mean_reading:.4f}, "
                      f"front_min={front_min:.4f}, obs_rew={obs_rew:.2f}, "
                      f"in_danger={min_reading < 0.35}, front_close={front_min < 0.4}")
    
    print(f"\n{'='*80}")
    print(f"统计分析 ({step} 步)")
    print(f"{'='*80}")
    
    if sensor_mins:
        arr_mins = np.array(sensor_mins)
        arr_means = np.array(sensor_means)
        arr_fronts = np.array(front_mins)
        arr_obs_rew = np.array(obstacle_rewards)
        
        print(f"\n传感器读数分布:")
        print(f"  最小读数 (min_reading):")
        print(f"    范围: [{arr_mins.min():.4f}, {arr_mins.max():.4f}]")
        print(f"    均值: {arr_mins.mean():.4f}")
        print(f"    中位数: {np.median(arr_mins):.4f}")
        print(f"    标准差: {arr_mins.std():.4f}")
        
        print(f"\n  平均读数 (mean_reading):")
        print(f"    范围: [{arr_means.min():.4f}, {arr_means.max():.4f}]")
        print(f"    均值: {arr_means.mean():.4f}")
        
        print(f"\n  前方读数 (front_min):")
        print(f"    范围: [{arr_fronts.min():.4f}, {arr_fronts.max():.4f}]")
        print(f"    均值: {arr_fronts.mean():.4f}")
        
        print(f"\n避障奖励分析:")
        print(f"  obstacle_avoidance 范围: [{arr_obs_rew.min():.2f}, {arr_obs_rew.max():.2f}]")
        print(f"  obstacle_avoidance 均值: {arr_obs_rew.mean():.2f}")
        
        # 分析各区域的比例
        danger_ratio = (arr_mins < 0.35).mean() * 100
        front_close_ratio = (arr_fronts < 0.4).mean() * 100
        safe_ratio = (arr_mins > 0.5).mean() * 100
        
        print(f"\n区域分布:")
        print(f"  危险区域 (min < 0.35): {danger_ratio:.1f}%")
        print(f"  前方接近 (front < 0.4): {front_close_ratio:.1f}%")
        print(f"  安全区域 (min > 0.5): {safe_ratio:.1f}%")
    
    env.close()
    
    # 分析根本问题
    print(f"\n{'='*80}")
    print(f"问题诊断")
    print(f"{'='*80}")
    
    if sensor_mins:
        avg_min = np.mean(sensor_mins)
        if avg_min < 0.35:
            print(f"\n⚠️  问题: 传感器最小读数持续低于 danger_zone (0.35)")
            print(f"   这表明：")
            print(f"   1. 地形本身被当作障碍物？(岩石/海底)")
            print(f"   2. 或者障碍物太密集，无法躲避")
            print(f"   3. 或者 danger_zone 阈值设置过高")
        
        if np.mean(front_mins) < 0.4:
            print(f"\n⚠️  问题: 前方传感器持续触发接近惩罚")
            print(f"   前方扇区平均读数: {np.mean(front_mins):.4f}")
            print(f"   这可能是因为地形跟踪任务本身就需要接近海底")


if __name__ == "__main__":
    analyze_rewards()
