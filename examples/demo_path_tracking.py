#!/usr/bin/env python3
"""
路径跟踪效果演示 - 使用 PyVista 3D 渲染

展示 AUV 沿路径跟踪的完整过程，包括:
- 3D 实时渲染
- 路径跟踪控制
- 洋流和涡旋效果

使用方法:
    python examples/demo_path_tracking.py
"""

import numpy as np
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import EnvironsConfig
from gym_ocean.environment.ocean.configs import EddyConfig


class SimplePathController:
    """简单的路径跟踪控制器"""
    
    def __init__(self, kp_heading=2.0, kp_depth=1.5, base_speed=0.5):
        self.kp_heading = kp_heading
        self.kp_depth = kp_depth
        self.base_speed = base_speed
    
    def compute_action(self, vehicle_pos, vehicle_att, target_pos):
        """
        计算控制动作
        
        Args:
            vehicle_pos: AUV 当前位置 [x, y, z]
            vehicle_att: AUV 当前姿态 [roll, pitch, yaw]
            target_pos: 目标位置 [x, y, z]
        
        Returns:
            action: [surge, sway, heave] 或相应的控制输入
        """
        # 计算到目标的向量
        diff = target_pos - vehicle_pos
        dist = np.linalg.norm(diff[:2])
        
        # 期望航向
        desired_yaw = np.arctan2(diff[1], diff[0])
        current_yaw = vehicle_att[2] if len(vehicle_att) > 2 else 0
        
        # 航向误差 (归一化到 [-pi, pi])
        yaw_error = desired_yaw - current_yaw
        while yaw_error > np.pi:
            yaw_error -= 2 * np.pi
        while yaw_error < -np.pi:
            yaw_error += 2 * np.pi
        
        # 深度误差
        depth_error = target_pos[2] - vehicle_pos[2]
        
        # 控制输出
        surge = self.base_speed  # 前进速度
        sway = np.clip(self.kp_heading * yaw_error, -1.0, 1.0)  # 转向
        heave = np.clip(self.kp_depth * depth_error, -0.5, 0.5)  # 升降
        
        return np.array([surge, sway, heave])


def main():
    print("="*60)
    print("路径跟踪效果演示 (PyVista 3D)")
    print("="*60)
    
    # 创建涡旋配置
    eddy_configs = [
        EddyConfig(
            center=np.array([50.0, 15.0]),
            strength=0.35,
            radius=22.0,
            rotation=1,
            depth_range=(-100.0, 0.0)
        ),
        EddyConfig(
            center=np.array([85.0, -10.0]),
            strength=0.3,
            radius=18.0,
            rotation=-1,
            depth_range=(-100.0, 0.0)
        ),
    ]
    
    print("\n创建环境...")
    env = PathFollowingEnv(
        env=EnvironsConfig.create(
            path='random_3d',
            ocean='moderate',
            obstacles='sparse',
            terrain='complex'
        ),
        render_mode='pyvista'
    )
    
    obs, info = env.reset(seed=123)
    
    # 注入涡旋
    if hasattr(env, 'current') and hasattr(env.current, 'eddy_field'):
        env.current.eddy_field._eddies = eddy_configs
        env.current.eddy_field.config.enabled = True
    
    # 获取路径信息
    waypoints = env.path.waypoints
    print(f"  路径航点数: {len(waypoints)}")
    print(f"  起点: {waypoints[0].round(1)}")
    print(f"  终点: {waypoints[-1].round(1)}")
    print(f"  AUV 初始位置: {env.vehicle.position.round(1)}")
    
    # 创建控制器
    controller = SimplePathController(kp_heading=2.5, kp_depth=2.0, base_speed=0.4)
    
    print("\n开始路径跟踪...")
    print("  (PyVista 窗口将显示实时 3D 视图)")
    print("  (关闭窗口或完成任务后结束)")
    
    current_waypoint_idx = 0
    waypoint_radius = 5.0  # 到达航点的判定半径
    
    max_steps = 1000
    for step in range(max_steps):
        # 获取当前目标航点
        if current_waypoint_idx < len(waypoints):
            target = waypoints[current_waypoint_idx]
        else:
            target = waypoints[-1]
        
        # 检查是否到达当前航点
        dist_to_target = np.linalg.norm(env.vehicle.position - target)
        if dist_to_target < waypoint_radius and current_waypoint_idx < len(waypoints) - 1:
            current_waypoint_idx += 1
            print(f"  ✓ 到达航点 {current_waypoint_idx}/{len(waypoints)}")
        
        # 计算控制动作
        attitude = env.vehicle.attitude if hasattr(env.vehicle, 'attitude') else np.zeros(3)
        action = controller.compute_action(env.vehicle.position, attitude, target)
        
        # 执行动作
        obs, reward, terminated, truncated, info = env.step(action)
        
        # 渲染
        env.render()
        
        # 打印进度
        if step % 100 == 0:
            progress = (current_waypoint_idx / len(waypoints)) * 100
            print(f"  Step {step}: 进度 {progress:.0f}%, 位置 {env.vehicle.position[:2].round(1)}")
        
        # 检查完成
        if terminated:
            print(f"\n✓ 任务完成! 用时 {step} 步")
            break
        if truncated:
            print(f"\n✗ 任务超时/失败 at step {step}")
            break
    
    # 显示最终统计
    print("\n" + "="*60)
    print("最终统计:")
    print(f"  总步数: {step + 1}")
    print(f"  到达航点: {current_waypoint_idx}/{len(waypoints)}")
    print(f"  最终位置: {env.vehicle.position.round(1)}")
    print("="*60)
    
    env.close()
    print("\n演示结束!")


if __name__ == '__main__':
    main()
