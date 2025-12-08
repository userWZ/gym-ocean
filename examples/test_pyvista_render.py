#!/usr/bin/env python3
"""
测试 PyVista 渲染模式的 env.render()

使用方法:
    python examples/test_pyvista_render.py
"""

import numpy as np
from gym_ocean.envs import PathFollowingEnv
from gym_ocean.envs.world import WorldConfig
from gym_ocean.environment.ocean.configs import EddyConfig


def main():
    print("="*60)
    print("测试 PyVista 渲染模式")
    print("="*60)
    
    # 创建涡旋配置
    eddy_configs = [
        EddyConfig(
            center=np.array([40.0, 10.0]),
            strength=0.4,
            radius=20.0,
            rotation=1,
            depth_range=(-100.0, 0.0)
        ),
        EddyConfig(
            center=np.array([80.0, -15.0]),
            strength=0.3,
            radius=18.0,
            rotation=-1,
            depth_range=(-100.0, 0.0)
        ),
    ]
    
    print("\n创建环境 (render_mode='pyvista')...")
    env = PathFollowingEnv(
        world=WorldConfig.create(
            path='random_3d',
            ocean='moderate',
            obstacles='sparse',
            terrain='complex'
        ),
        render_mode='pyvista'  # 使用 PyVista 渲染
    )
    
    obs, info = env.reset(seed=42)
    
    # 注入涡旋
    if hasattr(env, 'current') and hasattr(env.current, 'eddy_field'):
        env.current.eddy_field._eddies = eddy_configs
        env.current.eddy_field.config.enabled = True
        print("  已添加涡旋")
    
    print(f"  AUV 初始位置: {env.vehicle.position}")
    print(f"  路径航点: {len(env.path.waypoints)}")
    
    print("\n开始仿真循环...")
    print("  (关闭 PyVista 窗口结束仿真)")
    
    n_steps = 200
    for step in range(n_steps):
        # 简单的前进动作
        action = np.array([0.3, 0.0, 0.0])
        
        obs, reward, terminated, truncated, info = env.step(action)
        
        # 渲染 - 这会更新 PyVista 窗口
        env.render()
        
        if step % 50 == 0:
            print(f"  Step {step}: 位置 = {env.vehicle.position[:2].round(1)}")
        
        if terminated or truncated:
            print(f"\n  Episode 结束于 step {step}")
            break
    
    print("\n关闭环境...")
    env.close()
    print("完成!")


if __name__ == '__main__':
    main()
