"""
动态障碍物可视化 Demo

展示动态障碍物（不同运动模式）和岩石地形的 PyVista 3D 渲染效果。
"""

import numpy as np
from pathlib import Path

from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import load_env_config, EnvironsConfig, TaskConfig


def main():
    print("=" * 60)
    print("Dynamic Obstacles Visualization Demo")
    print("=" * 60)
    print()

    # 创建输出目录
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 创建环境（使用岩石地形 + 动态障碍物）
    print("Creating environment with dynamic obstacles...")
    config = load_env_config()
    
    # 配置环境（海洋和地形）
    config.env = EnvironsConfig.create(
        ocean='moderate',
        terrain={
            'preset': 'rocky',
            'rock_features': {
                'count': 15,
                'height_range': [5, 15],
                'radius_range': [10, 25],
            },
            'noise_amplitude': 2.0,
        }
    )
    
    # 配置任务（路径和障碍物）- 使用 task_config 字段
    config.task_config = TaskConfig.create(
        path='curved',
        obstacles={
            'count': 10,
            'moving': True,
            'moving_ratio': 1.0,
            'placement': 'on_path',
        }
    )
    
    env = PathFollowingEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=46)

    # 统计障碍物类型
    pattern_counts = {}
    for obstacle in env.obstacles:
        pattern = getattr(obstacle, 'movement_pattern', None)
        name = pattern.value if pattern else 'static'
        pattern_counts[name] = pattern_counts.get(name, 0) + 1

    print(f"Task: {env.task_name}")
    print(f"Obstacles: {len(env.obstacles)}")
    for name, count in pattern_counts.items():
        print(f"  - {name}: {count}")
    print(f"Terrain: rocky with {config.env.terrain.rock_features.get('count', 0)} rocks")
    print(f"Vehicle position: {env.vehicle.position}")
    print()

    # 渲染初始状态
    print("Rendering initial state...")
    env.render()
    
    # 截图保存
    screenshot_path = output_dir / "dynamic_obstacles.png"
    env.renderer.plotter.screenshot(str(screenshot_path))
    print(f"Screenshot saved: {screenshot_path}")
    
    # 显示交互窗口，等待用户关闭
    print("\n>>> 请在 3D 窗口中查看场景，关闭窗口后继续...")
    env.renderer.plotter.show()
    
    # 用户关闭窗口后继续
    print("\n继续执行仿真...")
    
    # 重置渲染器（重新创建 plotter）
    env.renderer.reset()
    
    # 运行仿真展示障碍物运动
    for step in range(100):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        
        if step % 20 == 0:
            env.render()
            if len(env.obstacles) > 0:
                print(f"Step {step}: obstacle[0] at {env.obstacles[0].position[:2].round(1)}")
            else:
                print(f"Step {step}: no obstacles")
        
        if terminated or truncated:
            break

    # 保存最终状态截图
    final_path = output_dir / "dynamic_obstacles_final.png"
    env.renderer.plotter.screenshot(str(final_path))
    print(f"Final screenshot saved: {final_path}")
    
    # 显示最终状态
    print("\n>>> 查看仿真后的状态，关闭窗口后结束...")
    env.renderer.plotter.show()

    env.close()
    print("\n✓ Dynamic obstacles demo completed!")


if __name__ == "__main__":
    main()
