"""
海底地形跟踪路径可视化 Demo

展示 terrain_following 模式生成的贴近海底的路径，
以及 AUV 沿路径导航的 PyVista 3D 渲染效果。
"""

import numpy as np
from pathlib import Path

from gym_ocean.envs import PathFollowingEnv
from gym_ocean.config import load_env_config, create_env_from_config


def main():
    print("=" * 60)
    print("Terrain Following Path Visualization Demo")
    print("=" * 60)
    print()

    # 创建输出目录
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 可选择的场景
    scenarios = {
        '1': ('stage1_basic', 'path_following/terrain_following/stage1_basic'),
        '2': ('stage2_slope', 'path_following/terrain_following/stage2_slope'),
        '3': ('stage3_rocky', 'path_following/terrain_following/stage3_rocky'),
        '4': ('stage4_obstacles', 'path_following/terrain_following/stage4_obstacles'),
        '5': ('stage5_full', 'path_following/terrain_following/stage5_full'),
    }

    print("可用场景:")
    for key, (name, _) in scenarios.items():
        print(f"  {key}. {name}")
    print()

    # 选择场景（默认 stage3_rocky）
    choice = input("选择场景 (1-5, 默认 3): ").strip() or '3'
    stage_name, scenario_path = scenarios.get(choice, scenarios['3'])

    print(f"\n加载场景: {stage_name}...")
    
    # 创建环境
    env = create_env_from_config(scenario_path, render_mode='pyvista')
    obs, info = env.reset(seed=42)

    # 获取环境信息 (使用 _world 私有属性)
    world = env._world
    terrain = world.terrain

    print(f"\n场景信息:")
    print(f"  - 任务: {env.task_name}")
    print(f"  - 航点数量: {len(world.path.waypoints) if hasattr(world.path, 'waypoints') else 'N/A'}")
    print(f"  - 障碍物: {len(env.obstacles)}")
    print(f"  - 地形: {world.metadata.get('terrain_preset', 'N/A')}")
    
    if terrain is not None:
        print(f"  - 海底深度范围: [{terrain.min_seafloor_z:.1f}m, {terrain.max_seafloor_z:.1f}m]")
    
    # 打印航点与海底距离
    if hasattr(world.path, 'waypoints'):
        print(f"\n航点距海底距离:")
        for i, wp in enumerate(world.path.waypoints):
            seafloor_z = terrain.get_seafloor_z(wp[0], wp[1])
            clearance = wp[2] - seafloor_z
            print(f"  WP{i}: z={wp[2]:.1f}m, 海底={seafloor_z:.1f}m, 距离={clearance:.1f}m")

    print(f"\n  - AUV 初始位置: {env.vehicle.position.round(1)}")
    print()

    # 渲染初始状态
    print("渲染 3D 场景...")
    env.render()
    
    # 显示交互窗口
    print("\n>>> 请在 3D 窗口中查看场景")
    print("    - 可以旋转、缩放查看地形和路径")
    print("    - 关闭窗口后继续仿真...")
    env.renderer.plotter.show()
    
    # 重新初始化渲染器
    env.renderer.initialized = False
    
    # 运行仿真
    print("\n开始仿真，AUV 沿路径导航...")
    
    total_reward = 0
    for step in range(200):
        # 使用零动作（让 PI 控制器自动控制）
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward
        
        # 每 50 步渲染一次
        if step % 50 == 0:
            env.render()
            pos = env.vehicle.position
            if terrain is not None:
                seafloor_z = terrain.get_seafloor_z(pos[0], pos[1])
                clearance = pos[2] - seafloor_z
                print(f"  Step {step:3d}: pos=({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}), "
                      f"离海底={clearance:.1f}m, reward={reward:.3f}")
            else:
                print(f"  Step {step:3d}: pos={pos.round(1)}, reward={reward:.3f}")
        
        if terminated or truncated:
            reason = env.get_termination_reason()
            print(f"\n任务结束: {reason}")
            break

    print(f"\n累计奖励: {total_reward:.2f}")

    # 显示最终状态
    print("\n>>> 查看仿真结果，关闭窗口后结束...")
    env.renderer.plotter.show()

    env.close()
    print("\n✓ Terrain following demo completed!")


if __name__ == "__main__":
    main()
