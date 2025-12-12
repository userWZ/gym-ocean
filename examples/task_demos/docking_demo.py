"""
Docking 任务可视化 Demo

展示对接任务的 PyVista 3D 渲染效果。
"""

import numpy as np
from pathlib import Path

from gym_ocean.envs import DockingEnv
from gym_ocean.config import load_env_config


def main():
    print("=" * 60)
    print("Docking Task Visualization Demo")
    print("=" * 60)
    print()

    # 创建输出目录
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # 创建环境（使用 complex 地形）
    print("Creating Docking environment...")
    config = load_env_config('docking/default')
    config.world.terrain.preset = 'complex'
    config.world.ocean.preset = 'moderate'
    env = DockingEnv(env_config=config, render_mode='pyvista')
    obs, info = env.reset(seed=42)

    task_info = info.get('task', {})
    print(f"Task: {env.task_name}")
    print(f"Docking position: {task_info.get('docking_position')}")
    print(f"Approach direction: {task_info.get('approach_direction')}")
    print(f"Vehicle position: {env.vehicle.position}")
    print()

    # 渲染初始状态
    print("Rendering initial state...")
    env.render()

    # 截图
    screenshot_path = output_dir / "docking.png"
    env.renderer.plotter.screenshot(str(screenshot_path))
    print(f"Screenshot saved: {screenshot_path}")

    # 运行几步
    print("\nRunning simulation...")
    for step in range(30):
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        if step % 10 == 0:
            env.render()
            task_info = step_info.get('task', {})
            print(f"  Step {step}: distance={task_info.get('distance_to_dock', 0):.2f}m")
        if terminated or truncated:
            break

    # 保存最终状态
    final_path = output_dir / "docking_final.png"
    env.renderer.plotter.screenshot(str(final_path))
    print(f"Final screenshot saved: {final_path}")

    env.close()
    print("\n✓ Docking demo completed!")


if __name__ == "__main__":
    main()
