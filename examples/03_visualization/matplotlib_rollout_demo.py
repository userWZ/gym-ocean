"""
Matplotlib Rollout 结果分析可视化示例

展示如何使用 AUVVisualizer 进行 episode rollout 后的结果分析，包括：
1. 3D 轨迹对比图：实际轨迹与参考路径
2. 状态历史图：位置、速度、姿态随时间变化
3. 控制历史图：动作和执行器状态
4. 误差历史图：跟踪误差变化
5. 摘要图：累积奖励、速度、误差分布

Usage:
    python matplotlib_rollout_demo.py
    python matplotlib_rollout_demo.py --task terrain_following
    python matplotlib_rollout_demo.py --steps 200 --save
"""

import argparse
from pathlib import Path

import numpy as np


def run_rollout_analysis(task: str, max_steps: int, output_dir: Path, save: bool):
    """运行指定任务的 rollout 并分析结果"""
    from gym_ocean.visualization import AUVVisualizer
    from gym_ocean.config import Config
    
    print(f"\n[{task}] Rollout 分析")
    print("-" * 50)
    
    # 根据任务类型创建环境
    if task == 'path_following':
        from gym_ocean.envs import PathFollowingEnv
        config = Config.from_yaml('path_following/default')
        config.env.terrain.preset = 'moderate'
        env = PathFollowingEnv(env_config=config, render_mode=None)
        
    elif task == 'terrain_following':
        from gym_ocean.envs import TerrainFollowingEnv
        config = Config.from_yaml('terrain_following/default')
        env = TerrainFollowingEnv(env_config=config, render_mode=None)
        
    elif task == 'hover':
        from gym_ocean.envs import HoverEnv
        config = Config.from_yaml('hover/default')
        env = HoverEnv(env_config=config, render_mode=None)
        
    elif task == 'trajectory_tracking':
        from gym_ocean.envs import TrajectoryTrackingEnv
        config = Config.from_yaml('trajectory_tracking/default')
        env = TrajectoryTrackingEnv(env_config=config, render_mode=None)
        
    else:
        raise ValueError(f"未知任务: {task}")
    
    # 创建可视化器
    viz = AUVVisualizer()
    
    # Reset 环境
    obs, info = env.reset(seed=42)
    print(f"  任务: {env.task_name}")
    print(f"  最大步数: {max_steps}")
    
    # 运行 episode
    termination_reason = None
    is_success = False
    
    for step in range(max_steps):
        # 简单策略：零动作（巡航）
        action = np.zeros(env.action_space.shape)
        obs, reward, terminated, truncated, step_info = env.step(action)
        
        # 收集数据
        viz.update(env, action)
        
        if terminated or truncated:
            termination_reason = step_info.get('termination', {}).get('reason', 'unknown')
            is_success = step_info.get('episode', {}).get('success', False)
            print(f"  终止于步 {step + 1}: {termination_reason}")
            break
    else:
        termination_reason = 'max_steps'
        print(f"  达到最大步数 {max_steps}")
    
    print(f"  成功: {'是' if is_success else '否'}")
    print(f"  收集数据点: {len(viz.history)}")
    
    # 绘制分析图表
    save_dir = output_dir / task if save else None
    
    figures = viz.plot_rollout_results(
        save_dir=str(save_dir) if save_dir else None,
        show=False,
        termination_reason=termination_reason,
        is_success=is_success,
    )
    
    if save:
        print(f"  保存图表到: {save_dir}")
        import matplotlib.pyplot as plt
        for fig in figures.values():
            plt.close(fig)
    
    env.close()
    return figures


def main():
    import matplotlib.pyplot as plt
    
    parser = argparse.ArgumentParser(description='Matplotlib Rollout 分析示例')
    parser.add_argument('--task', type=str, default='path_following',
                        choices=['path_following', 'terrain_following', 'hover', 'trajectory_tracking'],
                        help='要分析的任务类型')
    parser.add_argument('--steps', type=int, default=100, help='最大模拟步数')
    parser.add_argument('--save', action='store_true', help='保存图表到 output 目录')
    parser.add_argument('--all', action='store_true', help='运行所有任务')
    args = parser.parse_args()
    
    print("=" * 60)
    print("Matplotlib Rollout 分析可视化示例")
    print("=" * 60)
    
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)
    
    all_figures = {}
    
    if args.all:
        tasks = ['path_following', 'terrain_following', 'hover', 'trajectory_tracking']
    else:
        tasks = [args.task]
    
    for task in tasks:
        try:
            figures = run_rollout_analysis(task, args.steps, output_dir, args.save)
            all_figures[task] = figures
        except Exception as e:
            print(f"  ✗ {task} 失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 60)
    print(f"✓ 完成！分析了 {len(all_figures)} 个任务")
    print("=" * 60)
    
    if not args.save:
        print("\n>>> 显示图表，关闭窗口后结束...")
        plt.show()


if __name__ == "__main__":
    main()
