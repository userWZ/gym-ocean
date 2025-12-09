"""
渲染所有任务环境

逐个构建并渲染每个任务环境，截取画面保存。
"""

import numpy as np
import time
from pathlib import Path
import matplotlib.pyplot as plt


def render_environment(env_class, task_name, env_config=None, n_steps=50):
    """渲染单个环境并保存截图"""
    
    print(f"\n{'='*60}")
    print(f"渲染: {task_name}")
    print('='*60)
    
    try:
        # 创建环境
        from gym_ocean.config import EnvConfig
        
        if env_config is None:
            env_config = EnvConfig()
            
        env = env_class(env_config=env_config, render_mode='rgb_array')
        
        # 重置环境
        obs, info = env.reset(seed=42)
        
        print(f"环境已创建:")
        print(f"  - 观测空间: {env.observation_space.shape}")
        print(f"  - 动作空间: {env.action_space.shape}")
        
        # 检查组件
        if hasattr(env, 'terrain') and env.terrain is not None:
            t = env.terrain
            print(f"  - 地形: [{t.terrain_data.min():.0f}, {t.terrain_data.max():.0f}]m")
        
        if hasattr(env, 'current') and env.current is not None:
            print(f"  - 洋流: {type(env.current).__name__}")
        
        if hasattr(env, 'obstacles'):
            print(f"  - 障碍物: {len(env.obstacles)} 个")
        
        # 执行几步并渲染
        frames = []
        for step in range(n_steps):
            # 使用简单的前进动作
            action = np.array([0.0, 0.0, 0.0])  # 保持当前方向
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 渲染
            frame = env.render()
            if frame is not None:
                frames.append(frame)
            
            if terminated or truncated:
                print(f"  - Episode 结束于 step {step}")
                break
        
        # 保存最后一帧
        if frames:
            output_dir = Path('demo_output/env_renders')
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # 保存最后一帧
            filename = task_name.replace(' ', '_').replace('(', '').replace(')', '').replace('-', '_')
            filepath = output_dir / f'{filename}.png'
            
            plt.figure(figsize=(12, 8))
            plt.imshow(frames[-1])
            plt.title(task_name)
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            
            print(f"  ✓ 已保存: {filepath}")
            
            env.close()
            return str(filepath)
        else:
            print("  ✗ 无渲染输出")
            env.close()
            return None
            
    except Exception as e:
        print(f"  ✗ 错误: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """渲染所有环境"""
    
    from gym_ocean.envs import (
        PathFollowingEnv,
        HoverEnv,
        TrajectoryTrackingEnv,
        DockingEnv,
    )
    from gym_ocean.envs.data_collection import DataCollectionEnv
    from gym_ocean.envs.world import WorldConfig
    from gym_ocean.config import EnvConfig
    
    print("="*60)
    print("AUV 环境渲染")
    print("="*60)
    
    # 定义要渲染的环境 - 全部使用最复杂配置
    environments = [
        # (环境类, 任务名, EnvConfig)
        (
            DataCollectionEnv,
            "DataCollection (full complexity)",
            EnvConfig(
                task='data_collection',
                world=WorldConfig.create(
                    ocean='rough',
                    obstacles='dense',
                    terrain='complex'
                )
            )
        ),
        (
            PathFollowingEnv,
            "PathFollowing (full complexity)",
            EnvConfig(
                task='path_following',
                world=WorldConfig.create(
                    path='random_3d',
                    ocean='rough',
                    obstacles='dense',
                    terrain='complex'
                )
            )
        ),
        (
            HoverEnv,
            "Hover (full complexity)",
            EnvConfig(
                task='hover',
                world=WorldConfig.create(
                    ocean='rough',
                    obstacles='dense',
                    terrain='complex'
                )
            )
        ),
        (
            TrajectoryTrackingEnv,
            "TrajectoryTracking (full complexity)",
            EnvConfig(
                task='trajectory_tracking',
                world=WorldConfig.create(
                    path={'type': 'curved', 'n_waypoints': 10},
                    ocean='rough',
                    obstacles='dense',
                    terrain='complex'
                )
            )
        ),
        (
            DockingEnv,
            "Docking (full complexity)",
            EnvConfig(
                task='docking',
                world=WorldConfig.create(
                    ocean='rough',
                    obstacles='sparse',
                    terrain='complex'
                )
            )
        ),
    ]
    
    # 渲染每个环境
    results = []
    for env_class, task_name, env_config in environments:
        filepath = render_environment(env_class, task_name, env_config)
        results.append((task_name, filepath))
    
    # 总结
    print("\n")
    print("="*60)
    print("渲染总结")
    print("="*60)
    
    success = sum(1 for _, f in results if f is not None)
    print(f"\n成功渲染: {success}/{len(results)}")
    
    print("\n生成的文件:")
    for task_name, filepath in results:
        if filepath:
            print(f"  ✓ {filepath}")
        else:
            print(f"  ✗ {task_name} - 渲染失败")
    
    return results


if __name__ == '__main__':
    results = main()
    print("\n完成!")
