"""
验证所有任务环境的完整构建

检查每个任务环境的组件：
- 地形 (Terrain)
- 洋流 (OceanEnvironment)
- AUV 载具 (Vehicle)
- 路径/目标 (Path/Target)
- 障碍物 (Obstacles)
- 传感器系统 (Sensors)
"""

import numpy as np
from pathlib import Path
import traceback


def verify_environment(env_class, task_name, environs_config=None, config=None):
    """验证单个环境"""
    
    print(f"\n{'='*60}")
    print(f"验证: {task_name}")
    print('='*60)
    
    results = {
        'task': task_name,
        'success': False,
        'components': {},
        'errors': []
    }
    
    try:
        # 创建环境
        kwargs = {'render_mode': None}
        if environs_config:
            kwargs['env'] = environs_config
        if config:
            kwargs['config'] = config
            
        env = env_class(**kwargs)
        
        # 重置环境
        obs, info = env.reset(seed=42)
        
        print(f"\n[1] 基础环境")
        print(f"    ✓ 环境创建成功")
        print(f"    ✓ 观测空间: {env.observation_space.shape}")
        print(f"    ✓ 动作空间: {env.action_space.shape}")
        results['components']['env'] = True
        
        # 检查 AUV 载具
        print(f"\n[2] AUV 载具")
        if hasattr(env, 'vehicle') and env.vehicle is not None:
            v = env.vehicle
            print(f"    ✓ 类型: {type(v).__name__}")
            print(f"    ✓ 位置: [{v.position[0]:.1f}, {v.position[1]:.1f}, {v.position[2]:.1f}]")
            print(f"    ✓ 速度: [{v.velocity[0]:.2f}, {v.velocity[1]:.2f}, {v.velocity[2]:.2f}]")
            results['components']['vehicle'] = True
        else:
            print(f"    ✗ 载具未初始化")
            results['components']['vehicle'] = False
        
        # 检查地形
        print(f"\n[3] 地形 (Terrain)")
        if hasattr(env, 'terrain') and env.terrain is not None:
            t = env.terrain
            print(f"    ✓ 类型: {type(t).__name__}")
            print(f"    ✓ X范围: [{t.x_min:.0f}, {t.x_max:.0f}] m")
            print(f"    ✓ Y范围: [{t.y_min:.0f}, {t.y_max:.0f}] m")
            print(f"    ✓ 深度范围: [{t.terrain_data.min():.0f}, {t.terrain_data.max():.0f}] m")
            print(f"    ✓ 分辨率: {t.terrain_data.shape}")
            results['components']['terrain'] = True
        else:
            print(f"    ✗ 地形未初始化")
            results['components']['terrain'] = False
        
        # 检查洋流
        print(f"\n[4] 洋流 (Ocean Current)")
        if hasattr(env, 'current') and env.current is not None:
            c = env.current
            print(f"    ✓ 类型: {type(c).__name__}")
            # 测试获取流速
            test_pos = env.vehicle.state if hasattr(env, 'vehicle') else np.zeros(12)
            current_vel = c(test_pos)
            print(f"    ✓ 当前流速: [{current_vel[0]:.3f}, {current_vel[1]:.3f}, {current_vel[2]:.3f}] m/s")
            results['components']['current'] = True
        else:
            print(f"    ✗ 洋流未初始化")
            results['components']['current'] = False
        
        # 检查路径/目标
        print(f"\n[5] 路径/目标")
        if hasattr(env, 'path') and env.path is not None:
            p = env.path
            print(f"    ✓ 类型: {type(p).__name__}")
            if hasattr(p, 'length'):
                print(f"    ✓ 路径长度: {p.length:.1f} m")
            if hasattr(p, 'waypoints'):
                print(f"    ✓ 航点数量: {len(p.waypoints)}")
            results['components']['path'] = True
        elif hasattr(env, 'target_position'):
            print(f"    ✓ 目标位置: {env.target_position}")
            results['components']['path'] = True
        else:
            print(f"    - 无路径/目标 (可能是特定任务)")
            results['components']['path'] = None
        
        # 检查障碍物
        print(f"\n[6] 障碍物")
        if hasattr(env, 'obstacles'):
            obs_list = env.obstacles
            print(f"    ✓ 数量: {len(obs_list)}")
            if len(obs_list) > 0:
                o = obs_list[0]
                print(f"    ✓ 示例: 位置={o.position}, 半径={o.radius:.1f}m")
            results['components']['obstacles'] = True
        else:
            print(f"    - 无障碍物系统")
            results['components']['obstacles'] = None
        
        # 检查传感器系统
        print(f"\n[7] 传感器系统")
        if hasattr(env, 'sensor_system') and env.sensor_system is not None:
            s = env.sensor_system
            print(f"    ✓ 类型: {type(s).__name__}")
            readings = s.get_sensor_readings()
            if readings is not None:
                print(f"    ✓ 传感器读数维度: {readings.shape}")
            results['components']['sensors'] = True
        else:
            print(f"    - 传感器系统未初始化")
            results['components']['sensors'] = None
        
        # 检查碰撞检测
        print(f"\n[8] 碰撞检测")
        if hasattr(env, 'collision_detector'):
            print(f"    ✓ 类型: {type(env.collision_detector).__name__}")
            results['components']['collision'] = True
        else:
            print(f"    - 碰撞检测未初始化")
            results['components']['collision'] = None
        
        # 执行几步仿真
        print(f"\n[9] 仿真测试")
        total_reward = 0
        for step in range(10):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        print(f"    ✓ 执行 {step+1} 步")
        print(f"    ✓ 累计奖励: {total_reward:.2f}")
        print(f"    ✓ 观测形状: {obs.shape}")
        results['components']['simulation'] = True
        
        env.close()
        
        results['success'] = True
        print(f"\n✓ {task_name} 环境验证通过!")
        
    except Exception as e:
        results['errors'].append(str(e))
        print(f"\n✗ 错误: {e}")
        traceback.print_exc()
    
    return results


def main():
    """验证所有任务环境"""
    
    from gym_ocean.envs import (
        PathFollowingEnv,
        HoverEnv,
        TrajectoryTrackingEnv,
        DockingEnv,
    )
    from gym_ocean.config import EnvironsConfig, TerrainConfig
    
    print("="*60)
    print("AUV 环境完整性验证")
    print("="*60)
    
    # 定义要测试的环境
    environments = [
        # (环境类, 任务名, EnvironsConfig)
        (
            PathFollowingEnv,
            "PathFollowing (beginner - flat)",
            EnvironsConfig.create(
                path='random_3d',
                ocean='calm',
                obstacles='none',
                terrain='flat'
            )
        ),
        (
            PathFollowingEnv,
            "PathFollowing (intermediate - slope)",
            EnvironsConfig.create(
                path='random_3d',
                ocean='calm',
                obstacles='sparse',
                terrain=TerrainConfig(
                    preset='slope',
                    shallow_z=-30.0,
                    deep_z=-80.0
                )
            )
        ),
        (
            PathFollowingEnv,
            "PathFollowing (advanced - complex)",
            EnvironsConfig.create(
                path='random_3d',
                ocean='moderate',
                obstacles='dense',
                terrain='complex'
            )
        ),
        (
            PathFollowingEnv,
            "PathFollowing (expert - complex + rough ocean)",
            EnvironsConfig.create(
                path='random_3d',
                ocean='rough',
                obstacles='dense',
                terrain='complex'
            )
        ),
        (
            HoverEnv,
            "Hover (slope terrain)",
            EnvironsConfig.create(
                ocean='calm',
                obstacles='none',
                terrain='slope'
            )
        ),
        (
            TrajectoryTrackingEnv,
            "TrajectoryTracking (slope terrain)",
            EnvironsConfig.create(
                path={'type': 'curved', 'n_waypoints': 6},
                ocean='calm',
                terrain='slope'
            )
        ),
        (
            DockingEnv,
            "Docking (flat terrain)",
            EnvironsConfig.create(
                ocean='calm',
                obstacles='none',
                terrain='flat'
            )
        ),
    ]
    
    # 验证每个环境
    all_results = []
    for env_class, task_name, environs_config in environments:
        result = verify_environment(env_class, task_name, environs_config)
        all_results.append(result)
    
    # 总结
    print("\n")
    print("="*60)
    print("验证总结")
    print("="*60)
    
    success_count = sum(1 for r in all_results if r['success'])
    total_count = len(all_results)
    
    print(f"\n通过: {success_count}/{total_count}")
    print()
    
    # 详细组件状态
    print("组件状态:")
    print("-"*60)
    components = ['vehicle', 'terrain', 'current', 'path', 'obstacles', 'sensors', 'simulation']
    
    header = f"{'任务':<35} " + " ".join(f"{c[:4]:>5}" for c in components)
    print(header)
    print("-"*60)
    
    for r in all_results:
        task_short = r['task'][:35]
        status_str = ""
        for c in components:
            val = r['components'].get(c)
            if val is True:
                status_str += "   ✓ "
            elif val is False:
                status_str += "   ✗ "
            else:
                status_str += "   - "
        print(f"{task_short:<35} {status_str}")
    
    # 失败详情
    failed = [r for r in all_results if not r['success']]
    if failed:
        print("\n失败详情:")
        print("-"*60)
        for r in failed:
            print(f"\n{r['task']}:")
            for err in r['errors']:
                print(f"  - {err}")
    
    return all_results


if __name__ == '__main__':
    results = main()
    
    # 计算通过率
    success = sum(1 for r in results if r['success'])
    total = len(results)
    
    print(f"\n{'='*60}")
    if success == total:
        print(f"✓ 所有 {total} 个环境验证通过!")
    else:
        print(f"✗ {total - success}/{total} 个环境验证失败")
    print("="*60)
