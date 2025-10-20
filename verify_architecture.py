"""
直接验证新架构 - 无需包安装

通过相对导入直接测试所有新组件。
"""

import sys
import os
import numpy as np

# 确保可以导入本地模块
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)


def test_core_modules():
    """测试核心模块"""
    print("=" * 60)
    print("测试 1: 核心模块")
    print("=" * 60)
    
    try:
        from core.base_env import BaseOceanEnv
        from core.task import Task, TaskResult
        from core.vehicle import Vehicle
        from core.physics_engine import PhysicsEngine
        
        print("✓ 核心抽象类导入成功")
        print(f"  - BaseOceanEnv: {BaseOceanEnv.__name__}")
        print(f"  - Task: {Task.__name__}")
        print(f"  - Vehicle: {Vehicle.__name__}")
        print(f"  - PhysicsEngine: {PhysicsEngine.__name__}")
        return True
        
    except Exception as e:
        print(f"✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_simulation_modules():
    """测试仿真模块"""
    print("\n" + "=" * 60)
    print("测试 2: 仿真模块")
    print("=" * 60)
    
    try:
        from simulation.physics_engine import AnalyticalPhysicsEngine
        from simulation.episode_manager import EpisodeManager
        from simulation.integrators import RK45Integrator, EulerIntegrator, RK4Integrator
        
        # 创建实例
        config = {'step_size': 0.1}
        physics = AnalyticalPhysicsEngine(config)
        episode_mgr = EpisodeManager(config)
        integrator = RK45Integrator()
        
        print("✓ 仿真组件创建成功")
        print(f"  - Physics engine timestep: {physics.dt}")
        print(f"  - Episode manager max steps: {episode_mgr.max_steps}")
        print(f"  - Integrator: {integrator.__class__.__name__}")
        return True
        
    except Exception as e:
        print(f"✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_vehicle_modules():
    """测试车辆模块"""
    print("\n" + "=" * 60)
    print("测试 3: 车辆模块 (AUV)")
    print("=" * 60)
    
    try:
        from vehicles.auv.auv_config import AUVConfig
        from vehicles.auv.auv_kinematics import AUVKinematics
        from vehicles.auv.auv_dynamics import AUVDynamics
        from vehicles.auv.auv_actuators import AUVActuators
        from vehicles.auv.auv_base import AUV
        
        # 创建AUV配置
        config = AUVConfig(step_size=0.1, mass=30.5)
        print(f"✓ AUV配置创建成功: 质量={config.mass}kg")
        
        # 创建AUV实例
        auv = AUV(config)
        print(f"✓ AUV实例创建成功")
        
        # 重置AUV
        state = auv.reset()
        print(f"✓ AUV重置成功, 状态维度: {state.shape}")
        print(f"  - 初始位置: {auv.position}")
        print(f"  - 初始姿态: {auv.attitude}")
        
        # 运行几步
        for i in range(5):
            action = np.array([0.5, 0.1, -0.05])
            state = auv.step(action, dt=0.1)
        
        print(f"✓ AUV运行5步成功")
        print(f"  - 最终位置: {auv.position}")
        print(f"  - 相对速度: {auv.relative_velocity}")
        print(f"  - 功率消耗: {auv.power_consumption:.2f} W")
        
        return True
        
    except Exception as e:
        print(f"✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_navigation_modules():
    """测试导航模块"""
    print("\n" + "=" * 60)
    print("测试 4: 导航模块")
    print("=" * 60)
    
    try:
        from navigation.path_tracker import PathTracker
        from navigation.waypoint_manager import WaypointManager
        
        # 创建路径跟踪器
        tracker = PathTracker(lookahead_distance=10.0)
        tracker.reset()
        print("✓ 路径跟踪器创建成功")
        
        # 创建航点管理器
        waypoints = np.array([
            [0, 0, -10],
            [50, 0, -10],
            [100, 50, -15],
        ])
        wp_mgr = WaypointManager(waypoints, acceptance_radius=5.0)
        print(f"✓ 航点管理器创建成功: {len(waypoints)} 个航点")
        
        # 测试更新
        vehicle_pos = np.array([25, 0, -10])
        info = wp_mgr.update(vehicle_pos)
        print(f"✓ 航点追踪正常")
        print(f"  - 当前航点: {info['current_waypoint']}/{info['total_waypoints']}")
        print(f"  - 完成度: {info['completion_ratio']:.1%}")
        
        return True
        
    except Exception as e:
        print(f"✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_task_modules():
    """测试任务模块"""
    print("\n" + "=" * 60)
    print("测试 5: 任务模块")
    print("=" * 60)
    
    try:
        from envs.tasks.path_following import PathFollowingTask
        from envs.tasks.obstacle_avoidance import ObstacleAvoidanceTask
        from envs.tasks.energy_efficiency import EnergyEfficiencyTask
        
        # 创建任务
        task_config = {
            'max_steps': 1000,
            'max_cross_track_error': 20.0,
            'energy_budget': 1000.0,
        }
        
        task1 = PathFollowingTask(task_config)
        task2 = ObstacleAvoidanceTask(task_config)
        task3 = EnergyEfficiencyTask(task_config)
        
        print("✓ 三种任务类型创建成功:")
        print(f"  - {task1.name}")
        print(f"  - {task2.name}")
        print(f"  - {task3.name}")
        
        # 测试任务重置
        for task in [task1, task2, task3]:
            task.reset(path_length=100.0)
        
        print("✓ 所有任务重置成功")
        
        # 测试奖励计算
        state = {'progress': 0, 'cross_track_error': 2.0}
        next_state = {'progress': 5, 'cross_track_error': 1.5, 'reached_goal': False, 'collided': False}
        action = np.array([0.5, 0.1, 0.0])
        
        reward1 = task1.compute_reward(state, action, next_state)
        print(f"✓ 奖励计算测试通过")
        print(f"  - PathFollowingTask reward: {reward1:.2f}")
        
        return True
        
    except Exception as e:
        print(f"✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("Gym-Ocean 新架构验证")
    print("=" * 60)
    print()
    
    results = []
    
    results.append(("核心模块", test_core_modules()))
    results.append(("仿真模块", test_simulation_modules()))
    results.append(("车辆模块 (AUV)", test_vehicle_modules()))
    results.append(("导航模块", test_navigation_modules()))
    results.append(("任务模块", test_task_modules()))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{status}: {name}")
    
    passed_count = sum(1 for _, passed in results if passed)
    total_count = len(results)
    
    print(f"\n总计: {passed_count}/{total_count} 测试通过")
    
    if passed_count == total_count:
        print("\n🎉 所有测试通过！新架构工作正常。")
        print("\n下一步:")
        print("  1. 集成现有组件 (envs/components/)")
        print("  2. 测试完整环境运行")
        print("  3. 修复已知bug")
        print("  4. 添加更多示例")
    else:
        print(f"\n⚠️ {total_count - passed_count} 个测试失败")
        print("请检查错误信息并修复问题。")


if __name__ == "__main__":
    main()

