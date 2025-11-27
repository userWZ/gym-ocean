"""
场景系统集成演示

展示如何使用新的洋流系统进行课程学习训练。
"""

import numpy as np
import matplotlib.pyplot as plt
from gym_ocean.envs.scenarios import create_scenario, list_scenarios


def test_all_training_scenarios():
    """测试所有训练场景"""
    print("=" * 70)
    print("训练场景系统测试")
    print("=" * 70)
    
    training_scenarios = ['beginner', 'intermediate', 'expert', 'master']
    
    for scenario_name in training_scenarios:
        print(f"\n{'=' * 70}")
        print(f"测试场景: {scenario_name.upper()}")
        print("=" * 70)
        
        try:
            # 创建场景
            scenario = create_scenario(scenario_name, {})
            config = scenario.generate()
            
            # 显示场景信息
            print(f"\n📋 场景元数据:")
            for key, value in config.metadata.items():
                print(f"  {key}: {value}")
            
            # 测试洋流
            print(f"\n🌊 洋流系统:")
            print(f"  类型: {type(config.current).__name__}")
            print(f"  表示: {config.current}")
            
            # 重置并测试
            config.current.reset(seed=42)
            
            # 运行短时仿真
            print(f"\n⏱️  短时仿真测试 (100步):")
            position = np.array([50.0, 50.0, -15.0])
            velocities = []
            
            for step in range(100):
                config.current.simulate_step(dt=0.1)
                vel = config.current.get_velocity(position, config.current.current_time)
                velocities.append(vel)
            
            velocities = np.array(velocities)
            
            # 统计信息
            mean_vel = np.mean(velocities, axis=0)
            std_vel = np.std(velocities, axis=0)
            max_speed = np.max(np.linalg.norm(velocities[:, :2], axis=1))
            
            print(f"  平均速度: u={mean_vel[0]:.3f}, v={mean_vel[1]:.3f}, w={mean_vel[2]:.3f} m/s")
            print(f"  标准差:   u={std_vel[0]:.3f}, v={std_vel[1]:.3f}, w={std_vel[2]:.3f} m/s")
            print(f"  最大水平速度: {max_speed:.3f} m/s")
            
            # 检查特性
            ocean_info = config.current.get_info()
            print(f"\n✨ 洋流特性:")
            print(f"  背景流启用: {ocean_info['mean_current']['enabled']}")
            print(f"  涡旋场启用: {ocean_info['eddy_field']['enabled']}")
            print(f"  涡旋数量: {ocean_info['eddy_field']['count']}")
            print(f"  湍流启用: {ocean_info['turbulence']['enabled']}")
            
            if 'ou_enabled' in ocean_info['mean_current']:
                print(f"  OU过程启用: {ocean_info['mean_current']['ou_enabled']}")
            
            # 路径信息
            print(f"\n🛣️  路径信息:")
            print(f"  路径长度: {config.path.length:.2f} m")
            
            # 障碍物信息
            print(f"\n🚧 障碍物:")
            print(f"  数量: {len(config.obstacles)}")
            
            print(f"\n✅ {scenario_name.upper()} 场景测试通过!")
            
        except Exception as e:
            print(f"\n❌ {scenario_name.upper()} 场景测试失败!")
            print(f"   错误: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 70)
    print("所有场景测试完成")
    print("=" * 70)


def visualize_scenario_comparison():
    """可视化不同场景的洋流强度"""
    print("\n" + "=" * 70)
    print("场景洋流强度对比")
    print("=" * 70)
    
    scenarios = ['beginner', 'intermediate', 'expert', 'master']
    colors = ['green', 'blue', 'orange', 'red']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (scenario_name, color) in enumerate(zip(scenarios, colors)):
        ax = axes[idx]
        
        # 创建场景
        scenario = create_scenario(scenario_name, {})
        config = scenario.generate()
        config.current.reset(seed=42)
        
        # 采样洋流
        position = np.array([100.0, 100.0, -20.0])
        times = []
        speeds = []
        
        for step in range(500):  # 50秒
            config.current.simulate_step(dt=0.1)
            vel = config.current.get_velocity(position, config.current.current_time)
            speed = np.linalg.norm(vel[:2])
            
            times.append(config.current.current_time)
            speeds.append(speed)
        
        # 绘制
        ax.plot(times, speeds, color=color, linewidth=1.5, alpha=0.8)
        ax.set_xlabel('时间 (s)')
        ax.set_ylabel('水平流速 (m/s)')
        ax.set_title(f'{scenario_name.capitalize()} Scenario')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, max(speeds) * 1.2 if speeds else 1.0])
        
        # 添加统计信息
        mean_speed = np.mean(speeds)
        std_speed = np.std(speeds)
        ax.axhline(mean_speed, color=color, linestyle='--', alpha=0.5, 
                   label=f'Mean: {mean_speed:.3f}±{std_speed:.3f} m/s')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig('scenario_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✓ 保存图表: scenario_comparison.png")
    plt.close()


def demonstrate_curriculum_learning():
    """演示课程学习流程"""
    print("\n" + "=" * 70)
    print("课程学习流程演示")
    print("=" * 70)
    
    curriculum = [
        ('beginner', 1000, "基础路径跟踪"),
        ('intermediate', 2000, "引入环境扰动"),
        ('expert', 5000, "完整静态环境"),
        ('master', 10000, "动态环境鲁棒性"),
    ]
    
    print("\n📚 推荐训练流程:\n")
    
    total_episodes = 0
    for scenario_name, episodes, description in curriculum:
        total_episodes += episodes
        
        # 创建场景获取信息
        scenario = create_scenario(scenario_name, {})
        config = scenario.generate()
        
        difficulty = config.metadata['difficulty']
        ocean_preset = config.metadata['ocean_preset']
        n_obstacles = config.metadata['n_obstacles']
        
        print(f"阶段 {curriculum.index((scenario_name, episodes, description)) + 1}: "
              f"{scenario_name.upper()}")
        print(f"  描述: {description}")
        print(f"  难度: {'■' * difficulty}{'□' * (6 - difficulty)} ({difficulty}/6)")
        print(f"  洋流: {ocean_preset}")
        print(f"  障碍物: {n_obstacles}")
        print(f"  训练: {episodes:,} episodes")
        print(f"  累计: {total_episodes:,} episodes")
        print()
    
    print(f"💡 总训练量: {total_episodes:,} episodes")
    print(f"⏱️  预计时间: ~{total_episodes * 0.5 / 3600:.1f} 小时 (假设0.5秒/episode)")


def test_ocean_features():
    """测试不同场景的洋流特性"""
    print("\n" + "=" * 70)
    print("洋流特性对比表")
    print("=" * 70)
    
    scenarios = ['beginner', 'intermediate', 'expert', 'master']
    
    # 表头
    print(f"\n{'场景':<15} {'背景流':<10} {'OU过程':<8} {'涡旋':<10} {'湍流':<10}")
    print("-" * 70)
    
    for scenario_name in scenarios:
        scenario = create_scenario(scenario_name, {})
        config = scenario.generate()
        
        ocean_info = config.current.get_info()
        
        # 提取信息
        mean_enabled = ocean_info['mean_current']['enabled']
        mean_strength = ocean_info['mean_current'].get('strength', 0)
        
        ou_enabled = ocean_info['mean_current'].get('ou_enabled', False)
        
        eddy_enabled = ocean_info['eddy_field']['enabled']
        eddy_count = ocean_info['eddy_field']['count']
        
        turb_enabled = ocean_info['turbulence']['enabled']
        turb_intensity = ocean_info['turbulence'].get('intensity', 0)
        
        # 格式化输出
        mean_str = f"{mean_strength:.2f} m/s" if mean_enabled else "无"
        ou_str = "✓" if ou_enabled else "✗"
        eddy_str = f"{eddy_count}个" if eddy_enabled else "无"
        turb_str = f"{turb_intensity:.2f} m/s" if turb_enabled else "无"
        
        print(f"{scenario_name:<15} {mean_str:<10} {ou_str:<8} {eddy_str:<10} {turb_str:<10}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("场景系统集成演示")
    print("=" * 70)
    
    try:
        # 1. 测试所有场景
        test_all_training_scenarios()
        
        # 2. 可视化对比
        visualize_scenario_comparison()
        
        # 3. 课程学习演示
        demonstrate_curriculum_learning()
        
        # 4. 特性对比
        test_ocean_features()
        
        print("\n" + "=" * 70)
        print("✅ 所有演示完成!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ 演示过程出错: {e}")
        import traceback
        traceback.print_exc()

