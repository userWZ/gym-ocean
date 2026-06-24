#!/usr/bin/env python3
"""
环境验证工具

用于在训练前验证环境配置是否正确，包括：
1. 环境初始化检查 - 位置、姿态、速度等是否合理
2. 奖励信号分析 - 奖励分布是否适合学习
3. 状态空间检查 - 观测值范围是否合理
4. 动作空间检查 - 动作效果是否正常
5. 任务配置检查 - 路径、障碍物、地形等

Usage:
    # 快速验证环境
    python algorithms/baseline/validate_env.py --config terrain_following/default

    # 详细分析（运行更多episode）
    python algorithms/baseline/validate_env.py --config terrain_following/default \\
        --episodes 10 --verbose

    # 可视化渲染
    python algorithms/baseline/validate_env.py --config terrain_following/default --render

    # 列出所有可用配置
    python algorithms/baseline/validate_env.py --list-configs

    # 导出分析报告
    python algorithms/baseline/validate_env.py --config terrain_following/default \\
        --export-report validation_report.yaml
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field, asdict
import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

import gym_ocean
from gym_ocean.config import list_configs


# ==============================================================================
# 数据类定义
# ==============================================================================

@dataclass
class InitialStateInfo:
    """环境初始状态信息"""
    vehicle_position: List[float] = field(default_factory=list)
    vehicle_attitude_deg: List[float] = field(default_factory=list)
    vehicle_velocity: List[float] = field(default_factory=list)
    first_waypoint: Optional[List[float]] = None
    distance_to_first_waypoint: Optional[float] = None
    path_length: Optional[float] = None
    num_waypoints: Optional[int] = None
    bounds: Optional[Dict[str, float]] = None
    terrain_info: Optional[Dict[str, Any]] = None
    obstacles_count: int = 0
    current_info: Optional[Dict[str, Any]] = None


@dataclass
class RewardAnalysis:
    """奖励分析结果"""
    mean_reward: float = 0.0
    std_reward: float = 0.0
    min_reward: float = 0.0
    max_reward: float = 0.0
    mean_step_reward: float = 0.0
    std_step_reward: float = 0.0
    mean_episode_length: float = 0.0
    episode_rewards: List[float] = field(default_factory=list)
    episode_lengths: List[int] = field(default_factory=list)
    reward_components: Dict[str, float] = field(default_factory=dict)
    # 诊断信息
    is_reward_sparse: bool = False
    is_reward_too_negative: bool = False
    is_variance_too_high: bool = False
    is_variance_too_low: bool = False
    recommendations: List[str] = field(default_factory=list)


@dataclass
class StateSpaceAnalysis:
    """状态空间分析"""
    observation_shape: tuple = field(default_factory=tuple)
    observation_low: List[float] = field(default_factory=list)
    observation_high: List[float] = field(default_factory=list)
    observed_min: List[float] = field(default_factory=list)
    observed_max: List[float] = field(default_factory=list)
    observed_mean: List[float] = field(default_factory=list)
    observed_std: List[float] = field(default_factory=list)
    has_nan_values: bool = False
    has_inf_values: bool = False
    out_of_bounds_count: int = 0


@dataclass
class ActionSpaceAnalysis:
    """动作空间分析"""
    action_shape: tuple = field(default_factory=tuple)
    action_low: List[float] = field(default_factory=list)
    action_high: List[float] = field(default_factory=list)
    action_names: List[str] = field(default_factory=list)


@dataclass
class ValidationReport:
    """完整验证报告"""
    config_name: str = ""
    initial_state: Optional[InitialStateInfo] = None
    reward_analysis: Optional[RewardAnalysis] = None
    state_space: Optional[StateSpaceAnalysis] = None
    action_space: Optional[ActionSpaceAnalysis] = None
    overall_status: str = "unknown"
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


# ==============================================================================
# 验证函数
# ==============================================================================

def check_initial_state(env) -> InitialStateInfo:
    """检查环境初始状态"""
    info = InitialStateInfo()
    
    # 载具状态
    if hasattr(env, 'vehicle'):
        info.vehicle_position = env.vehicle.position.tolist()
        info.vehicle_attitude_deg = np.rad2deg(env.vehicle.attitude).tolist()
        info.vehicle_velocity = env.vehicle.velocity.tolist() if hasattr(env.vehicle, 'velocity') else [0, 0, 0]
    
    # 路径信息
    if hasattr(env, 'path') and env.path is not None:
        waypoints = env.path.waypoints
        info.num_waypoints = len(waypoints)
        info.first_waypoint = waypoints[0].tolist() if len(waypoints) > 0 else None
        info.path_length = env.path.length if hasattr(env.path, 'length') else None
        
        if info.vehicle_position and info.first_waypoint:
            info.distance_to_first_waypoint = float(np.linalg.norm(
                np.array(info.vehicle_position) - np.array(info.first_waypoint)
            ))
    
    # 边界信息
    if hasattr(env, 'bounds') and env.bounds is not None:
        info.bounds = {
            'x_min': env.bounds.x_min,
            'x_max': env.bounds.x_max,
            'y_min': env.bounds.y_min,
            'y_max': env.bounds.y_max,
        }
        if hasattr(env.bounds, 'z_min'):
            info.bounds['z_min'] = env.bounds.z_min
            info.bounds['z_max'] = env.bounds.z_max
    
    # 地形信息
    if hasattr(env, 'terrain') and env.terrain is not None:
        terrain = env.terrain
        info.terrain_info = {
            'type': terrain.__class__.__name__,
            'min_seafloor_z': terrain.min_seafloor_z if hasattr(terrain, 'min_seafloor_z') else None,
        }
        if hasattr(terrain, 'get_seafloor_z'):
            info.terrain_info['seafloor_at_origin'] = terrain.get_seafloor_z(0, 0)
    
    # 障碍物信息
    if hasattr(env, 'obstacles') and env.obstacles is not None:
        info.obstacles_count = len(env.obstacles)
    
    # 海流信息
    if hasattr(env, 'current') and env.current is not None:
        current = env.current
        info.current_info = {
            'type': current.__class__.__name__,
        }
        if hasattr(current, 'velocity'):
            info.current_info['velocity'] = current.velocity.tolist() if hasattr(current.velocity, 'tolist') else list(current.velocity)
    
    return info


def analyze_rewards(
    env,
    n_episodes: int = 5,
    render: bool = False,
    verbose: bool = False,
) -> RewardAnalysis:
    """分析奖励信号"""
    analysis = RewardAnalysis()
    
    all_step_rewards = []
    
    for episode in range(n_episodes):
        obs, info = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False
        
        if render:
            env.render()
            time.sleep(0.1)
        
        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            all_step_rewards.append(reward)
            episode_reward += reward
            episode_length += 1
            
            if render:
                env.render()
                time.sleep(0.02)
            
            # 收集当前 info schema 下的奖励组件。
            if 'reward_terms' in info and episode == 0:
                for key, value in info['reward_terms'].items():
                    if key not in analysis.reward_components:
                        analysis.reward_components[key] = []
                    analysis.reward_components[key].append(value)
        
        analysis.episode_rewards.append(episode_reward)
        analysis.episode_lengths.append(episode_length)
        
        if verbose:
            print(f"  Episode {episode + 1}: reward={episode_reward:.2f}, length={episode_length}")
    
    # 计算统计信息
    analysis.mean_reward = float(np.mean(analysis.episode_rewards))
    analysis.std_reward = float(np.std(analysis.episode_rewards))
    analysis.min_reward = float(np.min(analysis.episode_rewards))
    analysis.max_reward = float(np.max(analysis.episode_rewards))
    analysis.mean_episode_length = float(np.mean(analysis.episode_lengths))
    analysis.mean_step_reward = float(np.mean(all_step_rewards))
    analysis.std_step_reward = float(np.std(all_step_rewards))
    
    # 诊断奖励问题
    if analysis.std_step_reward < 0.01:
        analysis.is_variance_too_low = True
        analysis.recommendations.append("奖励方差过低，智能体可能难以区分好坏动作。考虑增加奖励差异化。")
    
    if analysis.std_step_reward > 5.0:
        analysis.is_variance_too_high = True
        analysis.recommendations.append("单步奖励方差过高，可能导致训练不稳定。考虑奖励归一化或裁剪。")
    
    if analysis.mean_step_reward < -1.0:
        analysis.is_reward_too_negative = True
        analysis.recommendations.append("平均单步奖励过于负面，智能体可能难以学习。考虑调整奖励尺度或添加正向奖励。")
    
    if analysis.std_step_reward < 0.01:
        analysis.is_reward_sparse = True
        analysis.recommendations.append("奖励信号可能过于稀疏。考虑添加密集的塑形奖励。")
    
    # 汇总奖励组件
    for key in analysis.reward_components:
        analysis.reward_components[key] = float(np.mean(analysis.reward_components[key]))
    
    return analysis


def analyze_state_space(env, n_steps: int = 1000) -> StateSpaceAnalysis:
    """分析状态空间"""
    analysis = StateSpaceAnalysis()
    
    # 基本信息
    analysis.observation_shape = env.observation_space.shape
    analysis.observation_low = env.observation_space.low.tolist()
    analysis.observation_high = env.observation_space.high.tolist()
    
    # 收集观测数据
    all_observations = []
    obs, _ = env.reset()
    all_observations.append(obs)
    
    for _ in range(n_steps):
        action = env.action_space.sample()
        obs, _, terminated, truncated, _ = env.step(action)
        all_observations.append(obs)
        
        if terminated or truncated:
            obs, _ = env.reset()
    
    observations = np.array(all_observations)
    
    # 统计分析
    analysis.observed_min = np.min(observations, axis=0).tolist()
    analysis.observed_max = np.max(observations, axis=0).tolist()
    analysis.observed_mean = np.mean(observations, axis=0).tolist()
    analysis.observed_std = np.std(observations, axis=0).tolist()
    
    # 检查异常值
    analysis.has_nan_values = bool(np.any(np.isnan(observations)))
    analysis.has_inf_values = bool(np.any(np.isinf(observations)))
    
    # 检查越界
    out_of_bounds = np.logical_or(
        observations < env.observation_space.low,
        observations > env.observation_space.high
    )
    analysis.out_of_bounds_count = int(np.sum(out_of_bounds))
    
    return analysis


def analyze_action_space(env) -> ActionSpaceAnalysis:
    """分析动作空间"""
    analysis = ActionSpaceAnalysis()
    
    analysis.action_shape = env.action_space.shape
    analysis.action_low = env.action_space.low.tolist()
    analysis.action_high = env.action_space.high.tolist()
    
    # 尝试获取动作名称
    if hasattr(env, 'action_names'):
        analysis.action_names = env.action_names
    elif hasattr(env, 'unwrapped') and hasattr(env.unwrapped, 'action_names'):
        analysis.action_names = env.unwrapped.action_names
    else:
        # 默认名称
        n_actions = analysis.action_shape[0] if analysis.action_shape else 1
        analysis.action_names = [f'action_{i}' for i in range(n_actions)]
    
    return analysis


def validate_environment(
    config_name: str,
    n_episodes: int = 5,
    render: bool = False,
    verbose: bool = True,
) -> ValidationReport:
    """
    完整验证环境配置
    
    Args:
        config_name: 配置名称
        n_episodes: 运行的 episode 数
        render: 是否渲染
        verbose: 是否打印详细信息
    
    Returns:
        ValidationReport: 验证报告
    """
    report = ValidationReport(config_name=config_name)
    
    if verbose:
        print("=" * 80)
        print(f"环境验证: {config_name}")
        print("=" * 80)
    
    # 创建环境
    try:
        render_mode = 'human' if render else None
        env = gym_ocean.make(config_name, render_mode=render_mode)
        if verbose:
            print("✅ 环境创建成功")
    except Exception as e:
        report.errors.append(f"环境创建失败: {e}")
        report.overall_status = "failed"
        if verbose:
            print(f"❌ 环境创建失败: {e}")
        return report
    
    # 初始化环境
    try:
        obs, info = env.reset(seed=42)
        if verbose:
            print("✅ 环境初始化成功")
    except Exception as e:
        report.errors.append(f"环境初始化失败: {e}")
        report.overall_status = "failed"
        env.close()
        return report
    
    # 1. 检查初始状态
    if verbose:
        print("\n" + "-" * 80)
        print("1. 初始状态检查")
        print("-" * 80)
    
    report.initial_state = check_initial_state(env)
    
    if verbose:
        state = report.initial_state
        print(f"  载具位置: {state.vehicle_position}")
        print(f"  载具姿态: {state.vehicle_attitude_deg} deg")
        print(f"  载具速度: {state.vehicle_velocity}")
        if state.first_waypoint:
            print(f"  首个航点: {state.first_waypoint}")
            print(f"  距离首航点: {state.distance_to_first_waypoint:.2f} m")
        if state.path_length:
            print(f"  路径长度: {state.path_length:.2f} m")
            print(f"  航点数量: {state.num_waypoints}")
        if state.bounds:
            print(f"  边界: X[{state.bounds['x_min']:.0f}, {state.bounds['x_max']:.0f}], "
                  f"Y[{state.bounds['y_min']:.0f}, {state.bounds['y_max']:.0f}]")
        if state.terrain_info:
            print(f"  地形: {state.terrain_info}")
        if state.obstacles_count > 0:
            print(f"  障碍物: {state.obstacles_count} 个")
        if state.current_info:
            print(f"  海流: {state.current_info}")
    
    # 检查初始状态问题
    if report.initial_state.distance_to_first_waypoint and report.initial_state.distance_to_first_waypoint > 50:
        report.warnings.append(f"载具距离首个航点较远 ({report.initial_state.distance_to_first_waypoint:.1f}m)")
    
    # 2. 分析动作空间
    if verbose:
        print("\n" + "-" * 80)
        print("2. 动作空间分析")
        print("-" * 80)
    
    report.action_space = analyze_action_space(env)
    
    if verbose:
        action = report.action_space
        print(f"  动作维度: {action.action_shape}")
        print(f"  动作范围: [{action.action_low}, {action.action_high}]")
        print(f"  动作名称: {action.action_names}")
    
    # 3. 分析状态空间
    if verbose:
        print("\n" + "-" * 80)
        print("3. 状态空间分析")
        print("-" * 80)
    
    report.state_space = analyze_state_space(env, n_steps=500)
    
    if verbose:
        state = report.state_space
        print(f"  观测维度: {state.observation_shape}")
        print(f"  理论范围: [{state.observation_low[0]:.1f}..., {state.observation_high[0]:.1f}...]")
        print(f"  实际最小: [{state.observed_min[0]:.3f}, ...]")
        print(f"  实际最大: [{state.observed_max[0]:.3f}, ...]")
        print(f"  实际均值: [{state.observed_mean[0]:.3f}, ...]")
        if state.has_nan_values:
            print("  ⚠️ 检测到 NaN 值!")
        if state.has_inf_values:
            print("  ⚠️ 检测到 Inf 值!")
        if state.out_of_bounds_count > 0:
            print(f"  ⚠️ {state.out_of_bounds_count} 个越界观测值")
    
    if report.state_space.has_nan_values:
        report.errors.append("观测值包含 NaN")
    if report.state_space.has_inf_values:
        report.errors.append("观测值包含 Inf")
    if report.state_space.out_of_bounds_count > 100:
        report.warnings.append(f"大量观测值越界 ({report.state_space.out_of_bounds_count})")
    
    # 4. 分析奖励信号
    if verbose:
        print("\n" + "-" * 80)
        print("4. 奖励信号分析（随机策略）")
        print("-" * 80)
    
    env.reset(seed=42)  # 重置环境
    report.reward_analysis = analyze_rewards(env, n_episodes=n_episodes, render=render, verbose=verbose)
    
    if verbose:
        reward = report.reward_analysis
        print(f"\n  统计摘要:")
        print(f"    平均回合奖励: {reward.mean_reward:.2f} ± {reward.std_reward:.2f}")
        print(f"    奖励范围: [{reward.min_reward:.2f}, {reward.max_reward:.2f}]")
        print(f"    平均步奖励: {reward.mean_step_reward:.4f} ± {reward.std_step_reward:.4f}")
        print(f"    平均回合长度: {reward.mean_episode_length:.1f}")
        
        if reward.reward_components:
            print(f"\n  奖励组件:")
            for key, value in reward.reward_components.items():
                print(f"    {key}: {value:.4f}")
        
        print(f"\n  诊断结果:")
        if reward.is_reward_sparse:
            print("    ⚠️ 奖励信号稀疏")
        if reward.is_reward_too_negative:
            print("    ⚠️ 平均单步奖励过于负面")
        if reward.is_variance_too_high:
            print("    ⚠️ 单步奖励方差过高")
        if reward.is_variance_too_low:
            print("    ⚠️ 奖励方差过低")
        if not any([reward.is_reward_sparse, reward.is_reward_too_negative, 
                   reward.is_variance_too_high, reward.is_variance_too_low]):
            print("    ✅ 奖励信号看起来正常")
        
        if reward.recommendations:
            print(f"\n  建议:")
            for rec in reward.recommendations:
                print(f"    - {rec}")
    
    # 添加奖励相关警告
    for rec in report.reward_analysis.recommendations:
        report.warnings.append(rec)
    
    # 确定整体状态
    if report.errors:
        report.overall_status = "failed"
    elif report.warnings:
        report.overall_status = "warning"
    else:
        report.overall_status = "passed"
    
    # 打印总结
    if verbose:
        print("\n" + "=" * 80)
        print("验证总结")
        print("=" * 80)
        
        status_emoji = {"passed": "✅", "warning": "⚠️", "failed": "❌"}
        print(f"整体状态: {status_emoji.get(report.overall_status, '?')} {report.overall_status.upper()}")
        
        if report.errors:
            print(f"\n错误 ({len(report.errors)}):")
            for err in report.errors:
                print(f"  ❌ {err}")
        
        if report.warnings:
            print(f"\n警告 ({len(report.warnings)}):")
            for warn in report.warnings:
                print(f"  ⚠️ {warn}")
        
        print("=" * 80)
    
    env.close()
    return report


def export_report(report: ValidationReport, output_path: str):
    """导出验证报告到 YAML 文件"""
    import yaml
    
    # 转换为字典
    report_dict = {
        'config_name': report.config_name,
        'overall_status': report.overall_status,
        'warnings': report.warnings,
        'errors': report.errors,
    }
    
    if report.initial_state:
        report_dict['initial_state'] = asdict(report.initial_state)
    if report.reward_analysis:
        report_dict['reward_analysis'] = asdict(report.reward_analysis)
    if report.state_space:
        report_dict['state_space'] = asdict(report.state_space)
    if report.action_space:
        report_dict['action_space'] = asdict(report.action_space)
    
    with open(output_path, 'w') as f:
        yaml.dump(report_dict, f, default_flow_style=False, allow_unicode=True)
    
    print(f"报告已保存到: {output_path}")


# ==============================================================================
# 主函数
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='环境验证工具 - 验证环境配置和奖励信号',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 快速验证环境
  python algorithms/baseline/validate_env.py --config terrain_following/default

  # 详细分析
  python algorithms/baseline/validate_env.py --config terrain_following/default \\
      --episodes 10 --verbose

  # 带可视化
  python algorithms/baseline/validate_env.py --config terrain_following/default --render

  # 导出报告
  python algorithms/baseline/validate_env.py --config terrain_following/default \\
      --export-report report.yaml

  # 列出所有配置
  python algorithms/baseline/validate_env.py --list-configs
        """
    )
    
    parser.add_argument(
        '--config', type=str,
        help='环境配置名称 (e.g., terrain_following/default)'
    )
    parser.add_argument(
        '--episodes', type=int, default=5,
        help='运行的 episode 数量 (默认: 5)'
    )
    parser.add_argument(
        '--render', action='store_true',
        help='可视化渲染环境'
    )
    parser.add_argument(
        '--verbose', action='store_true', default=True,
        help='打印详细信息 (默认: True)'
    )
    parser.add_argument(
        '--quiet', action='store_true',
        help='静默模式，只输出最终状态'
    )
    parser.add_argument(
        '--export-report', type=str, metavar='PATH',
        help='导出验证报告到 YAML 文件'
    )
    parser.add_argument(
        '--list-configs', action='store_true',
        help='列出所有可用配置'
    )
    
    args = parser.parse_args()
    
    # 列出配置
    if args.list_configs:
        print("\n可用的环境配置:")
        print("=" * 80)
        configs = list_configs()
        for cfg in sorted(configs):
            print(f"  {cfg}")
        print("=" * 80)
        return
    
    # 验证参数
    if not args.config:
        parser.print_help()
        print("\n错误: 必须指定 --config 或 --list-configs")
        sys.exit(1)
    
    verbose = not args.quiet
    
    # 运行验证
    report = validate_environment(
        config_name=args.config,
        n_episodes=args.episodes,
        render=args.render,
        verbose=verbose,
    )
    
    # 导出报告
    if args.export_report:
        export_report(report, args.export_report)
    
    # 返回状态码
    if report.overall_status == "failed":
        sys.exit(1)
    elif report.overall_status == "warning":
        sys.exit(0)  # 警告不算失败
    else:
        sys.exit(0)


if __name__ == '__main__':
    main()
