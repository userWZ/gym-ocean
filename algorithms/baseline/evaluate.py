#!/usr/bin/env python3
from __future__ import annotations

"""
评估训练好的模型在不同场景上的表现

Usage:
    # 评估单个模型
    python algorithms/baseline/evaluate.py --model results/.../best_model.zip

    # 评估所有test场景
    python algorithms/baseline/evaluate.py --model-dir results/ --scenario-group tests

    # 启用 PyVista 3D 可视化
    python algorithms/baseline/evaluate.py --model results/.../best_model.zip --render pyvista

    # 启用 2D 可视化
    python algorithms/baseline/evaluate.py --model results/.../best_model.zip --render matplotlib

    # 保存轨迹图
    python algorithms/baseline/evaluate.py --model results/.../best_model.zip --save-plots
    
    # 保存 3D 截图
    python algorithms/baseline/evaluate.py --model results/.../best_model.zip --save-screenshot
    
    # 录制 PyVista 3D 视频
    python algorithms/baseline/evaluate.py --model results/.../best_model.zip --save-video --video-fps 30
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import yaml
import time

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

RESULT_ROOT = Path(__file__).parent / 'result'

from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import gym_ocean
from gym_ocean.visualization import (
    AUVVisualizer,
    plot_environment,
    HAS_PYVISTA,
)

# PyVista 3D renderer (optional)
if HAS_PYVISTA:
    from gym_ocean.visualization import PyVistaRenderer


SCENARIO_GROUPS = {
    'tests': [
        'path_following/tests/test_path',
        'path_following/tests/test_path_current',
        'path_following/tests/test_with_obstacle',
        'path_following/tests/horizontal_wall',
        'path_following/tests/vertical_wall',
    ],
    'curriculum': [
        'path_following/curriculum/beginner',
        'path_following/curriculum/intermediate',
        'path_following/curriculum/proficient',
        'path_following/curriculum/advanced',
        'path_following/curriculum/expert',
    ],
    'terrain_following': [
        'terrain_following/curriculum/stage1_basic',
        'terrain_following/curriculum/stage2_slope',
        'terrain_following/curriculum/stage3_rocky',
        'terrain_following/curriculum/stage4_complex',
        'terrain_following/curriculum/stage5_full',
    ],
}

ALGORITHMS = {
    'PPO': PPO,
    'SAC': SAC,
    'TD3': TD3,
    'DDPG': DDPG,
}


def _info_success(info: Dict) -> bool:
    """统一读取 Gym-Ocean success，避免只依赖 Monitor 的 episode 字段。"""
    termination = info.get('termination', {})
    if 'success' in termination:
        return bool(termination.get('success', False))
    if 'episode_summary' in info:
        return bool(info['episode_summary'].get('success', False))
    return bool(info.get('episode', {}).get('success', False))


def _find_vecnormalize_path(model_path: Path, explicit_path: Optional[str]) -> Optional[Path]:
    if explicit_path:
        path = Path(explicit_path)
        return path if path.exists() else None
    for name in ('vecnormalize.pkl', 'vec_normalize.pkl'):
        candidate = model_path.parent / name
        if candidate.exists():
            return candidate
    return None


def _evaluate_model_vecnormalize(
    model,
    scenario: str,
    vecnormalize_path: Path,
    n_episodes: int = 10,
    seed: int = 0,
    model_path: Optional[Path] = None,
):
    """Evaluate a VecNormalize-trained model without rendering side effects."""

    def make_env():
        env = gym_ocean.make(scenario)
        env.reset(seed=seed)
        return Monitor(env)

    env = DummyVecEnv([make_env])
    env = VecNormalize.load(str(vecnormalize_path), env)
    env.training = False
    env.norm_reward = False
    if model_path is not None:
        model = model.__class__.load(str(model_path), env=env)
    else:
        model.set_env(env)

    all_rewards = []
    all_lengths = []
    successes = 0

    for episode in range(n_episodes):
        env.seed(seed + episode)
        obs = env.reset()
        episode_reward = 0.0
        episode_length = 0
        done = False
        last_info = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_arr, infos = env.step(action)
            episode_reward += float(reward[0])
            episode_length += 1
            done = bool(done_arr[0])
            last_info = infos[0]

        success = _info_success(last_info)
        successes += int(success)
        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)

        success_str = "success" if success else "failed"
        print(f"Episode {episode + 1} done after {episode_length} steps")
        print(f"  Episode {episode + 1}: {success_str}, reward={episode_reward:.2f}")

    env.close()

    return {
        'mean_reward': float(np.mean(all_rewards)),
        'std_reward': float(np.std(all_rewards)),
        'min_reward': float(np.min(all_rewards)),
        'max_reward': float(np.max(all_rewards)),
        'mean_length': float(np.mean(all_lengths)),
        'success_rate': successes / n_episodes,
        'all_rewards': [float(r) for r in all_rewards],
        'all_lengths': [int(l) for l in all_lengths],
    }


def evaluate_model(
    model,
    scenario: str,
    n_episodes: int = 10,
    seed: int = 0,
    render_mode: Optional[str] = None,
    save_plots: bool = False,
    save_screenshot: bool = False,
    save_video: bool = False,
    video_fps: int = 30,
    output_dir: Optional[str] = None,
    vecnormalize_path: Optional[Path] = None,
    model_path: Optional[Path] = None,
):
    """
    评估模型在单个场景上的表现

    Args:
        model: 训练好的模型
        scenario: 场景配置路径
        n_episodes: 评估episode数
        seed: 随机种子
        render_mode: 渲染模式 ('pyvista', 'matplotlib', None)
        save_plots: 是否保存 2D 轨迹图
        save_screenshot: 是否保存 3D 截图
        save_video: 是否录制 PyVista 3D 视频
        video_fps: 视频帧率 (默认: 30)
        output_dir: 输出目录
    """
    if vecnormalize_path is not None:
        if render_mode or save_plots or save_screenshot or save_video:
            print("警告: VecNormalize 评估使用向量环境，本次忽略渲染/绘图输出")
        return _evaluate_model_vecnormalize(
            model,
            scenario,
            vecnormalize_path,
            n_episodes=n_episodes,
            seed=seed,
            model_path=model_path,
        )

    # 确定环境渲染模式
    # 注意：matplotlib 渲染使用 AUVVisualizer，不需要设置环境渲染模式
    env_render_mode = None
    if render_mode == 'pyvista' and HAS_PYVISTA:
        env_render_mode = 'pyvista'
    # matplotlib 模式不设置 env_render_mode，使用 AUVVisualizer 单独渲染
    
    env = gym_ocean.make(scenario, render_mode=env_render_mode)

    # 创建可视化器（用于记录数据和保存图像）
    viz = AUVVisualizer()
    
    # 对于 matplotlib 模式，绘制初始场景
    matplotlib_fig = None
    matplotlib_ax = None
    if render_mode == 'matplotlib':
        import matplotlib.pyplot as plt
        matplotlib_fig = viz.plot_initial_state(env, save_path=None)
        plt.ion()  # 开启交互模式
        plt.show(block=False)

    all_rewards = []
    all_lengths = []
    successes = 0

    # 准备输出目录
    if (save_plots or save_screenshot or save_video) and output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # 创建 PyVista 渲染器（用于视频录制）
    pyvista_renderer = None
    if save_video and HAS_PYVISTA:
        pyvista_renderer = PyVistaRenderer(
            render_mode='rgb_array',
            off_screen=True,
            bounds=env.bounds if hasattr(env, 'bounds') else None,
        )

    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed + episode)
        if hasattr(viz, 'reset'):
            viz.reset()
        elif hasattr(viz, 'history') and hasattr(viz.history, 'reset'):
            viz.history.reset()

        episode_reward = 0
        episode_length = 0
        done = False

        # 保存初始状态（第一个episode）
        if episode == 0 and save_plots and output_dir:
            scenario_name = scenario.replace('/', '_')
            initial_path = output_path / f"{scenario_name}_initial_state.png"
            viz.plot_initial_state(env, save_path=str(initial_path))
            print(f"  保存初始状态: {initial_path.name}")
        
        # 启动视频录制
        if save_video and pyvista_renderer and output_dir:
            scenario_name = scenario.replace('/', '_')
            video_path = output_path / f"{scenario_name}_episode_{episode + 1}.mp4"
            pyvista_renderer.reset()
            pyvista_renderer.start_recording(str(video_path), fps=video_fps)
        step = 0
        while not done:
            step += 1
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            # 更新可视化器数据
            viz.update(env, action)

            # 实时渲染
            if render_mode == 'pyvista':
                env.render()
            elif render_mode == 'matplotlib':
                # matplotlib 模式：更新图表（可选，这里只是保持窗口响应）
                import matplotlib.pyplot as plt
                plt.pause(0.01)
            
            # PyVista 视频录制
            if save_video and pyvista_renderer:
                pyvista_renderer.update(env, action)
                pyvista_renderer.render(env)

            episode_reward += reward
            episode_length += 1
            done = terminated or truncated
        print(f"Episode {episode + 1} done after {step} steps")
        # 停止视频录制
        if save_video and pyvista_renderer:
            saved_path = pyvista_renderer.stop_recording()
            if saved_path:
                print(f"  保存视频: {Path(saved_path).name}")

        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)

        termination = info.get('termination', {})
        termination_reason = termination.get('reason', 'unknown')
        termination_details = termination.get('details', {})

        # 检查是否成功
        is_success = _info_success(info)
        if is_success:
            successes += 1

        # 保存回放结果图（每个episode）
        success_str = "success" if is_success else "failed"
        
        if save_plots and output_dir:
            scenario_name = scenario.replace('/', '_')
            episode_dir = output_path / f"{scenario_name}_episode_{episode + 1}"
            episode_dir.mkdir(exist_ok=True)
            viz.plot_rollout_results(
                save_dir=str(episode_dir),
                show=False,
                termination_reason=termination_reason,
                termination_details=termination_details,
                is_success=is_success,
            )
        
        # 保存 3D 截图（最后一帧）
        if save_screenshot and output_dir and render_mode == 'pyvista':
            scenario_name = scenario.replace('/', '_')
            screenshot_path = output_path / f"{scenario_name}_ep{episode + 1}_3d.png"
            try:
                frame = env.render()
                if frame is not None:
                    import matplotlib.pyplot as plt
                    plt.imsave(str(screenshot_path), frame)
                    print(f"  保存 3D 截图: {screenshot_path.name}")
            except Exception as e:
                print(f"  截图失败: {e}")
        
        print(f"  Episode {episode + 1}: {success_str}, reward={episode_reward:.2f}")
    
    # 关闭 PyVista 渲染器
    if pyvista_renderer:
        pyvista_renderer.close()

    env.close()

    return {
        'mean_reward': float(np.mean(all_rewards)),
        'std_reward': float(np.std(all_rewards)),
        'min_reward': float(np.min(all_rewards)),
        'max_reward': float(np.max(all_rewards)),
        'mean_length': float(np.mean(all_lengths)),
        'success_rate': successes / n_episodes,
        'all_rewards': [float(r) for r in all_rewards],
        'all_lengths': [int(l) for l in all_lengths],
    }


def main():
    parser = argparse.ArgumentParser(
        description='评估训练好的模型',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 评估单个场景
  python algorithms/baseline/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario path_following/curriculum/beginner

  # 评估curriculum所有阶段
  python algorithms/baseline/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario-group curriculum

  # 启用 PyVista 3D 可视化
  python algorithms/baseline/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario path_following/curriculum/beginner \\
      --render pyvista

  # 启用 Matplotlib 2D 可视化
  python algorithms/baseline/evaluate.py \\
      --model results/.../best_model.zip \\
      --render matplotlib

  # 保存轨迹图和 3D 截图
  python algorithms/baseline/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario-group curriculum \\
      --render pyvista \\
      --save-plots \\
      --save-screenshot \\
      --save-results evaluation.yaml
        """
    )
    parser.add_argument(
        '--model',
        type=str,
        help='模型文件路径 (.zip)'
    )
    parser.add_argument(
        '--model-dir',
        type=str,
        help='模型目录（自动查找best_model.zip）'
    )
    parser.add_argument(
        '--scenario',
        type=str,
        help='单个场景配置路径'
    )
    parser.add_argument(
        '--scenario-group',
        type=str,
        choices=list(SCENARIO_GROUPS.keys()),
        help='场景组 (tests | curriculum)'
    )
    parser.add_argument(
        '--n-episodes',
        type=int,
        default=10,
        help='每个场景评估的episode数 (默认: 10)'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子 (默认: 42)'
    )
    parser.add_argument(
        '--save-results',
        type=str,
        help='保存结果到YAML文件'
    )
    parser.add_argument(
        '--render',
        type=str,
        choices=['pyvista', 'matplotlib', 'none'],
        default='none',
        help='渲染模式: pyvista (3D), matplotlib (2D), none (无)'
    )
    parser.add_argument(
        '--save-plots',
        action='store_true',
        help='保存 2D 轨迹图像'
    )
    parser.add_argument(
        '--save-screenshot',
        action='store_true',
        help='保存 3D 截图 (需要 --render pyvista)'
    )
    parser.add_argument(
        '--save-video',
        action='store_true',
        help='录制 PyVista 3D 视频 (MP4)'
    )
    parser.add_argument(
        '--video-fps',
        type=int,
        default=30,
        help='视频帧率 (默认: 30)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='图像/视频保存目录 (默认: 模型目录下的 evaluation_plots)'
    )
    parser.add_argument(
        '--vec-normalize',
        type=str,
        default=None,
        help='VecNormalize 统计文件路径；未指定时自动查找模型目录下的 vecnormalize.pkl'
    )

    args = parser.parse_args()

    # 检查 PyVista 依赖
    if args.render == 'pyvista' and not HAS_PYVISTA:
        print("警告: PyVista 未安装，回退到 matplotlib")
        print("  安装: pip install pyvista")
        args.render = 'matplotlib'
    
    if args.save_video and not HAS_PYVISTA:
        print("警告: PyVista 未安装，无法录制视频")
        print("  安装: pip install pyvista")
        args.save_video = False
    
    # 转换 render 参数
    render_mode = None if args.render == 'none' else args.render

    # 加载模型
    if args.model:
        model_path = Path(args.model)
    elif args.model_dir:
        model_dir = Path(args.model_dir)
        model_path = model_dir / 'best_model.zip'
        if not model_path.exists():
            print(f"错误: 未找到 {model_path}")
            return
    else:
        print("错误: 必须指定 --model 或 --model-dir")
        parser.print_help()
        return

    if not model_path.exists():
        print(f"错误: 模型文件不存在: {model_path}")
        return

    print(f"加载模型: {model_path}")
    vecnormalize_path = _find_vecnormalize_path(model_path, args.vec_normalize)
    if vecnormalize_path is not None:
        print(f"加载归一化统计: {vecnormalize_path}")

    # 依次尝试加载支持的 baseline 算法
    load_errors = {}
    model = None
    algo = None
    for algo_name, algo_class in ALGORITHMS.items():
        try:
            model = algo_class.load(str(model_path))
            algo = algo_name
            break
        except Exception as exc:
            load_errors[algo_name] = str(exc)
    if model is None or algo is None:
        print(f"错误: 无法加载模型: {load_errors}")
        return

    print(f"算法: {algo}\n")

    # 确定要评估的场景
    if args.scenario:
        scenarios = [args.scenario]
    elif args.scenario_group:
        scenarios = SCENARIO_GROUPS[args.scenario_group]
    else:
        print("错误: 必须指定 --scenario 或 --scenario-group")
        parser.print_help()
        return

    # 确定输出目录：如果未指定，则在模型目录下创建 evaluation_plots
    if args.output_dir is None:
        if args.scenario:
            scenario_path = Path(args.scenario)
            output_dir = str(RESULT_ROOT / scenario_path.parent / model_path.parent.name)
        else:
            output_dir = str(RESULT_ROOT / (args.scenario_group or 'custom') / model_path.parent.name)
    else:
        output_dir = args.output_dir

    # 评估
    print("=" * 70)
    print(f"评估 {len(scenarios)} 个场景")
    print(f"每场景 {args.n_episodes} 个episode")
    if render_mode:
        print(f"渲染模式: {render_mode}")
    if args.save_plots or args.save_screenshot or args.save_video:
        print(f"输出目录: {output_dir}/")
    if args.save_plots:
        print(f"  2D 轨迹图")
    if args.save_screenshot:
        print(f"  3D 截图")
    if args.save_video:
        print(f"  3D 视频 (FPS: {args.video_fps})")
    print("=" * 70)

    all_results = {}

    for i, scenario in enumerate(scenarios, 1):
        print(f"\n[{i}/{len(scenarios)}] 评估场景: {scenario}")
        print("-" * 70)

        results = evaluate_model(
            model,
            scenario,
            n_episodes=args.n_episodes,
            seed=args.seed,
            render_mode=render_mode,
            save_plots=args.save_plots,
            save_screenshot=args.save_screenshot,
            save_video=args.save_video,
            video_fps=args.video_fps,
            output_dir=output_dir,
            vecnormalize_path=vecnormalize_path,
            model_path=model_path,
        )

        # 移除详细数据用于显示
        display_results = {k: v for k, v in results.items()
                         if k not in ['all_rewards', 'all_lengths']}
        all_results[scenario] = results

        print(f"\n  结果汇总:")
        print(f"    平均奖励: {results['mean_reward']:8.2f} +/- {results['std_reward']:.2f}")
        print(f"    奖励范围: [{results['min_reward']:8.2f}, {results['max_reward']:8.2f}]")
        print(f"    平均长度: {results['mean_length']:8.1f} steps")
        print(f"    成功率:   {results['success_rate']*100:6.1f}%")

    # 打印总结
    print("\n" + "=" * 70)
    print("评估总结")
    print("=" * 70)

    mean_rewards = [r['mean_reward'] for r in all_results.values()]
    success_rates = [r['success_rate'] for r in all_results.values()]

    print(f"\n整体表现:")
    print(f"  平均奖励: {np.mean(mean_rewards):.2f} +/- {np.std(mean_rewards):.2f}")
    print(f"  平均成功率: {np.mean(success_rates)*100:.1f}%")

    print(f"\n各场景排名（按平均奖励）:")
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['mean_reward'], reverse=True)
    for i, (scenario, results) in enumerate(sorted_results, 1):
        if results['success_rate'] > 0.8:
            status = "[OK]"
        elif results['success_rate'] > 0.5:
            status = "[--]"
        else:
            status = "[XX]"
        print(f"  {i}. {status} {scenario:50s} {results['mean_reward']:8.2f} ({results['success_rate']*100:.0f}%)")

    # 保存结果
    save_path = Path(args.save_results) if args.save_results else Path(output_dir) / 'evaluation.yaml'
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # 准备保存数据（移除不可序列化的内容）
        save_data = {
            'model': str(model_path),
            'algorithm': algo,
            'n_episodes': args.n_episodes,
            'seed': args.seed,
            'results': {
                scenario: {
                    'mean_reward': r['mean_reward'],
                    'std_reward': r['std_reward'],
                    'min_reward': r['min_reward'],
                    'max_reward': r['max_reward'],
                    'mean_length': r['mean_length'],
                    'success_rate': r['success_rate'],
                }
                for scenario, r in all_results.items()
            },
            'summary': {
                'mean_reward': float(np.mean(mean_rewards)),
                'std_reward': float(np.std(mean_rewards)),
                'mean_success_rate': float(np.mean(success_rates)),
            }
        }

        with open(save_path, 'w') as f:
            yaml.dump(save_data, f, default_flow_style=False, allow_unicode=True)

        print(f"\n结果已保存到: {save_path}")

    print("=" * 70)


if __name__ == '__main__':
    main()
