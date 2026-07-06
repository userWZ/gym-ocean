#!/usr/bin/env python3
from __future__ import annotations

"""
评估训练好的模型在不同场景上的表现

Usage:
    # 评估单个模型
    python algorithms/baseline/drl/evaluate.py --model results/.../best_model.zip

    # 评估所有核心场景
    python algorithms/baseline/drl/evaluate.py --model-dir results/ --scenario-group core

    # 启用 PyVista 3D 可视化
    python algorithms/baseline/drl/evaluate.py --model results/.../best_model.zip --render pyvista

    # 启用 2D 可视化
    python algorithms/baseline/drl/evaluate.py --model results/.../best_model.zip --render matplotlib

    # 保存轨迹图
    python algorithms/baseline/drl/evaluate.py --model results/.../best_model.zip \
        --scenario terrain_following/default --save-plots \
        --run-dir algorithms/baseline/result/<run_id>
    
    # 保存 3D 截图
    python algorithms/baseline/drl/evaluate.py --model results/.../best_model.zip \
        --scenario terrain_following/default --render pyvista --save-screenshot \
        --run-dir algorithms/baseline/result/<run_id> \
        --media-dir algorithms/baseline/result/<run_id>/evaluations/media
    
    # 录制 PyVista 3D 视频
    python algorithms/baseline/drl/evaluate.py --model results/.../best_model.zip \
        --scenario terrain_following/default --render pyvista --save-video --video-fps 30 \
        --run-dir algorithms/baseline/result/<run_id> \
        --media-dir algorithms/baseline/result/<run_id>/evaluations/media
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import yaml
import time

project_root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(project_root))

# 产物仍落在 algorithms/baseline/ 下（parents[1]），与 AGENTS.md 约定一致。
RESULT_ROOT = Path(__file__).resolve().parents[1] / "result"

from stable_baselines3 import DDPG, PPO, SAC, TD3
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
    "core": [
        "data_collection/default",
        "depth_tracking/default",
        "docking/default",
        "hover/default",
        "target_tracking/default",
        "terrain_following/default",
        "tidal_nav/default",
        "trajectory_tracking/default",
        "waypoint_nav/trainability/medium",
    ],
    "docking": [
        "docking/benchmarks/sac_easy_v1",
        "docking/benchmarks/sac_terminal_v1",
        "docking/benchmarks/sac_terminal_v2",
    ],
    "terrain_following": [
        "terrain_following/default",
        "terrain_following/benchmarks/complex_no_obstacles",
        "terrain_following/benchmarks/stress_rough_clearance",
    ],
}

ALGORITHMS = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "DDPG": DDPG,
}


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def extract_episode_success_with_source(info: Dict) -> Tuple[bool, str]:
    """Read success and record the exact info source used."""
    termination = info.get("termination", {})
    if isinstance(termination, dict) and "success" in termination:
        return bool(termination["success"]), "termination.success"

    episode_summary = info.get("episode_summary", {})
    if isinstance(episode_summary, dict) and "success" in episode_summary:
        return bool(episode_summary["success"]), "episode_summary.success"

    episode = info.get("episode", {})
    if isinstance(episode, dict) and "success" in episode:
        return bool(episode["success"]), "episode.success"

    return False, "missing"


def extract_episode_success(info: Dict) -> bool:
    """Read success from Gym-Ocean info, falling back to Monitor-style info."""
    return extract_episode_success_with_source(info)[0]


def update_reward_term_totals(totals: Dict[str, float], reward_terms: Any) -> None:
    """Accumulate numeric reward_terms exposed by Gym-Ocean info."""
    if not isinstance(reward_terms, dict):
        return
    for name, value in reward_terms.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            totals[str(name)] = totals.get(str(name), 0.0) + float(value)


def summarize_reward_terms(all_results: Dict[str, Dict]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Aggregate per-episode reward term totals for quick reward-shaping diagnosis."""
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for scenario, result in all_results.items():
        values_by_term: Dict[str, List[float]] = {}
        for episode in result.get("episodes", []):
            terms = episode.get("reward_terms") or {}
            if not isinstance(terms, dict):
                continue
            for name, value in terms.items():
                if isinstance(value, (int, float, np.integer, np.floating)):
                    values_by_term.setdefault(str(name), []).append(float(value))
        if values_by_term:
            summary[scenario] = {
                name: {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
                for name, values in values_by_term.items()
            }
    return summary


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
    media_dir: Optional[str] = None,
    vec_normalize_path: Optional[str] = None,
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
        media_dir: 图片/视频保存目录
    """
    # 确定环境渲染模式
    # 注意：matplotlib 渲染使用 AUVVisualizer，不需要设置环境渲染模式
    env_render_mode = None
    if render_mode == "pyvista" and HAS_PYVISTA:
        env_render_mode = "pyvista"
    # matplotlib 模式不设置 env_render_mode，使用 AUVVisualizer 单独渲染

    env = gym_ocean.make(scenario, render_mode=env_render_mode)

    # 加载 VecNormalize 统计量（如果训练时启用了 obs/reward 归一化）。
    # 训练侧契约：env 输出 raw 物理量，policy 必须吃归一化后的 obs。
    # 这里只对 policy.predict 用的 obs 做归一化，env.step/render/info 仍用 raw。
    vec_norm: Optional[VecNormalize] = None
    vec_normalize_loaded = False
    if vec_normalize_path and Path(vec_normalize_path).exists():
        dummy_venv = DummyVecEnv([lambda: gym_ocean.make(scenario)])
        vec_norm = VecNormalize.load(vec_normalize_path, dummy_venv)
        vec_norm.training = False
        vec_norm.norm_reward = False
        vec_normalize_loaded = True
        print(f"  使用 VecNormalize 统计量: {vec_normalize_path}")
    elif vec_normalize_path:
        print(f"  警告: 指定的 VecNormalize 路径不存在: {vec_normalize_path}")

    # 创建可视化器（用于记录数据和保存图像）
    viz = AUVVisualizer()

    # 对于 matplotlib 模式，绘制初始场景
    matplotlib_fig = None
    matplotlib_ax = None
    if render_mode == "matplotlib":
        import matplotlib.pyplot as plt

        matplotlib_fig = viz.plot_initial_state(env, save_path=None)
        plt.ion()  # 开启交互模式
        plt.show(block=False)

    all_rewards = []
    all_lengths = []
    episode_records = []
    successes = 0

    # 准备输出目录
    if (save_plots or save_screenshot or save_video) and media_dir:
        output_path = Path(media_dir)
        output_path.mkdir(parents=True, exist_ok=True)

    # 创建 PyVista 渲染器（用于视频录制）
    pyvista_renderer = None
    if save_video and HAS_PYVISTA:
        pyvista_renderer = PyVistaRenderer(
            render_mode="rgb_array",
            off_screen=True,
            bounds=env.bounds if hasattr(env, "bounds") else None,
        )

    for episode in range(n_episodes):
        obs, info = env.reset(seed=seed + episode)
        if hasattr(viz, "reset"):
            viz.reset()
        elif hasattr(viz, "history") and hasattr(viz.history, "reset"):
            viz.history.reset()

        episode_reward = 0
        episode_length = 0
        episode_reward_terms: Dict[str, float] = {}
        done = False

        # 保存初始状态（第一个episode）
        if episode == 0 and save_plots and media_dir:
            scenario_name = scenario.replace("/", "_")
            initial_path = output_path / f"{scenario_name}_initial_state.png"
            initial_fig = viz.plot_initial_state(env, save_path=str(initial_path))
            try:
                import matplotlib.pyplot as plt

                plt.close(initial_fig)
            except Exception:
                pass
            print(f"  保存初始状态: {initial_path.name}")

        # 启动视频录制
        if save_video and pyvista_renderer and media_dir:
            scenario_name = scenario.replace("/", "_")
            video_path = output_path / f"{scenario_name}_episode_{episode + 1}.mp4"
            pyvista_renderer.reset()
            pyvista_renderer.start_recording(str(video_path), fps=video_fps)
        step = 0
        while not done:
            step += 1
            policy_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
            action, _ = model.predict(policy_obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)

            # 更新可视化器数据
            viz.update(env, action)

            # 实时渲染
            if render_mode == "pyvista":
                env.render()
            elif render_mode == "matplotlib":
                # matplotlib 模式：更新图表（可选，这里只是保持窗口响应）
                import matplotlib.pyplot as plt

                plt.pause(0.01)

            # PyVista 视频录制
            if save_video and pyvista_renderer:
                pyvista_renderer.update(env, action)
                pyvista_renderer.render(env)

            episode_reward += reward
            episode_length += 1
            update_reward_term_totals(episode_reward_terms, info.get("reward_terms", {}))
            done = terminated or truncated
        print(f"Episode {episode + 1} done after {step} steps")
        # 停止视频录制
        if save_video and pyvista_renderer:
            saved_path = pyvista_renderer.stop_recording()
            if saved_path:
                print(f"  保存视频: {Path(saved_path).name}")

        all_rewards.append(episode_reward)
        all_lengths.append(episode_length)

        termination = info.get("termination", {})
        termination_reason = termination.get("reason", "unknown")
        termination_details = termination.get("details", {})

        # 检查是否成功，并记录 success 的确切来源，避免从 reward 事后反推。
        is_success, success_source = extract_episode_success_with_source(info)
        if is_success:
            successes += 1

        episode_record = {
            "scenario": scenario,
            "episode": episode + 1,
            "seed": seed + episode,
            "reward": float(episode_reward),
            "length": int(episode_length),
            "success": bool(is_success),
            "success_source": success_source,
            "reward_terms": json_safe(episode_reward_terms),
            "termination_reason": termination_reason,
            "termination_details": json_safe(termination_details),
            "truncated_or_terminated": bool(done),
            "vec_normalize_loaded": vec_normalize_loaded,
            "vec_normalize_path": vec_normalize_path,
        }
        episode_records.append(episode_record)

        # 保存回放结果图（每个episode）
        success_str = "success" if is_success else "failed"

        if save_plots and media_dir:
            scenario_name = scenario.replace("/", "_")
            episode_dir = output_path / f"{scenario_name}_episode_{episode + 1}"
            episode_dir.mkdir(exist_ok=True)
            figures = viz.plot_rollout_results(
                save_dir=str(episode_dir),
                show=False,
                termination_reason=termination_reason,
                termination_details=termination_details,
                is_success=is_success,
            )
            try:
                import matplotlib.pyplot as plt

                for fig in figures.values():
                    plt.close(fig)
            except Exception:
                pass

        # 保存 3D 截图（最后一帧）
        if save_screenshot and media_dir and render_mode == "pyvista":
            scenario_name = scenario.replace("/", "_")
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
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward": float(np.std(all_rewards)),
        "min_reward": float(np.min(all_rewards)),
        "max_reward": float(np.max(all_rewards)),
        "mean_length": float(np.mean(all_lengths)),
        "success_rate": successes / n_episodes,
        "all_rewards": [float(r) for r in all_rewards],
        "all_lengths": [int(l) for l in all_lengths],
        "episodes": episode_records,
        "vec_normalize_path": vec_normalize_path,
        "vec_normalize_loaded": vec_normalize_loaded,
    }


def main():
    parser = argparse.ArgumentParser(
        description="评估训练好的模型",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 评估单个场景
  python algorithms/baseline/drl/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario terrain_following/default

  # 评估 Docking smoke / terminal benchmarks
  python algorithms/baseline/drl/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario-group docking

  # 启用 PyVista 3D 可视化
  python algorithms/baseline/drl/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario docking/benchmarks/sac_terminal_v2 \\
      --render pyvista

  # 启用 Matplotlib 2D 可视化
  python algorithms/baseline/drl/evaluate.py \\
      --model results/.../best_model.zip \\
      --render matplotlib

  # 保存轨迹图和 3D 截图
  python algorithms/baseline/drl/evaluate.py \\
      --model results/.../best_model.zip \\
      --scenario-group docking \\
      --render pyvista \\
      --save-plots \\
      --save-screenshot \\
      --run-dir algorithms/baseline/result/<run_id> \\
      --media-dir algorithms/baseline/result/<run_id>/evaluations/media
        """,
    )
    parser.add_argument("--model", type=str, help="模型文件路径 (.zip)")
    parser.add_argument("--model-dir", type=str, help="模型目录（自动查找best_model.zip）")
    parser.add_argument("--scenario", type=str, help="单个场景配置路径")
    parser.add_argument(
        "--scenario-group",
        type=str,
        choices=list(SCENARIO_GROUPS.keys()),
        help="场景组 (core | docking | terrain_following)",
    )
    parser.add_argument(
        "--n-episodes", type=int, default=10, help="每个场景评估的episode数 (默认: 10)"
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子 (默认: 42)")
    parser.add_argument(
        "--render",
        type=str,
        choices=["pyvista", "matplotlib", "none"],
        default="none",
        help="渲染模式: pyvista (3D), matplotlib (2D), none (无)",
    )
    parser.add_argument("--save-plots", action="store_true", help="保存 2D 轨迹图像")
    parser.add_argument(
        "--save-screenshot", action="store_true", help="保存 3D 截图 (需要 --render pyvista)"
    )
    parser.add_argument("--save-video", action="store_true", help="录制 PyVista 3D 视频 (MP4)")
    parser.add_argument("--video-fps", type=int, default=30, help="视频帧率 (默认: 30)")
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="标准 run 根目录；evaluation.yaml/json、episodes.tsv 和 metrics/results_summary.json 写到这里",
    )
    parser.add_argument(
        "--media-dir",
        type=str,
        default=None,
        help="图片/视频保存目录 (默认: <run-dir>/evaluations/media)",
    )
    parser.add_argument(
        "--vec-normalize-path",
        type=str,
        default=None,
        help="VecNormalize 统计量文件 (默认: 自动从 model 同目录查找 vec_normalize.pkl；"
        "若训练未启用 normalize_obs 可显式传空串禁用)",
    )

    args = parser.parse_args()

    # 检查 PyVista 依赖
    if args.render == "pyvista" and not HAS_PYVISTA:
        print("警告: PyVista 未安装，回退到 matplotlib")
        print("  安装: pip install pyvista")
        args.render = "matplotlib"

    if args.save_video and not HAS_PYVISTA:
        print("警告: PyVista 未安装，无法录制视频")
        print("  安装: pip install pyvista")
        args.save_video = False

    # 转换 render 参数
    render_mode = None if args.render == "none" else args.render

    # 加载模型
    if args.model:
        model_path = Path(args.model)
    elif args.model_dir:
        model_dir = Path(args.model_dir)
        model_path = model_dir / "best_model.zip"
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

    # 自动检测 VecNormalize 统计量文件。
    # 若用户显式传了 --vec-normalize-path（即使是空串）则使用其值；否则在 model 同目录找。
    # 统计量与模型时点匹配（train.py 落盘契约）：
    #   - final_model.zip → vec_normalize_final.pkl（训练结束时的最终统计）
    #   - best_model.zip / 其它 → vec_normalize.pkl（与 best_model 时点一致）
    # 都按 "首选匹配文件 → 回退 vec_normalize.pkl" 的顺序探测。
    if args.vec_normalize_path is None:
        parent = model_path.parent
        if "final" in model_path.stem:
            preferred = [parent / "vec_normalize_final.pkl", parent / "vec_normalize.pkl"]
        else:
            preferred = [parent / "vec_normalize.pkl"]
        vec_normalize_path = next((str(p) for p in preferred if p.exists()), None)
        if vec_normalize_path:
            print(f"自动检测到 VecNormalize: {vec_normalize_path}\n")
        else:
            print(
                "未检测到 vec_normalize 统计；将使用 raw obs 评估（仅当训练未启用 normalize_obs 时正确）\n"
            )
    else:
        vec_normalize_path = args.vec_normalize_path or None
        if vec_normalize_path:
            print(f"使用指定的 VecNormalize: {vec_normalize_path}\n")
        else:
            print("已显式禁用 VecNormalize（--vec-normalize-path 为空）\n")

    # 确定要评估的场景
    if args.scenario:
        scenarios = [args.scenario]
    elif args.scenario_group:
        scenarios = SCENARIO_GROUPS[args.scenario_group]
    else:
        print("错误: 必须指定 --scenario 或 --scenario-group")
        parser.print_help()
        return

    # 确定标准 run 根目录。
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        if args.scenario:
            scenario_path = Path(args.scenario)
            run_dir = RESULT_ROOT / scenario_path.parent / model_path.parent.name
        else:
            run_dir = RESULT_ROOT / (args.scenario_group or "custom") / model_path.parent.name

    media_dir = Path(args.media_dir) if args.media_dir else run_dir / "evaluations" / "media"
    media_output_dir = str(media_dir) if (args.save_plots or args.save_screenshot or args.save_video) else None

    # 评估
    print("=" * 70)
    print(f"评估 {len(scenarios)} 个场景")
    print(f"每场景 {args.n_episodes} 个episode")
    if render_mode:
        print(f"渲染模式: {render_mode}")
    print(f"Run 目录: {run_dir}/")
    if args.save_plots or args.save_screenshot or args.save_video:
        print(f"媒体目录: {media_dir}/")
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
            media_dir=media_output_dir,
            vec_normalize_path=vec_normalize_path,
        )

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

    mean_rewards = [r["mean_reward"] for r in all_results.values()]
    success_rates = [r["success_rate"] for r in all_results.values()]
    reward_terms_summary = summarize_reward_terms(all_results)

    print(f"\n整体表现:")
    print(f"  平均奖励: {np.mean(mean_rewards):.2f} +/- {np.std(mean_rewards):.2f}")
    print(f"  平均成功率: {np.mean(success_rates)*100:.1f}%")

    print(f"\n各场景排名（按平均奖励）:")
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]["mean_reward"], reverse=True)
    for i, (scenario, results) in enumerate(sorted_results, 1):
        if results["success_rate"] > 0.8:
            status = "[OK]"
        elif results["success_rate"] > 0.5:
            status = "[--]"
        else:
            status = "[XX]"
        print(
            f"  {i}. {status} {scenario:50s} {results['mean_reward']:8.2f} ({results['success_rate']*100:.0f}%)"
        )

    # 保存结果
    save_path = run_dir / "evaluation.yaml"
    if save_path:
        run_dir.mkdir(parents=True, exist_ok=True)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        # 准备保存数据（移除不可序列化的内容）
        save_data = {
            "model": str(model_path),
            "algorithm": algo,
            "n_episodes": args.n_episodes,
            "seed": args.seed,
            "vec_normalize_path": vec_normalize_path,
            "vec_normalize_loaded": {
                scenario: r["vec_normalize_loaded"] for scenario, r in all_results.items()
            },
            "results": {
                scenario: {
                    "mean_reward": r["mean_reward"],
                    "std_reward": r["std_reward"],
                    "min_reward": r["min_reward"],
                    "max_reward": r["max_reward"],
                    "mean_length": r["mean_length"],
                    "success_rate": r["success_rate"],
                }
                for scenario, r in all_results.items()
            },
            "summary": {
                "mean_reward": float(np.mean(mean_rewards)),
                "std_reward": float(np.std(mean_rewards)),
                "mean_success_rate": float(np.mean(success_rates)),
            },
            "reward_terms_summary": reward_terms_summary,
            "episodes": {scenario: r["episodes"] for scenario, r in all_results.items()},
        }

        with open(save_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(
                json_safe(save_data),
                f,
                default_flow_style=False,
                allow_unicode=True,
                sort_keys=False,
            )

        print(f"\n结果已保存到: {save_path}")

        json_path = save_path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_safe(save_data), f, ensure_ascii=False, indent=2, sort_keys=True)
            f.write("\n")
        print(f"JSON 证据已保存到: {json_path}")

        episode_rows = []
        for scenario, result in all_results.items():
            for episode in result["episodes"]:
                row = dict(episode)
                row["termination_details"] = json.dumps(
                    json_safe(row.get("termination_details", {})),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                row["reward_terms"] = json.dumps(
                    json_safe(row.get("reward_terms", {})),
                    ensure_ascii=False,
                    sort_keys=True,
                )
                episode_rows.append(row)

        episodes_path = run_dir / "episodes.tsv"
        fieldnames = [
            "scenario",
            "episode",
            "seed",
            "reward",
            "length",
            "success",
            "success_source",
            "reward_terms",
            "termination_reason",
            "termination_details",
            "truncated_or_terminated",
            "vec_normalize_loaded",
            "vec_normalize_path",
        ]
        with open(episodes_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            for row in episode_rows:
                writer.writerow({name: row.get(name) for name in fieldnames})
        print(f"Episode 证据已保存到: {episodes_path}")

        metrics_summary = {
            "status": "evaluated",
            "model": str(model_path),
            "algorithm": algo,
            "n_episodes": args.n_episodes,
            "seed": args.seed,
            "vec_normalize_path": vec_normalize_path,
            "vec_normalize_loaded": save_data["vec_normalize_loaded"],
            "results": save_data["results"],
            "summary": save_data["summary"],
            "reward_terms_summary": reward_terms_summary,
            "episode_evidence": str(episodes_path),
            "evaluation_yaml": str(save_path),
            "evaluation_json": str(json_path),
        }
        metrics_dir = run_dir / "metrics"
        metrics_dir.mkdir(parents=True, exist_ok=True)
        metrics_summary_path = metrics_dir / "results_summary.json"
        with open(metrics_summary_path, "w", encoding="utf-8") as f:
            json.dump(
                json_safe(metrics_summary),
                f,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            f.write("\n")
        print(f"Metrics summary 已保存到: {metrics_summary_path}")

        evaluations_dir = run_dir / "evaluations"
        evaluations_dir.mkdir(parents=True, exist_ok=True)
        with open(evaluations_dir / "evaluation.json", "w", encoding="utf-8") as f:
            json.dump(
                json_safe(save_data),
                f,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            f.write("\n")

    print("=" * 70)


if __name__ == "__main__":
    main()
