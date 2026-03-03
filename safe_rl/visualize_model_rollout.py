#!/usr/bin/env python3
"""Safe RL 模型回放可视化（参考 baselines/evaluate.py 能力）。"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _resolve_normalize_path(model_path: str) -> Optional[str]:
    normalize_path = model_path.replace("final_model.zip", "vec_normalize.pkl")
    normalize_path = normalize_path.replace(".zip", "").replace("_model", "")
    if os.path.exists(normalize_path + "/vec_normalize.pkl"):
        normalize_path = normalize_path + "/vec_normalize.pkl"
    return normalize_path if os.path.exists(normalize_path) else None


def _build_safe_env(scenario: str, seed: int, render_mode: Optional[str]):
    import gym_ocean
    from gym_ocean.config import Config
    from gym_ocean.envs.wrappers.safe_rl_wrapper import SafeRLWrapper

    config = Config.from_yaml(scenario)
    base_env = gym_ocean.make(config, render_mode=render_mode)
    env = SafeRLWrapper(base_env, cost_limit=25.0, auto_detect_limits=True)
    env.reset(seed=seed)
    return env


def load_model_and_env(
    model_path: str,
    scenario: str,
    seed: int,
    render_mode: Optional[str],
    verbose: int = 1,
) -> Tuple[object, object]:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from safe_rl.algorithms import LagrangianPPO
    from safe_rl.algorithms.tp_spo import TPSPO

    vec_env = DummyVecEnv([lambda: _build_safe_env(scenario=scenario, seed=seed, render_mode=render_mode)])

    normalize_path = _resolve_normalize_path(model_path)
    if normalize_path is not None:
        if verbose > 0:
            print(f"Loading normalization: {normalize_path}")
        vec_env = VecNormalize.load(normalize_path, vec_env)
        vec_env.training = False
        vec_env.norm_reward = False

    model = None
    base_path = model_path[:-4] if model_path.endswith(".zip") else model_path

    if os.path.exists(base_path + "_tpspo.pkl"):
        try:
            model = TPSPO.load(model_path, env=vec_env)
            if verbose > 0:
                print("Loaded as TPSPO")
        except Exception:
            model = None

    if model is None:
        try:
            model = LagrangianPPO.load(model_path, env=vec_env)
            if verbose > 0:
                print("Loaded as LagrangianPPO")
        except Exception:
            model = PPO.load(model_path, env=vec_env)
            if verbose > 0:
                print("Loaded as PPO")

    return model, vec_env


def run_rollout(
    model,
    vec_env,
    scenario: str,
    output_dir: Path,
    max_steps: int,
    deterministic: bool,
    seed: int,
    render_mode: Optional[str],
    save_plots: bool,
    save_screenshot: bool,
    save_video: bool,
    video_fps: int,
):
    from gym_ocean.visualization import AUVVisualizer, HAS_PYVISTA, PyVistaRenderer
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    viz = AUVVisualizer()
    obs = vec_env.reset()

    base_env = vec_env.envs[0]
    while hasattr(base_env, "env"):
        base_env = base_env.env

    if render_mode == "matplotlib":
        try:
            viz.plot_initial_state(base_env, save_path=str(output_dir / "initial_state.png"))
        except Exception as e:
            print(f"Warning: matplotlib initial plot failed: {e}")

    pyvista_renderer = None
    need_pyvista_offscreen = (render_mode == "pyvista") or save_video or save_screenshot
    if need_pyvista_offscreen and HAS_PYVISTA and PyVistaRenderer is not None:
        pyvista_renderer = PyVistaRenderer(
            render_mode="rgb_array",
            off_screen=True,
            bounds=getattr(base_env, "bounds", None),
        )
        pyvista_renderer.reset()
        if save_video:
            pyvista_renderer.start_recording(str(output_dir / "rollout.mp4"), fps=video_fps)

    total_reward = 0.0
    termination_reason = "max_steps"
    is_success = False
    collided = False

    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, done, infos = vec_env.step(action)

        info = infos[0] if isinstance(infos, (list, tuple)) else infos
        total_reward += float(reward[0])

        action_for_viz = action[0] if isinstance(action, np.ndarray) and action.ndim > 1 else action
        viz.update(base_env, action_for_viz)

        if pyvista_renderer is not None:
            pyvista_renderer.update(base_env, action_for_viz)
            pyvista_renderer.render(base_env)

        if info.get("collision", {}).get("collided", False):
            collided = True

        if bool(done[0]):
            termination_reason = info.get("termination_reason", "done")
            is_success = info.get("is_success", info.get("episode", {}).get("success", False))
            break

    if save_plots:
        viz.plot_rollout_results(
            save_dir=str(output_dir),
            show=False,
            termination_reason=termination_reason,
            is_success=is_success,
        )

    if save_screenshot and render_mode == "pyvista":
        screenshot_path = output_dir / "pyvista_last_frame.png"
        try:
            if pyvista_renderer is not None:
                frame = pyvista_renderer.render(base_env)
                if frame is not None:
                    plt.imsave(str(screenshot_path), frame)
                    print(f"Saved screenshot: {screenshot_path}")
            elif hasattr(base_env, "renderer") and getattr(base_env.renderer, "plotter", None) is not None:
                base_env.renderer.plotter.screenshot(str(screenshot_path))
                print(f"Saved screenshot: {screenshot_path}")
        except Exception as e:
            print(f"Warning: save screenshot failed: {e}")

    if pyvista_renderer is not None:
        saved_video = pyvista_renderer.stop_recording() if save_video else None
        pyvista_renderer.close()
        if saved_video:
            print(f"Saved video: {saved_video}")

    summary = {
        "scenario": scenario,
        "seed": seed,
        "max_steps": max_steps,
        "deterministic": deterministic,
        "render_mode": render_mode,
        "total_reward": total_reward,
        "termination_reason": termination_reason,
        "is_success": bool(is_success),
        "collided": bool(collided),
        "saved_dir": str(output_dir),
    }

    with (output_dir / "rollout_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nRollout Summary")
    print("-" * 40)
    for key, value in summary.items():
        print(f"{key}: {value}")


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize a trained Safe RL model rollout")
    parser.add_argument("--model", type=str, required=True, help="模型路径 (zip)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="terrain_following/curriculum_v2/level3_hard",
        help="场景配置路径",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--max-steps", type=int, default=2000, help="最大步数")
    parser.add_argument("--stochastic", action="store_true", help="使用随机策略（默认确定性）")
    parser.add_argument(
        "--render",
        type=str,
        choices=["none", "matplotlib", "pyvista"],
        default="none",
        help="渲染模式",
    )
    parser.add_argument("--save-plots", action="store_true", help="保存 rollout matplotlib 图")
    parser.add_argument("--save-screenshot", action="store_true", help="保存 pyvista 截图")
    parser.add_argument("--save-video", action="store_true", help="录制 pyvista 视频")
    parser.add_argument("--video-fps", type=int, default=30, help="视频帧率")
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_plots/terrain_following/model_rollout",
        help="输出目录",
    )
    parser.add_argument("--verbose", type=int, default=1)
    return parser.parse_args()


def main():
    from gym_ocean.visualization import HAS_PYVISTA

    args = parse_args()
    model_path = str((PROJECT_ROOT / args.model).resolve()) if not os.path.isabs(args.model) else args.model

    if args.render == "pyvista" and not HAS_PYVISTA:
        print("Warning: PyVista not available, fallback to none")
        args.render = "none"

    if args.save_video and not HAS_PYVISTA:
        print("Warning: PyVista not available, disable video")
        args.save_video = False

    model_name = Path(model_path).parent.name
    scenario_name = args.scenario.replace("/", "_")
    output_dir = (PROJECT_ROOT / args.output_dir / f"{model_name}_{scenario_name}_seed{args.seed}").resolve()

    render_mode = None if args.render == "none" else args.render
    save_plots = args.save_plots or (args.render == "matplotlib")

    effective_render_mode = render_mode
    if render_mode == "pyvista" and not os.environ.get("DISPLAY"):
        if args.verbose > 0:
            print("No DISPLAY detected, using off-screen PyVista renderer")
        effective_render_mode = None

    model, vec_env = load_model_and_env(
        model_path=model_path,
        scenario=args.scenario,
        seed=args.seed,
        render_mode=effective_render_mode,
        verbose=args.verbose,
    )
    try:
        run_rollout(
            model=model,
            vec_env=vec_env,
            scenario=args.scenario,
            output_dir=output_dir,
            max_steps=args.max_steps,
            deterministic=not args.stochastic,
            seed=args.seed,
            render_mode=render_mode,
            save_plots=save_plots,
            save_screenshot=args.save_screenshot,
            save_video=args.save_video,
            video_fps=args.video_fps,
        )
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
