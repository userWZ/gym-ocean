#!/usr/bin/env python3
"""Ablation experiments for the active Residual RL paper matrix."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from algorithms.residual_rl.collect_pid_data import collect
from algorithms.residual_rl.pretrain_bc import ResidualBCTrainer
from algorithms.residual_rl.registry import (
    DEFAULT_EVAL_EPISODES,
    OUTPUT_ROOT,
    QUICK_EVAL_EPISODES,
    RESULT_ROOT,
    get_config,
    get_task,
    get_timesteps,
    task_names,
)
from algorithms.residual_rl.run_paper_experiments import (
    evaluate_trained_model,
    run_experiment,
    train_residual,
)


ALPHA_TASKS = ("path_following", "hover")
ALPHAS = (0.1, 0.2, 0.3, 0.5)
GATE_BETAS = (-3.0, -2.0, -1.0, 0.0)
ROBUSTNESS_TASKS = ("path_following", "hover", "terrain_following")
PRETRAIN_TASKS = ("path_following", "terrain_following")


def _write_results(name: str, results: List[Dict]) -> None:
    out_dir = RESULT_ROOT / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{name}.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


def run_scale_sensitivity(quick: bool = False, seed: int = 42) -> List[Dict]:
    """Run alpha={0.1,0.2,0.3,0.5} on PF/Hover moderate."""
    results: List[Dict] = []
    for task in ALPHA_TASKS:
        for alpha in ALPHAS:
            summary = run_experiment(
                task=task,
                difficulty="moderate",
                method="res_ppo",
                seed=seed,
                quick=quick,
                scale=alpha,
            )
            summary["ablation"] = "scale_sensitivity"
            summary["scale"] = alpha
            results.append(summary)
    _write_results("scale_sensitivity", results)
    return results


def run_gate_init(quick: bool = False, seed: int = 42) -> List[Dict]:
    """Run beta={-3,-2,-1,0} for AR-PPO on PathFollowing moderate."""
    results: List[Dict] = []
    for beta in GATE_BETAS:
        summary = run_experiment(
            task="path_following",
            difficulty="moderate",
            method="ar_ppo",
            seed=seed,
            quick=quick,
            gate_init_beta=beta,
        )
        summary["ablation"] = "gate_init"
        summary["gate_init_beta"] = beta
        results.append(summary)
    _write_results("gate_init", results)
    return results


def run_robustness(quick: bool = False, seed: int = 42) -> List[Dict]:
    """Train on calm and evaluate the same model on calm/moderate/rough."""
    results: List[Dict] = []
    for task in ROBUSTNESS_TASKS:
        spec = get_task(task)
        train_config = get_config(task, "calm")
        timesteps = get_timesteps(task, "calm", quick=quick)
        n_eval = QUICK_EVAL_EPISODES if quick else DEFAULT_EVAL_EPISODES

        for method in ("res_ppo", "ar_ppo"):
            mode = "adaptive" if method == "ar_ppo" else "additive"
            method_label = "AR-PPO" if method == "ar_ppo" else "Res-PPO"
            output_dir = (
                OUTPUT_ROOT / "ablation" / "robustness" /
                task / method / f"seed_{seed}"
            )
            model_path = train_residual(
                task=task,
                config_name=train_config,
                baseline=spec.baseline,
                mode=mode,
                timesteps=timesteps,
                output_dir=output_dir,
                seed=seed,
                quick=quick,
            )

            for difficulty in spec.difficulties:
                eval_dir = (
                    RESULT_ROOT / "ablation" / "robustness" /
                    task / difficulty / method / f"seed_{seed}"
                )
                summary = evaluate_trained_model(
                    task=task,
                    config_name=get_config(task, difficulty),
                    model_path=model_path,
                    baseline=spec.baseline,
                    mode=mode,
                    method_label=method_label,
                    n_episodes=n_eval,
                    seed=seed,
                    output_dir=eval_dir,
                )
                summary["ablation"] = "robustness"
                summary["train_difficulty"] = "calm"
                summary["eval_difficulty"] = difficulty
                summary["method_key"] = method
                summary["stress_test"] = difficulty in spec.stress_difficulties
                results.append(summary)
    _write_results("robustness", results)
    return results


def _train_res_ppo_bc(
    task: str,
    difficulty: str,
    quick: bool,
    seed: int,
) -> Path:
    """Collect PID data, train zero-residual BC, then fine-tune Res-PPO."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv

    from gym_ocean.config import Config
    from gym_ocean.envs.wrappers.residual import wrap_residual_rl

    spec = get_task(task)
    config_name = get_config(task, difficulty)
    output_dir = (
        OUTPUT_ROOT / "ablation" / "pretrain_bc" /
        task / difficulty / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = output_dir / "pid_rollouts.npz"
    collect(
        task=task,
        config_preset=config_name,
        controller_name=spec.baseline,
        controller_config=None,
        n_episodes=2 if quick else 500,
        output_path=str(data_path),
        seed=seed,
    )

    data = np.load(data_path)
    observations = data["observations"]
    actions = data["actions"]
    obs_dim = observations.shape[1] + actions.shape[1]
    act_dim = actions.shape[1]

    trainer = ResidualBCTrainer(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_dims=(256, 256),
        lr=1e-3,
    )
    trainer.train(
        observations=observations,
        actions=actions,
        epochs=2 if quick else 100,
        batch_size=256,
        augment_with_baseline=True,
    )
    trainer.save(str(output_dir / "bc_pretrained.pt"))

    def make_env():
        cfg = Config.from_yaml(config_name)
        env = spec.env_cls(env_config=cfg)
        env = wrap_residual_rl(
            env,
            baseline_name=spec.baseline,
            residual_scale=0.3,
            augment_obs=True,
            mode="additive",
        )
        return Monitor(env)

    vec_env = DummyVecEnv([make_env])
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=3e-4,
        n_steps=512 if quick else 2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
        tensorboard_log=str(output_dir / "tb_logs"),
        verbose=1,
        seed=seed,
    )
    model = trainer.init_sb3_model(model)
    model.learn(
        total_timesteps=get_timesteps(task, difficulty, quick=quick),
        progress_bar=True,
    )
    model.save(str(output_dir / "final_model"))
    vec_env.close()
    return output_dir / "final_model.zip"


def run_pretrain_bc(quick: bool = False, seed: int = 42) -> List[Dict]:
    """Compare cold-start Res-PPO against Res-PPO-BC on moderate tasks."""
    results: List[Dict] = []
    n_eval = QUICK_EVAL_EPISODES if quick else DEFAULT_EVAL_EPISODES
    for task in PRETRAIN_TASKS:
        spec = get_task(task)
        difficulty = "moderate"
        cold = run_experiment(
            task=task,
            difficulty=difficulty,
            method="res_ppo",
            seed=seed,
            quick=quick,
        )
        cold["ablation"] = "pretrain_bc"
        cold["variant"] = "cold_start"
        results.append(cold)

        model_path = _train_res_ppo_bc(task, difficulty, quick, seed)
        eval_dir = (
            RESULT_ROOT / "ablation" / "pretrain_bc" /
            task / difficulty / "res_ppo_bc" / f"seed_{seed}"
        )
        warm = evaluate_trained_model(
            task=task,
            config_name=get_config(task, difficulty),
            model_path=model_path,
            baseline=spec.baseline,
            mode="additive",
            method_label="Res-PPO-BC",
            n_episodes=n_eval,
            seed=seed,
            output_dir=eval_dir,
        )
        warm["ablation"] = "pretrain_bc"
        warm["variant"] = "pid_bc_warm_start"
        warm["method_key"] = "res_ppo_bc"
        results.append(warm)
    _write_results("pretrain_bc", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Residual RL ablations")
    parser.add_argument(
        "--experiment",
        choices=["scale_sensitivity", "gate_init", "pretrain_bc", "robustness"],
        default=None,
    )
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--task", default=None, choices=task_names(),
                        help="Reserved for future per-task ablations")
    args = parser.parse_args()

    if args.all or args.experiment == "scale_sensitivity":
        run_scale_sensitivity(args.quick, args.seed)
    if args.all or args.experiment == "gate_init":
        run_gate_init(args.quick, args.seed)
    if args.all or args.experiment == "pretrain_bc":
        run_pretrain_bc(args.quick, args.seed)
    if args.all or args.experiment == "robustness":
        run_robustness(args.quick, args.seed)


if __name__ == "__main__":
    main()
