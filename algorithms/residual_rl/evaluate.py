#!/usr/bin/env python3
"""
Residual RL 综合评估系统。

收集任务级 KPI、终止原因分布、成功率等指标，
输出结构化 JSON 报告和终端表格汇总。

Usage:
    # 评估 PID 基线
    python algorithms/residual_rl/evaluate.py \
        --task path_following --config residual_rl/pf_calm

    # 评估 Res-PPO 模型 vs PID
    python algorithms/residual_rl/evaluate.py \
        --task path_following --config residual_rl/pf_calm \
        --residual-model algorithms/residual_rl/output/.../best_model.zip

    # 评估多种方法
    python algorithms/residual_rl/evaluate.py \
        --task path_following --config residual_rl/pf_calm \
        --residual-model output/.../best_model.zip \
        --pure-rl-model output/.../best_model.zip \
        --episodes 100

    # Adaptive 模式评估
    python algorithms/residual_rl/evaluate.py \
        --task path_following --config residual_rl/pf_calm \
        --residual-model output/.../best_model.zip \
        --mode adaptive --episodes 50
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from stable_baselines3 import PPO

from gym_ocean.config import Config
from gym_ocean.envs.wrappers.residual import (
    create_baseline_controller,
    wrap_residual_rl,
)
from algorithms.residual_rl.registry import RESULT_ROOT, get_task, task_names


# -----------------------------------------------------------------------
#  每步指标收集
# -----------------------------------------------------------------------

class StepMetricsCollector:
    """收集每步的任务级指标，用于计算 RMSE 等汇总统计。"""

    def __init__(self, task: str):
        self.task = task
        self._step_values: Dict[str, List[float]] = defaultdict(list)

    def collect(self, info: Dict[str, Any]) -> None:
        tm = info.get("task_metrics", {})
        if self.task == "path_following":
            self._append(tm, "cross_track_error")
            self._append(tm, "heading_error")
        elif self.task == "hover":
            self._append(tm, "position_error")
        elif self.task == "trajectory_tracking":
            self._append_first(tm, "position_error_norm", "position_error_magnitude")
            self._append(tm, "cross_track_error")
        elif self.task == "terrain_following":
            self._append(tm, "clearance_error")
            self._append(tm, "cross_track_error")

    def _append(self, d: Dict, key: str) -> None:
        v = d.get(key)
        if v is not None:
            self._step_values[key].append(float(v))

    def _append_first(self, d: Dict, canonical_key: str, *candidate_keys: str) -> None:
        for key in (canonical_key, *candidate_keys):
            v = d.get(key)
            if v is not None:
                self._step_values[canonical_key].append(float(v))
                return

    def summarize(self, info: Dict[str, Any]) -> Dict[str, Any]:
        """在 episode 结束时，基于收集的逐步值和最终 info 生成汇总。"""
        result: Dict[str, Any] = {}
        tm = info.get("task_metrics", {})

        for key, values in self._step_values.items():
            if values:
                arr = np.array(values)
                result[f"{key}_mean"] = float(np.mean(arr))
                result[f"{key}_max"] = float(np.max(arr))
                result[f"{key}_rmse"] = float(np.sqrt(np.mean(arr ** 2)))

        if self.task == "path_following":
            result["progress_pct"] = float(tm.get("progress", 0.0)) * 100
            result["reached_goal"] = bool(tm.get("reached_goal", False))
            result["goal_distance"] = float(tm.get("goal_distance", 0.0))

        elif self.task == "hover":
            result["max_stable_steps"] = int(
                tm.get("consecutive_stable_steps", 0)
            )
            result["stability_progress"] = float(
                tm.get("stability_progress", 0.0)
            )

        elif self.task == "trajectory_tracking":
            result["trajectory_complete"] = bool(
                tm.get("trajectory_complete", False)
            )
            result["time_progress"] = float(tm.get("time_progress", 0.0))

        elif self.task == "terrain_following":
            result["progress_pct"] = float(tm.get("progress", 0.0)) * 100
            result["reached_goal"] = bool(tm.get("reached_goal", False))
            result["clearance"] = float(tm.get("clearance", 0.0))
            result["target_clearance"] = float(
                tm.get("target_clearance", 0.0)
            )

        return result


# -----------------------------------------------------------------------
#  终止原因解析
# -----------------------------------------------------------------------

def extract_termination(info: Dict[str, Any]) -> Dict[str, Any]:
    """从 info['termination'] 中提取终止原因。"""
    term = info.get("termination", {})
    return {
        "terminated": bool(term.get("terminated", False)),
        "truncated": bool(term.get("truncated", False)),
        "reason": term.get("reason", "unknown"),
        "category": term.get("category", "unknown"),
    }


# -----------------------------------------------------------------------
#  评估运行器
# -----------------------------------------------------------------------

def run_episodes(
    env,
    task: str,
    n_episodes: int,
    seed: int,
    agent=None,
    controller=None,
    deterministic: bool = True,
) -> List[Dict[str, Any]]:
    """通用 episode 评估循环。

    agent 和 controller 二选一：
      - agent: SB3 模型（.predict）
      - controller: BaselineController（.compute_action）
    """
    results = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed + ep)
        if controller is not None:
            controller.reset()

        collector = StepMetricsCollector(task)
        ep_return = 0.0
        ep_len = 0
        residual_norms: List[float] = []
        gate_values: List[float] = []
        gate_raws: List[float] = []
        action_smoothness: List[float] = []
        energy_values: List[float] = []
        prev_executed_action: Optional[np.ndarray] = None
        done = False

        while not done:
            if agent is not None:
                action, _ = agent.predict(obs, deterministic=deterministic)
            else:
                action = np.asarray(
                    controller.compute_action(env), dtype=np.float32
                )

            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            ep_len += 1
            collector.collect(info)

            executed_action = info.get("combined_action", action)
            executed_action = np.asarray(executed_action, dtype=np.float32)
            if prev_executed_action is not None:
                action_smoothness.append(
                    float(np.linalg.norm(executed_action - prev_executed_action))
                )
            prev_executed_action = executed_action

            if "residual_norm" in info:
                residual_norms.append(info["residual_norm"])
            if "gate_raw" in info:
                gate_raws.append(info["gate_raw"])
            if "gate_value" in info:
                gate_values.append(info["gate_value"])
            tm = info.get("task_metrics", {})
            for key in ("energy", "energy_consumed", "total_energy", "power"):
                if key in tm:
                    energy_values.append(float(tm[key]))
                    break

            done = terminated or truncated

        ep_info = info.get("episode", {})
        term_info = extract_termination(info)

        ep_result: Dict[str, Any] = {
            "episode": ep,
            "return": float(ep_return),
            "length": int(ep_len),
            "success": bool(ep_info.get("success", False)),
            **term_info,
            **collector.summarize(info),
        }

        if residual_norms:
            ep_result["mean_residual_norm"] = float(np.mean(residual_norms))
            ep_result["max_residual_norm"] = float(np.max(residual_norms))
            ep_result["residual_active_ratio"] = float(
                np.mean([n > 0.05 for n in residual_norms])
            )
        if gate_raws:
            ep_result["mean_gate_raw"] = float(np.mean(gate_raws))
            ep_result["max_gate_raw"] = float(np.max(gate_raws))
        if gate_values:
            ep_result["mean_gate_value"] = float(np.mean(gate_values))
            ep_result["max_gate_value"] = float(np.max(gate_values))
        if action_smoothness:
            ep_result["action_smoothness_mean"] = float(np.mean(action_smoothness))
            ep_result["action_smoothness_max"] = float(np.max(action_smoothness))
        if energy_values:
            ep_result["energy_mean"] = float(np.mean(energy_values))
            ep_result["energy_sum"] = float(np.sum(energy_values))

        results.append(ep_result)

    return results


# -----------------------------------------------------------------------
#  汇总与输出
# -----------------------------------------------------------------------

def build_summary(
    name: str, task: str, config: str, results: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """从 episode 结果列表构建汇总统计。"""
    returns = [r["return"] for r in results]
    lengths = [r["length"] for r in results]
    successes = [r["success"] for r in results]

    termination_counts: Dict[str, int] = defaultdict(int)
    for r in results:
        key = f"{r.get('category', '?')}/{r.get('reason', '?')}"
        termination_counts[key] += 1

    summary: Dict[str, Any] = {
        "method": name,
        "task": task,
        "config": config,
        "n_episodes": len(results),
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "length_mean": float(np.mean(lengths)),
        "success_rate": float(np.mean(successes)),
        "termination_breakdown": dict(termination_counts),
    }

    kpi_keys = set()
    for r in results:
        kpi_keys.update(
            k for k in r if k.endswith(("_rmse", "_mean", "_max", "_pct"))
        )
        kpi_keys.update(
            k
            for k in r
            if k
            in (
                "reached_goal",
                "trajectory_complete",
                "max_stable_steps",
                "stability_progress",
                "goal_distance",
                "time_progress",
            )
        )
    for key in sorted(kpi_keys):
        vals = [r[key] for r in results if key in r]
        if vals:
            if isinstance(vals[0], bool):
                summary[f"kpi_{key}"] = float(np.mean(vals))
            else:
                summary[f"kpi_{key}_mean"] = float(np.mean(vals))
                summary[f"kpi_{key}_std"] = float(np.std(vals))

    residual_norms = [r["mean_residual_norm"] for r in results if "mean_residual_norm" in r]
    if residual_norms:
        summary["residual_norm_mean"] = float(np.mean(residual_norms))
    gate_raws = [r["mean_gate_raw"] for r in results if "mean_gate_raw" in r]
    if gate_raws:
        summary["gate_raw_mean"] = float(np.mean(gate_raws))
    gate_vals = [r["mean_gate_value"] for r in results if "mean_gate_value" in r]
    if gate_vals:
        summary["gate_value_mean"] = float(np.mean(gate_vals))
    smooth_vals = [
        r["action_smoothness_mean"] for r in results
        if "action_smoothness_mean" in r
    ]
    if smooth_vals:
        summary["action_smoothness_mean"] = float(np.mean(smooth_vals))
    energy_vals = [r["energy_sum"] for r in results if "energy_sum" in r]
    if energy_vals:
        summary["energy_sum_mean"] = float(np.mean(energy_vals))

    return summary


def print_summary_table(summaries: List[Dict[str, Any]], task: str) -> None:
    """打印终端汇总表格。"""
    print(f"\n{'=' * 80}")
    print(f"  综合评估结果 — {task}")
    print(f"{'=' * 80}")

    header_parts = [
        f"{'方法':<18}",
        f"{'Return':>10}",
        f"{'Success':>9}",
        f"{'Length':>8}",
    ]
    if task == "path_following":
        header_parts += [f"{'CTE_RMSE':>10}", f"{'Progress%':>10}"]
    elif task == "hover":
        header_parts += [f"{'PE_RMSE':>10}", f"{'MaxStable':>10}"]
    elif task == "trajectory_tracking":
        header_parts += [f"{'PE_RMSE':>10}", f"{'TimeProg':>10}"]
    elif task == "terrain_following":
        header_parts += [f"{'CE_RMSE':>10}", f"{'Progress%':>10}"]

    header = " ".join(header_parts)
    print(header)
    print("─" * len(header))

    for s in summaries:
        parts = [
            f"{s['method']:<18}",
            f"{s['return_mean']:>7.1f}±{s['return_std']:<4.0f}",
            f"{s['success_rate'] * 100:>8.1f}%",
            f"{s['length_mean']:>8.0f}",
        ]
        if task == "path_following":
            cte = s.get("kpi_cross_track_error_rmse_mean", 0)
            prog = s.get("kpi_progress_pct_mean", 0)
            parts += [f"{cte:>10.3f}", f"{prog:>9.1f}%"]
        elif task == "hover":
            pe = s.get("kpi_position_error_rmse_mean", 0)
            ms = s.get("kpi_max_stable_steps_mean", 0)
            parts += [f"{pe:>10.3f}", f"{ms:>10.0f}"]
        elif task == "trajectory_tracking":
            pe = s.get("kpi_position_error_norm_rmse_mean", 0)
            tp = s.get("kpi_time_progress_mean", 0)
            parts += [f"{pe:>10.3f}", f"{tp * 100:>9.1f}%"]
        elif task == "terrain_following":
            ce = s.get("kpi_clearance_error_rmse_mean", 0)
            prog = s.get("kpi_progress_pct_mean", 0)
            parts += [f"{ce:>10.3f}", f"{prog:>9.1f}%"]

        print(" ".join(parts))

    print()
    for s in summaries:
        bd = s.get("termination_breakdown", {})
        if bd:
            print(f"  [{s['method']}] 终止原因:")
            for reason, count in sorted(bd.items(), key=lambda x: -x[1]):
                pct = count / s["n_episodes"] * 100
                print(f"    {reason:<40} {count:>4} ({pct:5.1f}%)")
    print()


# -----------------------------------------------------------------------
#  主流程
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Residual RL 综合评估")
    parser.add_argument(
        "--task",
        default="path_following",
        choices=task_names(),
    )
    parser.add_argument("--config", default="residual_rl/pf_calm")
    parser.add_argument(
        "--controller",
        default="auto",
        help="基线控制器名称，或 'auto' 根据任务自动选择",
    )
    parser.add_argument(
        "--mode",
        default="additive",
        choices=["additive", "adaptive"],
    )
    parser.add_argument("--residual-model", default=None)
    parser.add_argument("--pure-rl-model", default=None)
    parser.add_argument("--scale", type=float, default=0.3)
    parser.add_argument("--gate-scale", type=float, default=10.0)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        default=None,
        help="输出 JSON 的路径，不指定则自动生成",
    )
    args = parser.parse_args()

    if args.controller == "auto":
        args.controller = get_task(args.task).baseline

    env_cls = get_task(args.task).env_cls
    all_summaries: List[Dict[str, Any]] = []
    all_episodes: Dict[str, List[Dict[str, Any]]] = {}

    # --- 1. PID 基线 ---
    print(f"[1/N] 评估 PID 基线 ({args.controller})...")
    config = Config.from_yaml(args.config)
    env = env_cls(env_config=config)
    ctrl = create_baseline_controller(args.controller)
    pid_results = run_episodes(
        env, args.task, args.episodes, args.seed, controller=ctrl
    )
    env.close()
    pid_summary = build_summary("PID", args.task, args.config, pid_results)
    all_summaries.append(pid_summary)
    all_episodes["pid"] = pid_results

    # --- 2. Residual RL ---
    if args.residual_model:
        mode_label = "AR-PPO" if args.mode == "adaptive" else "Res-PPO"
        print(f"[2/N] 评估 {mode_label} ({args.residual_model})...")
        config = Config.from_yaml(args.config)
        env = env_cls(env_config=config)
        env = wrap_residual_rl(
            env,
            baseline_name=args.controller,
            residual_scale=args.scale,
            augment_obs=True,
            mode=args.mode,
            gate_scale=args.gate_scale,
        )
        model = PPO.load(args.residual_model)
        res_results = run_episodes(
            env, args.task, args.episodes, args.seed, agent=model
        )
        env.close()
        res_summary = build_summary(
            mode_label, args.task, args.config, res_results
        )
        all_summaries.append(res_summary)
        all_episodes["residual"] = res_results

    # --- 3. Pure RL ---
    if args.pure_rl_model:
        print(f"[3/N] 评估 Pure PPO ({args.pure_rl_model})...")
        config = Config.from_yaml(args.config)
        env = env_cls(env_config=config)
        model = PPO.load(args.pure_rl_model)
        pure_results = run_episodes(
            env, args.task, args.episodes, args.seed, agent=model
        )
        env.close()
        pure_summary = build_summary(
            "Pure PPO", args.task, args.config, pure_results
        )
        all_summaries.append(pure_summary)
        all_episodes["pure_rl"] = pure_results

    # --- 打印汇总 ---
    print_summary_table(all_summaries, args.task)

    # --- 保存结果 ---
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output:
        out_dir = Path(args.output)
    else:
        out_dir = RESULT_ROOT / f"eval_{args.task}_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)

    with open(out_dir / "episodes.json", "w") as f:
        json.dump(all_episodes, f, indent=2, ensure_ascii=False)

    print(f"结果已保存至: {out_dir}")


if __name__ == "__main__":
    main()
