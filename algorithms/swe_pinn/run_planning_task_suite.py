"""
批量运行多任务规划对比，并输出逐任务与聚合统计表。

该脚本用于回答：
1. 哪些任务配置能真正拉开 DVL-Reactive 与前瞻 A*
2. 哪些任务不适合作为论文主表
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from algorithms.swe_pinn import TidalCurrentGenerator, TidalPredictor, TidalRegionConfig
from algorithms.swe_pinn.run_optimal_planning_comparison import (
    DEFAULT_MODEL,
    compute_energy_proxy,
    compute_travel_time_h,
    generate_baseline_straight_path,
    generate_dvl_reactive_path,
    make_oracle_flow_fn,
    parse_speed_levels,
    plan_with_astar,
    replay_path_in_true_flow,
    summarize_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "algorithms" / "swe_pinn" / "result" / "planning_task_suite_round1"


@dataclass(frozen=True)
class PlanningTask:
    name: str
    start_x: float
    start_y: float
    goal_x: float
    goal_y: float

    @property
    def start_point(self):
        return (self.start_x, self.start_y)

    @property
    def goal_point(self):
        return (self.goal_x, self.goal_y)


DEFAULT_TASKS = {
    "diagonal": PlanningTask("diagonal", 2000.0, 2000.0, 18000.0, 8000.0),
    "centerline": PlanningTask("centerline", 2000.0, 5000.0, 18000.0, 5000.0),
    "south_lane": PlanningTask("south_lane", 2000.0, 2000.0, 18000.0, 2000.0),
    "north_lane": PlanningTask("north_lane", 2000.0, 8000.0, 18000.0, 8000.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SWE-PINN 多任务规划统计")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_velocity", type=float, default=1.2)
    parser.add_argument("--n_buoys", type=int, default=5)
    parser.add_argument("--auv_speed", type=float, default=1.5)
    parser.add_argument("--grid_resolution", type=float, default=500.0)
    parser.add_argument("--time_step_h", type=float, default=0.2)
    parser.add_argument("--goal_tolerance", type=float, default=500.0)
    parser.add_argument("--max_expansions", type=int, default=12000)
    parser.add_argument("--tasks", type=str, default="diagonal,centerline")
    parser.add_argument("--phases", type=str, default="0,3,6,9")
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--energy_speed_levels", type=str, default="1.0,1.5,2.0")
    return parser.parse_args()


def parse_tasks(raw: str) -> List[PlanningTask]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    if not names:
        raise ValueError("tasks 不能为空")
    tasks = []
    for name in names:
        if name not in DEFAULT_TASKS:
            raise ValueError(f"未知任务名: {name}")
        tasks.append(DEFAULT_TASKS[name])
    return tasks


def parse_phases(raw: str) -> List[float]:
    phases = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not phases:
        raise ValueError("phases 不能为空")
    return phases


def parse_seeds(raw: str) -> List[int]:
    seeds = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not seeds:
        raise ValueError("seeds 不能为空")
    return seeds


def save_csv(rows: List[Dict[str, float]], headers: Sequence[str], output_path: Path) -> None:
    lines = [",".join(headers)]
    for row in rows:
        cells = []
        for header in headers:
            value = row[header]
            if isinstance(value, float):
                if math.isfinite(value):
                    cells.append(f"{value:.4f}")
                else:
                    cells.append("inf")
            else:
                cells.append(str(value))
        lines.append(",".join(cells))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def aggregate_suite_rows(rows: Iterable[Dict[str, float]]) -> List[Dict[str, float]]:
    grouped: Dict[tuple, List[Dict[str, float]]] = {}
    for row in rows:
        key = (row["task_name"], row["method"], row["cost_mode"])
        grouped.setdefault(key, []).append(row)

    aggregates = []
    for (task_name, method, cost_mode), items in sorted(grouped.items()):
        success_items = [item for item in items if item["success"] >= 0.5]
        n = len(items)
        success_rate = len(success_items) / n
        if success_items:
            mean_time = sum(item["travel_time_h"] for item in success_items) / len(success_items)
            mean_energy = sum(item["energy_proxy"] for item in success_items) / len(success_items)
            mean_goal_error = sum(item["goal_error_m"] for item in success_items) / len(success_items)
        else:
            mean_time = math.inf
            mean_energy = math.inf
            mean_goal_error = math.inf

        aggregates.append(
            {
                "task_name": task_name,
                "method": method,
                "cost_mode": cost_mode,
                "n_cases": float(n),
                "success_rate": success_rate,
                "mean_travel_time_h": mean_time,
                "mean_energy_proxy": mean_energy,
                "mean_goal_error_m": mean_goal_error,
            }
        )
    return aggregates


def build_case_rows(
    task: PlanningTask,
    start_t_h: float,
    generator_seed: int,
    output_rows: List[Dict[str, float]],
    args: argparse.Namespace,
    generator: TidalCurrentGenerator,
    predictor: TidalPredictor,
    energy_speed_levels: Sequence[float],
) -> None:
    oracle_flow_fn = make_oracle_flow_fn(generator)
    bounds_x = (generator.config.x_min, generator.config.x_max)
    bounds_y = (generator.config.y_min, generator.config.y_max)

    baseline_path, baseline_cost_s = generate_baseline_straight_path(
        *task.start_point,
        *task.goal_point,
        oracle_flow_fn,
        nominal_speed=args.auv_speed,
        start_t_h=start_t_h,
        goal_tolerance=args.goal_tolerance,
        dt_s=args.time_step_h * 3600.0,
    )
    dvl_time_path, dvl_time_cost = generate_dvl_reactive_path(
        *task.start_point,
        *task.goal_point,
        oracle_flow_fn,
        speed_levels=[args.auv_speed],
        mode="time",
        start_t_h=start_t_h,
        goal_tolerance=args.goal_tolerance,
        dt_s=args.time_step_h * 3600.0,
    )
    dvl_energy_path, dvl_energy_cost = generate_dvl_reactive_path(
        *task.start_point,
        *task.goal_point,
        oracle_flow_fn,
        speed_levels=energy_speed_levels,
        mode="energy",
        start_t_h=start_t_h,
        goal_tolerance=args.goal_tolerance,
        dt_s=args.time_step_h * 3600.0,
    )
    oracle_time_path, oracle_time_cost, _ = plan_with_astar(
        "Oracle + A* [time]",
        oracle_flow_fn,
        bounds_x=bounds_x,
        bounds_y=bounds_y,
        start_point=task.start_point,
        goal_point=task.goal_point,
        auv_speed=args.auv_speed,
        start_t_h=start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="time",
        allow_wait=False,
    )
    pinn_time_path, pinn_time_cost, _ = plan_with_astar(
        "SWE-PINN + A* [time]",
        predictor.predict_velocity,
        bounds_x=bounds_x,
        bounds_y=bounds_y,
        start_point=task.start_point,
        goal_point=task.goal_point,
        auv_speed=args.auv_speed,
        start_t_h=start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="time",
        allow_wait=False,
    )
    oracle_energy_path, oracle_energy_cost, _ = plan_with_astar(
        "Oracle + A* [energy]",
        oracle_flow_fn,
        bounds_x=bounds_x,
        bounds_y=bounds_y,
        start_point=task.start_point,
        goal_point=task.goal_point,
        auv_speed=args.auv_speed,
        start_t_h=start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="energy",
        speed_levels=energy_speed_levels,
        allow_wait=False,
    )
    pinn_energy_path, pinn_energy_cost, _ = plan_with_astar(
        "SWE-PINN + A* [energy]",
        predictor.predict_velocity,
        bounds_x=bounds_x,
        bounds_y=bounds_y,
        start_point=task.start_point,
        goal_point=task.goal_point,
        auv_speed=args.auv_speed,
        start_t_h=start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="energy",
        speed_levels=energy_speed_levels,
        allow_wait=False,
    )
    pinn_time_replay_path, pinn_time_replay_cost = replay_path_in_true_flow(
        pinn_time_path,
        oracle_flow_fn,
        auv_speed=args.auv_speed,
    )
    pinn_energy_replay_path, _ = replay_path_in_true_flow(
        pinn_energy_path,
        oracle_flow_fn,
        auv_speed=args.auv_speed,
    )

    case_rows = [
        summarize_path(
            "Baseline-Straight",
            baseline_path,
            task.goal_point,
            planner_cost=baseline_cost_s,
            cost_mode="time",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "DVL-Reactive",
            dvl_time_path,
            task.goal_point,
            planner_cost=dvl_time_cost,
            cost_mode="time",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "Oracle + A*",
            oracle_time_path,
            task.goal_point,
            planner_cost=oracle_time_cost,
            cost_mode="time",
        ),
        summarize_path(
            "SWE-PINN + A*",
            pinn_time_path,
            task.goal_point,
            planner_cost=pinn_time_cost,
            cost_mode="time",
        ),
        summarize_path(
            "SWE-PINN + A* (replay)",
            pinn_time_replay_path,
            task.goal_point,
            planner_cost=pinn_time_replay_cost,
            cost_mode="time",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "Baseline-Straight",
            baseline_path,
            task.goal_point,
            planner_cost=(args.auv_speed ** 3) * compute_travel_time_h(baseline_path) * 3600.0,
            cost_mode="energy",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "DVL-Reactive",
            dvl_energy_path,
            task.goal_point,
            planner_cost=dvl_energy_cost,
            cost_mode="energy",
        ),
        summarize_path(
            "Oracle + A*",
            oracle_energy_path,
            task.goal_point,
            planner_cost=oracle_energy_cost,
            cost_mode="energy",
        ),
        summarize_path(
            "SWE-PINN + A*",
            pinn_energy_path,
            task.goal_point,
            planner_cost=pinn_energy_cost,
            cost_mode="energy",
        ),
        summarize_path(
            "SWE-PINN + A* (replay)",
            pinn_energy_replay_path,
            task.goal_point,
            planner_cost=compute_energy_proxy(pinn_energy_replay_path, fallback_speed=args.auv_speed),
            cost_mode="energy",
            fallback_speed=args.auv_speed,
        ),
    ]

    for row in case_rows:
        output_rows.append(
            {
                "task_name": task.name,
                "generator_seed": float(generator_seed),
                "start_t_h": start_t_h,
                "method": row["name"],
                "cost_mode": row["cost_mode"],
                "planner_cost": row["planner_cost"],
                "travel_time_h": row["travel_time_h"],
                "energy_proxy": row["energy_proxy"],
                "goal_error_m": row["goal_error_m"],
                "success": float(
                    math.isfinite(row["goal_error_m"]) and row["goal_error_m"] <= args.goal_tolerance
                ),
            }
        )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tasks = parse_tasks(args.tasks)
    phases = parse_phases(args.phases)
    seeds = parse_seeds(args.seeds)
    energy_speed_levels = parse_speed_levels(args.energy_speed_levels)

    if len(seeds) > 1:
        print(
            "警告: 当前脚本只加载单个 SWE-PINN checkpoint。"
            "若 generator_seed 改变但模型未对应重训，"
            "则 SWE-PINN 行只能用于错配敏感性排查，不应直接当作正式多 seed 主表。"
        )

    if not Path(args.model).exists():
        raise FileNotFoundError(f"模型不存在: {args.model}")
    predictor = TidalPredictor.load(args.model, device=args.device)

    detailed_rows: List[Dict[str, float]] = []
    for seed in seeds:
        config = TidalRegionConfig.make_strait_scenario(
            max_velocity=args.max_velocity,
            n_buoys=args.n_buoys,
            seed=seed,
        )
        generator = TidalCurrentGenerator(config, spatial_variation=True, seed=seed)
        for task in tasks:
            for phase in phases:
                print("=" * 80)
                print(f"seed={seed} 任务 {task.name} @ start_t_h={phase:.1f}")
                build_case_rows(
                    task=task,
                    start_t_h=phase,
                    generator_seed=seed,
                    output_rows=detailed_rows,
                    args=args,
                    generator=generator,
                    predictor=predictor,
                    energy_speed_levels=energy_speed_levels,
                )

    summary_rows = aggregate_suite_rows(detailed_rows)

    save_csv(
        detailed_rows,
        headers=[
            "task_name",
            "generator_seed",
            "start_t_h",
            "method",
            "cost_mode",
            "planner_cost",
            "travel_time_h",
            "energy_proxy",
            "goal_error_m",
            "success",
        ],
        output_path=output_dir / "planning_task_suite_detailed.csv",
    )
    save_csv(
        summary_rows,
        headers=[
            "task_name",
            "method",
            "cost_mode",
            "n_cases",
            "success_rate",
            "mean_travel_time_h",
            "mean_energy_proxy",
            "mean_goal_error_m",
        ],
        output_path=output_dir / "planning_task_suite_summary.csv",
    )

    print("\n聚合摘要")
    for row in summary_rows:
        print(
            f"{row['task_name']:<12} {row['method']:<16} {row['cost_mode']:<6} "
            f"success={row['success_rate']:.2f}  time={row['mean_travel_time_h']:.2f}h  "
            f"energy={row['mean_energy_proxy']:.1f}  goal_err={row['mean_goal_error_m']:.1f}m"
        )
    print(f"\n结果已保存到: {output_dir}")


if __name__ == "__main__":
    main()
