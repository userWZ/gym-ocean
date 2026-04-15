"""
运行全局最优路径规划对比实验。

当前对比多组：
1. Baseline-Straight：不看流场，直接朝目标直线盲飞
2. DVL-Reactive：只看当前位置局部流速，做短视侧滑补偿
2. SWE-PINN + A*：使用真实训练好的 TidalPredictor 做前瞻规划
3. Oracle + A*：使用解析真值流场做理论上界规划
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from algorithms.swe_pinn import TidalCurrentGenerator, TidalPredictor, TidalRegionConfig
from algorithms.swe_pinn.planner_astar import TimeExpandedAStar


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = PROJECT_ROOT / "algorithms" / "swe_pinn" / "output" / "checkpoints" / \
    "round5_B_pinn_fixed_timeenc" / "tidal_pinn_final.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "algorithms" / "swe_pinn" / "result" / "planning_round1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SWE-PINN vs Oracle 全局路径规划对比")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="训练好的 PINN 模型路径")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR), help="结果输出目录")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--max_velocity", type=float, default=1.2)
    parser.add_argument("--n_buoys", type=int, default=5)
    parser.add_argument("--auv_speed", type=float, default=1.5, help="AUV 对水标称速度 m/s")
    parser.add_argument("--start_x", type=float, default=2000.0)
    parser.add_argument("--start_y", type=float, default=2000.0)
    parser.add_argument("--goal_x", type=float, default=18000.0)
    parser.add_argument("--goal_y", type=float, default=8000.0)
    parser.add_argument("--grid_resolution", type=float, default=300.0, help="A* 空间分辨率 m")
    parser.add_argument("--time_step_h", type=float, default=0.1, help="A* 时间步长 h")
    parser.add_argument("--start_t_h", type=float, default=2.0, help="任务起始时间 h")
    parser.add_argument("--goal_tolerance", type=float, default=500.0, help="到达判定容差 m")
    parser.add_argument("--allow_wait", action="store_true", help="允许 A* 原地等待以利用未来潮相变化")
    parser.add_argument("--hotel_power", type=float, default=0.2, help="wait 动作在 energy 模式下的能量代理功率")
    parser.add_argument(
        "--energy_speed_levels",
        type=str,
        default="1.0,1.5,2.0",
        help="能量模式下可选的对水速度档位，逗号分隔，单位 m/s",
    )
    parser.add_argument("--max_expansions", type=int, default=50000)
    return parser.parse_args()


def parse_speed_levels(raw: str) -> List[float]:
    levels = [float(part.strip()) for part in raw.split(",") if part.strip()]
    if not levels:
        raise ValueError("energy_speed_levels 不能为空")
    return levels


def make_oracle_flow_fn(generator: TidalCurrentGenerator) -> Callable[[float, float, float], Tuple[float, float]]:
    def flow_fn(x: float, y: float, t_h: float) -> Tuple[float, float]:
        u, v = generator.get_velocity(np.array([x]), np.array([y]), t_h)
        return float(u[0]), float(v[0])

    return flow_fn


def generate_baseline_straight_path(
    start_x: float,
    start_y: float,
    goal_x: float,
    goal_y: float,
    get_flow_fn: Callable[[float, float, float], Tuple[float, float]],
    nominal_speed: float = 1.5,
    start_t_h: float = 0.0,
    goal_tolerance: float = 500.0,
    dt_s: float = 360.0,
) -> Tuple[List[Dict[str, float]], float]:
    """不看流场，始终朝目标做直线盲飞。"""
    path = [{"x": start_x, "y": start_y, "t_h": start_t_h}]
    curr_x, curr_y, curr_t_h = start_x, start_y, start_t_h

    heading = math.atan2(goal_y - start_y, goal_x - start_x)
    u_water = nominal_speed * math.cos(heading)
    v_water = nominal_speed * math.sin(heading)

    total_cost_s = 0.0
    max_steps = int(24 * 3600 / dt_s)
    for _ in range(max_steps):
        if math.hypot(goal_x - curr_x, goal_y - curr_y) < goal_tolerance:
            break
        u_curr, v_curr = get_flow_fn(curr_x, curr_y, curr_t_h)
        curr_x += (u_water + u_curr) * dt_s
        curr_y += (v_water + v_curr) * dt_s
        curr_t_h += dt_s / 3600.0
        total_cost_s += dt_s
        path.append(
            {
                "x": curr_x,
                "y": curr_y,
                "t_h": curr_t_h,
                "u_curr": u_curr,
                "v_curr": v_curr,
                "u_cmd": u_water,
                "v_cmd": v_water,
                "vr": nominal_speed,
                "step_dt_s": dt_s,
                "step_cost": dt_s,
            }
        )

    return path, total_cost_s


def _normalize(vec_x: float, vec_y: float) -> Tuple[float, float]:
    norm = math.hypot(vec_x, vec_y)
    if norm < 1e-8:
        return 1.0, 0.0
    return vec_x / norm, vec_y / norm


def choose_reactive_action(
    goal_dx: float,
    goal_dy: float,
    u_curr: float,
    v_curr: float,
    speed_levels: Sequence[float],
    mode: str,
    n_headings: int = 16,
) -> Tuple[float, float, float]:
    """
    仅基于当前位置局部流速，选择一条短视动作。

    逻辑：
    - 先按 LOS 方向定义局部切向 e_t 与法向 e_n
    - 尝试用对水速度抵消侧向流，减小横漂
    - `time` 模式最大化局部朝目标方向的推进速度
    - `energy` 模式最大化单位能耗对应的推进效率
    """
    e_tx, e_ty = _normalize(goal_dx, goal_dy)
    e_nx, e_ny = -e_ty, e_tx

    c_t = u_curr * e_tx + v_curr * e_ty
    c_n = u_curr * e_nx + v_curr * e_ny

    discrete_headings = np.linspace(0.0, 2.0 * math.pi, n_headings, endpoint=False)
    best_score = -math.inf
    best_action = (0.0, 0.0, float(speed_levels[0]))

    for vr in speed_levels:
        # 用对水速度尽量抵消法向漂移；若局部横流过强则做饱和补偿。
        u_n = -max(-vr, min(vr, c_n))
        u_t_mag = math.sqrt(max(vr ** 2 - u_n ** 2, 0.0))
        desired_u_cmd = u_t_mag * e_tx + u_n * e_nx
        desired_v_cmd = u_t_mag * e_ty + u_n * e_ny
        desired_heading = math.atan2(desired_v_cmd, desired_u_cmd)

        heading_diffs = np.angle(np.exp(1j * (discrete_headings - desired_heading)))
        best_heading = float(discrete_headings[int(np.argmin(np.abs(heading_diffs)))])
        u_cmd = vr * math.cos(best_heading)
        v_cmd = vr * math.sin(best_heading)

        u_ground = u_cmd + u_curr
        v_ground = v_cmd + v_curr
        forward_progress = u_ground * e_tx + v_ground * e_ty
        lateral_residual = abs(u_ground * e_nx + v_ground * e_ny)

        if mode == "time":
            score = forward_progress - 0.05 * lateral_residual
        elif mode == "energy":
            score = forward_progress / max(vr ** 3, 1e-8) - 0.02 * lateral_residual
        else:
            raise ValueError(f"不支持的 reactive 模式: {mode}")

        if score > best_score:
            best_score = score
            best_action = (u_cmd, v_cmd, vr)

    return best_action


def generate_dvl_reactive_path(
    start_x: float,
    start_y: float,
    goal_x: float,
    goal_y: float,
    get_flow_fn: Callable[[float, float, float], Tuple[float, float]],
    speed_levels: Sequence[float],
    mode: str,
    start_t_h: float = 0.0,
    goal_tolerance: float = 500.0,
    dt_s: float = 360.0,
) -> Tuple[List[Dict[str, float]], float]:
    """
    DVL-Reactive 基线：只利用当前位置的局部流速测量做短视补偿。
    """
    path = [{"x": start_x, "y": start_y, "t_h": start_t_h}]
    curr_x, curr_y, curr_t_h = start_x, start_y, start_t_h

    if not speed_levels:
        raise ValueError("DVL-Reactive 需要至少一个 speed level")

    total_cost = 0.0
    max_steps = int(24 * 3600 / dt_s)
    for _ in range(max_steps):
        goal_dx = goal_x - curr_x
        goal_dy = goal_y - curr_y
        dist_to_goal = math.hypot(goal_dx, goal_dy)
        if dist_to_goal < goal_tolerance:
            break

        u_curr, v_curr = get_flow_fn(curr_x, curr_y, curr_t_h)
        u_cmd, v_cmd, vr = choose_reactive_action(
            goal_dx=goal_dx,
            goal_dy=goal_dy,
            u_curr=u_curr,
            v_curr=v_curr,
            speed_levels=speed_levels,
            mode=mode,
        )

        u_ground = u_cmd + u_curr
        v_ground = v_cmd + v_curr
        dx = u_ground * dt_s
        dy = v_ground * dt_s
        dist_step = math.hypot(dx, dy)
        if dist_step <= 1e-8:
            continue

        if dist_to_goal < dist_step:
            ratio = dist_to_goal / dist_step
            dx *= ratio
            dy *= ratio
            step_dt_s = dt_s * ratio
        else:
            step_dt_s = dt_s

        curr_x += dx
        curr_y += dy
        curr_t_h += step_dt_s / 3600.0

        if mode == "time":
            step_cost = step_dt_s
        else:
            step_cost = (vr ** 3) * step_dt_s
        total_cost += step_cost

        path.append(
            {
                "x": curr_x,
                "y": curr_y,
                "t_h": curr_t_h,
                "u_curr": u_curr,
                "v_curr": v_curr,
                "u_cmd": u_cmd,
                "v_cmd": v_cmd,
                "vr": vr,
                "step_dt_s": step_dt_s,
                "step_cost": step_cost,
            }
        )

    return path, total_cost


def plan_with_astar(
    name: str,
    flow_fn: Callable[[float, float, float], Tuple[float, float]],
    bounds_x: Tuple[float, float],
    bounds_y: Tuple[float, float],
    start_point: Tuple[float, float],
    goal_point: Tuple[float, float],
    auv_speed: float,
    start_t_h: float,
    grid_resolution: float,
    time_step_h: float,
    goal_tolerance: float,
    max_expansions: int,
    cost_mode: str = "time",
    speed_levels: Optional[Sequence[float]] = None,
    allow_wait: bool = False,
    hotel_power: float = 0.2,
) -> Tuple[List[Dict[str, float]], float, float]:
    planner = TimeExpandedAStar(
        bounds_x=bounds_x,
        bounds_y=bounds_y,
        get_velocity_func=flow_fn,
        auv_nominal_speed=auv_speed,
        grid_resolution=grid_resolution,
        time_step_h=time_step_h,
        cost_mode=cost_mode,
        speed_levels=speed_levels,
        allow_wait=allow_wait,
        hotel_power=hotel_power,
    )
    t0 = time.time()
    path, cost_s = planner.plan(
        *start_point,
        *goal_point,
        start_t_h=start_t_h,
        goal_tolerance=goal_tolerance,
        max_expansions=max_expansions,
    )
    search_time = time.time() - t0
    if cost_mode == "time":
        cost_text = f"{cost_s / 3600.0:.2f}h"
    else:
        cost_text = f"{cost_s:.1f} energy-proxy"
    print(f"{name} 搜索耗时: {search_time:.2f}s, 规划代价: {cost_text}")
    return path, cost_s, search_time


def replay_path_in_true_flow(
    planned_path: List[Dict[str, float]],
    oracle_flow_fn: Callable[[float, float, float], Tuple[float, float]],
    auv_speed: float,
) -> Tuple[List[Dict[str, float]], float]:
    """
    将规划路径还原为开环控制指令，并在真实流场中重放。

    说明：
    - 规划器每一步隐含选择了一个对水速度方向
    - 这里从相邻节点反推出该对水速度，再放回真实流场里积分
    """
    if len(planned_path) < 2:
        return planned_path, 0.0

    replay = [{"x": planned_path[0]["x"], "y": planned_path[0]["y"], "t_h": planned_path[0]["t_h"]}]
    total_cost_s = 0.0

    for curr_plan, next_plan in zip(planned_path[:-1], planned_path[1:]):
        dt_s = (next_plan["t_h"] - curr_plan["t_h"]) * 3600.0
        if dt_s <= 0.0:
            continue

        u_cmd = next_plan.get("u_cmd")
        v_cmd = next_plan.get("v_cmd")
        vr = next_plan.get("vr")
        if u_cmd is None or v_cmd is None:
            u_cmd = (next_plan["x"] - curr_plan["x"]) / dt_s - curr_plan["u_curr"]
            v_cmd = (next_plan["y"] - curr_plan["y"]) / dt_s - curr_plan["v_curr"]
            cmd_norm = math.hypot(u_cmd, v_cmd)
            if cmd_norm > 1e-8:
                scale = auv_speed / cmd_norm
                u_cmd *= scale
                v_cmd *= scale
                vr = auv_speed
        elif vr is None:
            vr = math.hypot(u_cmd, v_cmd)

        curr_real = replay[-1]
        u_true, v_true = oracle_flow_fn(curr_real["x"], curr_real["y"], curr_real["t_h"])
        next_x = curr_real["x"] + (u_cmd + u_true) * dt_s
        next_y = curr_real["y"] + (v_cmd + v_true) * dt_s
        next_t = curr_real["t_h"] + dt_s / 3600.0
        replay.append(
            {
                "x": next_x,
                "y": next_y,
                "t_h": next_t,
                "u_curr": u_true,
                "v_curr": v_true,
                "u_cmd": u_cmd,
                "v_cmd": v_cmd,
                "vr": vr,
                "step_dt_s": dt_s,
                "step_cost": next_plan.get("step_cost"),
            }
        )
        total_cost_s += dt_s

    return replay, total_cost_s


def compute_path_length_km(path: List[Dict[str, float]]) -> float:
    path_len_m = 0.0
    for curr, nxt in zip(path[:-1], path[1:]):
        path_len_m += math.hypot(nxt["x"] - curr["x"], nxt["y"] - curr["y"])
    return path_len_m / 1000.0


def compute_travel_time_h(path: List[Dict[str, float]]) -> float:
    if len(path) < 2:
        return 0.0
    return path[-1]["t_h"] - path[0]["t_h"]


def compute_energy_proxy(path: List[Dict[str, float]], fallback_speed: Optional[float] = None) -> float:
    total_energy = 0.0
    for curr, nxt in zip(path[:-1], path[1:]):
        dt_s = nxt.get("step_dt_s")
        if dt_s is None:
            dt_s = (nxt["t_h"] - curr["t_h"]) * 3600.0
        vr = nxt.get("vr")
        if vr is None:
            vr = fallback_speed
        if vr is None:
            u_cmd = nxt.get("u_cmd")
            v_cmd = nxt.get("v_cmd")
            if u_cmd is not None and v_cmd is not None:
                vr = math.hypot(u_cmd, v_cmd)
        if vr is None:
            raise ValueError("路径中缺少速度信息，无法计算 energy proxy")
        total_energy += (vr ** 3) * dt_s
    return total_energy


def summarize_path(
    name: str,
    path: List[Dict[str, float]],
    goal_point: Tuple[float, float],
    planner_cost: float,
    cost_mode: str,
    search_time_s: Optional[float] = None,
    fallback_speed: Optional[float] = None,
) -> Dict[str, float]:
    if not path:
        return {
            "name": name,
            "cost_mode": cost_mode,
            "planner_cost": math.inf,
            "travel_time_h": math.inf,
            "energy_proxy": math.inf,
            "path_len_km": math.inf,
            "goal_error_m": math.inf,
            "search_time_s": math.inf if search_time_s is None else search_time_s,
        }

    goal_error = math.hypot(goal_point[0] - path[-1]["x"], goal_point[1] - path[-1]["y"])
    travel_time_h = compute_travel_time_h(path)
    return {
        "name": name,
        "cost_mode": cost_mode,
        "planner_cost": planner_cost,
        "travel_time_h": travel_time_h,
        "energy_proxy": compute_energy_proxy(path, fallback_speed=fallback_speed),
        "path_len_km": compute_path_length_km(path),
        "goal_error_m": goal_error,
        "search_time_s": 0.0 if search_time_s is None else search_time_s,
    }


def format_planner_cost(row: Dict[str, float]) -> str:
    if row["cost_mode"] == "time":
        return f"{row['planner_cost'] / 3600.0:.2f}h"
    return f"{row['planner_cost']:.1f}"


def plot_comparison(
    generator: TidalCurrentGenerator,
    region: TidalRegionConfig,
    plotted_paths: List[Tuple[List[Dict[str, float]], str, str, str]],
    start_point: Tuple[float, float],
    goal_point: Tuple[float, float],
    output_path: Path,
    time_offset_h: float,
) -> None:
    xs = np.linspace(region.x_min, region.x_max, 40)
    ys = np.linspace(region.y_min, region.y_max, 20)
    x_grid, y_grid = np.meshgrid(xs, ys)
    u_grid, v_grid = generator.get_velocity(x_grid.ravel(), y_grid.ravel(), time_offset_h)
    u_grid = u_grid.reshape(y_grid.shape)
    v_grid = v_grid.reshape(y_grid.shape)
    speed = np.hypot(u_grid, v_grid)

    plt.figure(figsize=(12, 6))
    plt.pcolormesh(x_grid / 1000.0, y_grid / 1000.0, speed, shading="auto", cmap="Blues", alpha=0.65)
    plt.colorbar(label="Current Speed (m/s)")
    plt.quiver(
        x_grid[::2, ::2] / 1000.0,
        y_grid[::2, ::2] / 1000.0,
        u_grid[::2, ::2],
        v_grid[::2, ::2],
        color="black",
        alpha=0.35,
    )

    for path, label, color, style in plotted_paths:
        if not path:
            continue
        px = [p["x"] / 1000.0 for p in path]
        py = [p["y"] / 1000.0 for p in path]
        plt.plot(px, py, linestyle=style, color=color, linewidth=2.5, label=label)

    start_x = start_point[0] / 1000.0
    start_y = start_point[1] / 1000.0
    goal_x = goal_point[0] / 1000.0
    goal_y = goal_point[1] / 1000.0
    plt.plot(start_x, start_y, "g*", markersize=15, label="Start")
    plt.plot(goal_x, goal_y, "rX", markersize=15, label="Goal")

    plt.title(f"Planning Comparison (flow snapshot at t={time_offset_h:.1f}h)")
    plt.xlabel("X (km)")
    plt.ylabel("Y (km)")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close()


def save_summary_table(
    rows: List[Dict[str, float]],
    output_path: Path,
) -> None:
    lines = [
        "method,cost_mode,planner_cost,travel_time_h,energy_proxy,path_len_km,goal_error_m,search_time_s"
    ]
    for row in rows:
        lines.append(
            f"{row['name']},{row['cost_mode']},{row['planner_cost']:.4f},{row['travel_time_h']:.4f},"
            f"{row['energy_proxy']:.4f},{row['path_len_km']:.4f},{row['goal_error_m']:.2f},"
            f"{row['search_time_s']:.4f}"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    energy_speed_levels = parse_speed_levels(args.energy_speed_levels)
    reactive_time_speed_levels = [args.auv_speed]

    config = TidalRegionConfig.make_strait_scenario(
        max_velocity=args.max_velocity,
        n_buoys=args.n_buoys,
        seed=42,
    )
    generator = TidalCurrentGenerator(config, spatial_variation=True, seed=42)
    oracle_flow_fn = make_oracle_flow_fn(generator)

    if not Path(args.model).exists():
        raise FileNotFoundError(f"模型不存在: {args.model}")
    predictor = TidalPredictor.load(args.model, device=args.device)

    start_point = (args.start_x, args.start_y)
    goal_point = (args.goal_x, args.goal_y)

    print("-" * 60)
    print("运行 Baseline-Straight")
    baseline_path, baseline_cost_s = generate_baseline_straight_path(
        *start_point,
        *goal_point,
        oracle_flow_fn,
        nominal_speed=args.auv_speed,
        start_t_h=args.start_t_h,
    )
    print(f"Baseline-Straight 用时: {baseline_cost_s / 3600.0:.2f} h")

    print("-" * 60)
    print("运行 DVL-Reactive [time]")
    dvl_time_path, dvl_time_cost = generate_dvl_reactive_path(
        *start_point,
        *goal_point,
        oracle_flow_fn,
        speed_levels=reactive_time_speed_levels,
        mode="time",
        start_t_h=args.start_t_h,
        goal_tolerance=args.goal_tolerance,
        dt_s=args.time_step_h * 3600.0,
    )
    print(f"DVL-Reactive [time] 用时: {compute_travel_time_h(dvl_time_path):.2f} h")

    print("-" * 60)
    print("运行 DVL-Reactive [energy]")
    dvl_energy_path, dvl_energy_cost = generate_dvl_reactive_path(
        *start_point,
        *goal_point,
        oracle_flow_fn,
        speed_levels=energy_speed_levels,
        mode="energy",
        start_t_h=args.start_t_h,
        goal_tolerance=args.goal_tolerance,
        dt_s=args.time_step_h * 3600.0,
    )
    print(
        "DVL-Reactive [energy] 用时: "
        f"{compute_travel_time_h(dvl_energy_path):.2f} h, energy={compute_energy_proxy(dvl_energy_path):.1f}"
    )

    print("-" * 60)
    print("运行 Oracle + A* [time]")
    oracle_time_path, oracle_time_cost, oracle_time_search = plan_with_astar(
        "Oracle + A* [time]",
        oracle_flow_fn,
        bounds_x=(config.x_min, config.x_max),
        bounds_y=(config.y_min, config.y_max),
        start_point=start_point,
        goal_point=goal_point,
        auv_speed=args.auv_speed,
        start_t_h=args.start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="time",
        allow_wait=False,
        hotel_power=args.hotel_power,
    )

    print("-" * 60)
    print("运行 SWE-PINN + A* [time]")
    pinn_time_path, pinn_time_cost, pinn_time_search = plan_with_astar(
        "SWE-PINN + A* [time]",
        predictor.predict_velocity,
        bounds_x=(config.x_min, config.x_max),
        bounds_y=(config.y_min, config.y_max),
        start_point=start_point,
        goal_point=goal_point,
        auv_speed=args.auv_speed,
        start_t_h=args.start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="time",
        allow_wait=args.allow_wait,
        hotel_power=args.hotel_power,
    )

    pinn_time_replay_path, pinn_time_replay_cost = replay_path_in_true_flow(
        pinn_time_path,
        oracle_flow_fn,
        auv_speed=args.auv_speed,
    )

    print("-" * 60)
    print("运行 Oracle + A* [energy]")
    oracle_energy_path, oracle_energy_cost, oracle_energy_search = plan_with_astar(
        "Oracle + A* [energy]",
        oracle_flow_fn,
        bounds_x=(config.x_min, config.x_max),
        bounds_y=(config.y_min, config.y_max),
        start_point=start_point,
        goal_point=goal_point,
        auv_speed=args.auv_speed,
        start_t_h=args.start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="energy",
        speed_levels=energy_speed_levels,
        allow_wait=False,
        hotel_power=args.hotel_power,
    )

    print("-" * 60)
    print("运行 SWE-PINN + A* [energy]")
    pinn_energy_path, pinn_energy_cost, pinn_energy_search = plan_with_astar(
        "SWE-PINN + A* [energy]",
        predictor.predict_velocity,
        bounds_x=(config.x_min, config.x_max),
        bounds_y=(config.y_min, config.y_max),
        start_point=start_point,
        goal_point=goal_point,
        auv_speed=args.auv_speed,
        start_t_h=args.start_t_h,
        grid_resolution=args.grid_resolution,
        time_step_h=args.time_step_h,
        goal_tolerance=args.goal_tolerance,
        max_expansions=args.max_expansions,
        cost_mode="energy",
        speed_levels=energy_speed_levels,
        allow_wait=False,
        hotel_power=args.hotel_power,
    )

    pinn_energy_replay_path, pinn_energy_replay_cost = replay_path_in_true_flow(
        pinn_energy_path,
        oracle_flow_fn,
        auv_speed=args.auv_speed,
    )

    summary_rows = [
        summarize_path(
            "Baseline-Straight",
            baseline_path,
            goal_point,
            planner_cost=baseline_cost_s,
            cost_mode="time",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "DVL-Reactive",
            dvl_time_path,
            goal_point,
            planner_cost=dvl_time_cost,
            cost_mode="time",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "Oracle + A*",
            oracle_time_path,
            goal_point,
            planner_cost=oracle_time_cost,
            cost_mode="time",
            search_time_s=oracle_time_search,
        ),
        summarize_path(
            "SWE-PINN + A* (plan)",
            pinn_time_path,
            goal_point,
            planner_cost=pinn_time_cost,
            cost_mode="time",
            search_time_s=pinn_time_search,
        ),
        summarize_path(
            "SWE-PINN + A* (replay)",
            pinn_time_replay_path,
            goal_point,
            planner_cost=pinn_time_replay_cost,
            cost_mode="time",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "Baseline-Straight",
            baseline_path,
            goal_point,
            planner_cost=(args.auv_speed ** 3) * baseline_cost_s,
            cost_mode="energy",
            fallback_speed=args.auv_speed,
        ),
        summarize_path(
            "DVL-Reactive",
            dvl_energy_path,
            goal_point,
            planner_cost=dvl_energy_cost,
            cost_mode="energy",
        ),
        summarize_path(
            "Oracle + A*",
            oracle_energy_path,
            goal_point,
            planner_cost=oracle_energy_cost,
            cost_mode="energy",
            search_time_s=oracle_energy_search,
        ),
        summarize_path(
            "SWE-PINN + A* (plan)",
            pinn_energy_path,
            goal_point,
            planner_cost=pinn_energy_cost,
            cost_mode="energy",
            search_time_s=pinn_energy_search,
        ),
        summarize_path(
            "SWE-PINN + A* (replay)",
            pinn_energy_replay_path,
            goal_point,
            planner_cost=compute_energy_proxy(pinn_energy_replay_path, fallback_speed=args.auv_speed),
            cost_mode="energy",
            fallback_speed=args.auv_speed,
        ),
    ]

    print("\n规划摘要")
    print("-" * 60)
    for row in summary_rows:
        print(
            f"{row['name']:<22} mode={row['cost_mode']:<6} planner_cost={format_planner_cost(row):>10}  "
            f"time={row['travel_time_h']:.2f}h  energy={row['energy_proxy']:.1f}  "
            f"path={row['path_len_km']:.2f}km  goal_err={row['goal_error_m']:.1f}m"
        )

    baseline_time = next(row for row in summary_rows if row["name"] == "Baseline-Straight" and row["cost_mode"] == "time")
    pinn_time = next(row for row in summary_rows if row["name"] == "SWE-PINN + A* (plan)" and row["cost_mode"] == "time")
    baseline_energy = next(row for row in summary_rows if row["name"] == "Baseline-Straight" and row["cost_mode"] == "energy")
    pinn_energy = next(row for row in summary_rows if row["name"] == "SWE-PINN + A* (plan)" and row["cost_mode"] == "energy")

    if math.isfinite(baseline_time["travel_time_h"]) and math.isfinite(pinn_time["travel_time_h"]):
        time_gain = (
            (baseline_time["travel_time_h"] - pinn_time["travel_time_h"]) / baseline_time["travel_time_h"] * 100.0
        )
        print(f"\nSWE-PINN + A* 相对直线盲飞的规划时间收益: {time_gain:.1f}%")
    if math.isfinite(baseline_energy["energy_proxy"]) and math.isfinite(pinn_energy["energy_proxy"]):
        energy_gain = (
            (baseline_energy["energy_proxy"] - pinn_energy["energy_proxy"]) / baseline_energy["energy_proxy"] * 100.0
        )
        print(f"SWE-PINN + A* 相对直线盲飞的规划能量收益: {energy_gain:.1f}%")

    plot_comparison(
        generator=generator,
        region=config,
        plotted_paths=[
            (baseline_path, "Baseline-Straight", "gray", "--"),
            (dvl_time_path, "DVL-Reactive [time]", "royalblue", ":"),
            (pinn_time_path, "SWE-PINN + A* [time]", "red", "-"),
            (oracle_time_path, "Oracle + A* [time]", "green", "-."),
        ],
        start_point=start_point,
        goal_point=goal_point,
        output_path=output_dir / "planning_time_comparison.png",
        time_offset_h=args.start_t_h,
    )
    plot_comparison(
        generator=generator,
        region=config,
        plotted_paths=[
            (baseline_path, "Baseline-Straight", "gray", "--"),
            (dvl_energy_path, "DVL-Reactive [energy]", "royalblue", ":"),
            (pinn_energy_path, "SWE-PINN + A* [energy]", "darkorange", "-"),
            (oracle_energy_path, "Oracle + A* [energy]", "purple", "-."),
        ],
        start_point=start_point,
        goal_point=goal_point,
        output_path=output_dir / "planning_energy_comparison.png",
        time_offset_h=args.start_t_h,
    )
    save_summary_table(summary_rows, output_dir / "planning_summary.csv")
    print(f"\n结果已保存到: {output_dir}")


if __name__ == "__main__":
    main()
