"""
Time-Expanded A* 规划器 (用于时变潮流场全局最优路径规划)

此模块利用流体力学（PINN 或真实流场）对未来的连续时空预测，
在 (x, y, t) 的三维状态空间搜索全局能量最低（或时间最短）的宏观路径。

它将原本 "AUV - 源自试错的 RL 探索"
转变为 "AUV - 源自环境模型的白盒全局最优控制"。
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np


@dataclass
class Node:
    x: float          # 空间位置 X (m)
    y: float          # 空间位置 Y (m)
    t: float          # 到达时间 t (hour)
    g: float          # 累积 Cost (例如累积能耗)
    h: float          # 启发 Cost (至终点的预估剩余 Cost)
    u_cmd: Optional[float] = None
    v_cmd: Optional[float] = None
    vr: Optional[float] = None
    step_dt_s: Optional[float] = None
    step_cost: Optional[float] = None
    parent: Optional[Node] = None

    def __lt__(self, other: Node) -> bool:
        return (self.g + self.h) < (other.g + other.h)

    def __hash__(self):
        # 离散化 hash 用于 open/close set 去重
        # 注意: (x, y, t) 空间非常大，我们需要基于网格的近似 hash 来限制搜索规模
        grid_res = 100.0  # 空间分辨率 100m
        time_res = 0.1    # 时间分辨率 0.1 hour
        return hash((
            round(self.x / grid_res),
            round(self.y / grid_res),
            round(self.t / time_res)
        ))

    def __eq__(self, other):
        return self.__hash__() == other.__hash__()


class TimeExpandedAStar:
    """
    时变流场全局 A* 规划器
    """

    def __init__(
        self,
        bounds_x: Tuple[float, float],
        bounds_y: Tuple[float, float],
        get_velocity_func: Callable[[float, float, float], Tuple[float, float]],
        auv_nominal_speed: float = 1.5,
        grid_resolution: float = 200.0,
        time_step_h: float = 0.1,  # 每步探索的时间步长 (hour)
        cost_mode: Literal["time", "energy"] = "time",
        speed_levels: Optional[Sequence[float]] = None,
        optimistic_current_assist: float = 1.5,
        allow_wait: bool = False,
        hotel_power: float = 0.2,
    ):
        """
        Args:
            bounds_x: (x_min, x_max) 规划边界
            bounds_y: (y_min, y_max)
            get_velocity_func: 函数签名 (x, y, t_hour) -> (u, v)，返回流速
            auv_nominal_speed: AUV 对水速度 (m/s)
            grid_resolution: A* 扩展的空间分辨率 (m)
            time_step_h: 每个动作扩展所用的时间跨度 (hour)
            cost_mode: 边代价模式，`time` 表示最短时间，`energy` 表示推进能量代理最小
            speed_levels: 可选多档对水速度 (m/s)。若为空，则退化为单一标称速度
            optimistic_current_assist: 启发函数中假设可获得的最大顺流增益 (m/s)
            allow_wait: 是否允许原地等待一个时间步，用于利用未来潮相变化
            hotel_power: 等待时的能量代理功率，仅在 `energy` 模式下使用
        """
        self.bounds_x = bounds_x
        self.bounds_y = bounds_y
        self.get_velocity_func = get_velocity_func
        self.auv_nominal_speed = auv_nominal_speed
        self.grid_resolution = grid_resolution
        self.time_step_h = time_step_h
        self.cost_mode = cost_mode
        self.optimistic_current_assist = optimistic_current_assist
        self.allow_wait = allow_wait
        self.hotel_power = float(hotel_power)

        if self.cost_mode not in {"time", "energy"}:
            raise ValueError(f"不支持的 cost_mode: {self.cost_mode}")

        if speed_levels is None:
            self.speed_levels = (float(self.auv_nominal_speed),)
        else:
            unique_levels = sorted({float(v) for v in speed_levels})
            if not unique_levels or any(v <= 0.0 for v in unique_levels):
                raise ValueError("speed_levels 必须为正数列表")
            self.speed_levels = tuple(unique_levels)

        self.min_command_speed = min(self.speed_levels)
        self.max_command_speed = max(self.speed_levels)
        
        # 动作空间 (航向角)，均匀采样
        self.n_headings = 16
        self.actions = np.linspace(0, 2 * math.pi, self.n_headings, endpoint=False)

    def is_valid(self, x: float, y: float) -> bool:
        return (self.bounds_x[0] <= x <= self.bounds_x[1] and
                self.bounds_y[0] <= y <= self.bounds_y[1])

    def heuristic(self, x: float, y: float, goal_x: float, goal_y: float) -> float:
        """启发函数：基于最乐观顺流增益构造时间/能量下界。"""
        dist = math.hypot(goal_x - x, goal_y - y)
        max_speed = self.max_command_speed + self.optimistic_current_assist
        min_time_s = dist / max_speed

        if self.cost_mode == "time":
            return min_time_s

        return (self.min_command_speed ** 3) * min_time_s

    def _edge_cost(self, step_dt_s: float, vr: float) -> float:
        if self.cost_mode == "time":
            return step_dt_s
        return (vr ** 3) * step_dt_s

    def _wait_cost(self, step_dt_s: float) -> float:
        if self.cost_mode == "time":
            return step_dt_s
        return self.hotel_power * step_dt_s

    def _state_key(self, x: float, y: float, t_h: float) -> Tuple[int, int, int]:
        return (
            round(x / self.grid_resolution),
            round(y / self.grid_resolution),
            round(t_h / self.time_step_h),
        )

    def _format_cost(self, cost: float) -> str:
        if self.cost_mode == "time":
            return f"{cost / 3600.0:.2f} h"
        return f"{cost:.1f} energy-proxy"

    def plan(
        self,
        start_x: float,
        start_y: float,
        goal_x: float,
        goal_y: float,
        start_t_h: float = 0.0,
        goal_tolerance: float = 500.0,
        max_expansions: int = 50000,
    ) -> Tuple[List[Dict[str, float]], float]:
        """
        搜索全局最优路径

        Returns:
            waypoints: 包含被选中节点的字典列表 [{'x', 'y', 't', 'u', 'v'}]
            total_cost: 总代价 (s)
        """
        print(f"开始 A* 规划: 起点({start_x:.1f}, {start_y:.1f}) -> 终点({goal_x:.1f}, {goal_y:.1f})")
        print(f"容差: {goal_tolerance:.1f} m, 空间分辨率: {self.grid_resolution:.1f} m")

        start_node = Node(
            x=start_x, y=start_y, t=start_t_h, g=0.0,
            h=self.heuristic(start_x, start_y, goal_x, goal_y)
        )

        open_set: List[Node] = []
        heapq.heappush(open_set, start_node)
        best_cost: Dict[Tuple[int, int, int], float] = {
            self._state_key(start_x, start_y, start_t_h): 0.0
        }
        
        expansions = 0
        dt_s = self.time_step_h * 3600.0

        while open_set and expansions < max_expansions:
            current = heapq.heappop(open_set)

            state_key = self._state_key(current.x, current.y, current.t)
            if current.g > best_cost.get(state_key, math.inf) + 1e-9:
                continue

            dist_to_goal = math.hypot(goal_x - current.x, goal_y - current.y)
            if dist_to_goal <= goal_tolerance:
                print(f"规划成功！(扩展节点 {expansions}, 累积代价 {self._format_cost(current.g)})")
                return self._reconstruct_path(current), current.g

            expansions += 1
            if expansions % 5000 == 0:
                print(f"扩展中... {expansions} 节点，当前最佳 h={current.h:.1f}, t={current.t:.2f}h")

            u_curr, v_curr = self.get_velocity_func(current.x, current.y, current.t)

            if self.allow_wait:
                wait_dt_s = dt_s
                wait_t = current.t + (wait_dt_s / 3600.0)
                wait_cost = self._wait_cost(wait_dt_s)
                wait_g = current.g + wait_cost
                wait_key = self._state_key(current.x, current.y, wait_t)
                if wait_g < best_cost.get(wait_key, math.inf) - 1e-9:
                    best_cost[wait_key] = wait_g
                    heapq.heappush(
                        open_set,
                        Node(
                            x=current.x,
                            y=current.y,
                            t=wait_t,
                            g=wait_g,
                            h=self.heuristic(current.x, current.y, goal_x, goal_y),
                            u_cmd=0.0,
                            v_cmd=0.0,
                            vr=0.0,
                            step_dt_s=wait_dt_s,
                            step_cost=wait_cost,
                            parent=current,
                        ),
                    )

            for vr in self.speed_levels:
                for heading in self.actions:
                    u_water = vr * math.cos(heading)
                    v_water = vr * math.sin(heading)

                # 合成地速 (Ground Speed)
                    u_ground = u_water + u_curr
                    v_ground = v_water + v_curr
                    v_g_norm = math.hypot(u_ground, v_ground)

                # 排除太慢甚至被倒吹的动作
                    if v_g_norm < 0.2:
                        continue

                # 积分：在这个 dt 时间内，能走多远
                    dx = u_ground * dt_s
                    dy = v_ground * dt_s

                # 如果接近目标，截断 dt 以免越过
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

                    next_x = current.x + dx
                    next_y = current.y + dy
                    next_t = current.t + (step_dt_s / 3600.0)

                    if not self.is_valid(next_x, next_y):
                        continue

                    step_cost = self._edge_cost(step_dt_s, vr)
                    next_g = current.g + step_cost
                    child_key = self._state_key(next_x, next_y, next_t)
                    if next_g >= best_cost.get(child_key, math.inf) - 1e-9:
                        continue

                    best_cost[child_key] = next_g
                    next_node = Node(
                        x=next_x,
                        y=next_y,
                        t=next_t,
                        g=next_g,
                        h=self.heuristic(next_x, next_y, goal_x, goal_y),
                        u_cmd=u_water,
                        v_cmd=v_water,
                        vr=vr,
                        step_dt_s=step_dt_s,
                        step_cost=step_cost,
                        parent=current
                    )
                    heapq.heappush(open_set, next_node)

        print(f"规划失败 (超过 {max_expansions} 最大扩展限制)。")
        return [], 0.0

    def _reconstruct_path(self, node: Node) -> List[Dict[str, float]]:
        path = []
        curr = node
        while curr is not None:
            # 获取经过该点时的洋流 (为了后面验证和绘图)
            u, v = self.get_velocity_func(curr.x, curr.y, curr.t)
            path.append({
                'x': curr.x,
                'y': curr.y,
                't_h': curr.t,
                'u_curr': u,
                'v_curr': v,
                'u_cmd': curr.u_cmd,
                'v_cmd': curr.v_cmd,
                'vr': curr.vr,
                'step_dt_s': curr.step_dt_s,
                'step_cost': curr.step_cost,
                'g_cost': curr.g,
            })
            curr = curr.parent
        return path[::-1]  # 反转使起点在前
