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
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Node:
    x: float          # 空间位置 X (m)
    y: float          # 空间位置 Y (m)
    t: float          # 到达时间 t (hour)
    g: float          # 累积 Cost (例如累积能耗)
    h: float          # 启发 Cost (至终点的预估剩余 Cost)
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
    ):
        """
        Args:
            bounds_x: (x_min, x_max) 规划边界
            bounds_y: (y_min, y_max)
            get_velocity_func: 函数签名 (x, y, t_hour) -> (u, v)，返回流速
            auv_nominal_speed: AUV 对水速度 (m/s)
            grid_resolution: A* 扩展的空间分辨率 (m)
            time_step_h: 每个动作扩展所用的时间跨度 (hour)
        """
        self.bounds_x = bounds_x
        self.bounds_y = bounds_y
        self.get_velocity_func = get_velocity_func
        self.auv_nominal_speed = auv_nominal_speed
        self.grid_resolution = grid_resolution
        self.time_step_h = time_step_h
        
        # 动作空间 (航向角)，均匀采样
        self.n_headings = 16
        self.actions = np.linspace(0, 2 * math.pi, self.n_headings, endpoint=False)

    def is_valid(self, x: float, y: float) -> bool:
        return (self.bounds_x[0] <= x <= self.bounds_x[1] and
                self.bounds_y[0] <= y <= self.bounds_y[1])

    def heuristic(self, x: float, y: float, goal_x: float, goal_y: float) -> float:
        """启发函数：假设顺流最大 1.5m/s (auv_v + 1.5) 计算最短可能时间/能耗"""
        dist = math.hypot(goal_x - x, goal_y - y)
        max_speed = self.auv_nominal_speed + 1.5 
        min_time_s = dist / max_speed
        
        # 启发 Cost = 最乐观的时间 (如果以时间为代价) 
        # 如果以能耗为代价，可以定义乐观能耗 = min_time_s * nominal_power
        # 这里为了简化，我们以时间（秒）作为主要 Cost（即追求最快到达，也就是最借助洋流）
        return min_time_s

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
        
        # 保存 visited 以防重复计算 (闭集)
        # 用较粗的网格近似 state
        visited = set()
        
        expansions = 0
        dt_s = self.time_step_h * 3600.0

        while open_set and expansions < max_expansions:
            current = heapq.heappop(open_set)
            
            # 使用四舍五入的空间网格做 Hash 查重，避免状态空间爆炸
            state_key = (
                round(current.x / self.grid_resolution),
                round(current.y / self.grid_resolution),
                round(current.t / self.time_step_h)
            )
            
            if state_key in visited:
                continue
            visited.add(state_key)

            dist_to_goal = math.hypot(goal_x - current.x, goal_y - current.y)
            if dist_to_goal <= goal_tolerance:
                print(f"规划成功！(扩展节点 {expansions}, 用时 {current.g / 3600.0:.2f} h)")
                return self._reconstruct_path(current), current.g

            expansions += 1
            if expansions % 5000 == 0:
                print(f"扩展中... {expansions} 节点，当前最佳 h={current.h:.1f}, t={current.t:.2f}h")

            # 扩展动作：以标称相对于水的速度 self.auv_nominal_speed 朝着 16 个方向开
            for heading in self.actions:
                u_water = self.auv_nominal_speed * math.cos(heading)
                v_water = self.auv_nominal_speed * math.sin(heading)

                # 获取环境流速
                u_curr, v_curr = self.get_velocity_func(current.x, current.y, current.t)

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

                # Cost：我们这里用航行时间 (秒) 作为代价！
                # 最少航行时间 = 最短航程 & 最利用顺流的叠加
                cost = step_dt_s

                next_node = Node(
                    x=next_x,
                    y=next_y,
                    t=next_t,
                    g=current.g + cost,
                    h=self.heuristic(next_x, next_y, goal_x, goal_y),
                    parent=current
                )
                
                # 去重检查优化：如果不在 closed set，才推入
                child_key = (
                    round(next_x / self.grid_resolution),
                    round(next_y / self.grid_resolution),
                    round(next_t / self.time_step_h)
                )
                if child_key not in visited:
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
            })
            curr = curr.parent
        return path[::-1]  # 反转使起点在前

