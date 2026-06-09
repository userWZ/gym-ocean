"""
数据采集任务奖励模型。

DataCollectionEnv 的目标不是单纯到达终点，而是在多个传感器节点之间巡航并
收集缓存数据。因此奖励由“接近当前目标节点、成功采集、避免越界/撞底、
控制能耗、节点溢出惩罚”共同组成。
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


class DataCollectionReward:
    """数据采集任务奖励。

    state_dict 关键字段：
        distance_to_target: 当前目标节点距离
        collected: 本步是否完成采集
        overflow_count: 缓冲区溢出的节点数量
        energy_step: 本步能耗估计
        collided/seafloor_collision: 终止类安全事件
    """

    def __init__(
        self,
        weights: Dict[str, float],
        x_min: float,
        x_max: float,
        y_min: float,
        y_max: float,
        border: np.ndarray,
        safe_dist: float,
        n_nodes: int,
        terrain=None,
    ):
        # 边界和 terrain 在 reset 后可能被 env 重新生成，因此提供 update_* 接口。
        self.weights = weights
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.border = border
        self.safe_dist = safe_dist
        self.n_nodes = n_nodes
        self.terrain = terrain

    def update_bounds(
        self, x_min: float, x_max: float, y_min: float, y_max: float, border: np.ndarray
    ):
        """更新任务边界；DataCollectionEnv 重置地图后调用。"""
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max
        self.border = border

    def update_terrain(self, terrain):
        """更新地形引用；用于计算贴近海底惩罚。"""
        self.terrain = terrain

    def reset(self) -> None:
        """当前奖励模型无跨步状态，保留接口以匹配其他任务 reward。"""
        return None

    def compute(self, state_dict: Dict[str, Any], action: np.ndarray):
        """计算单步总奖励和分量 info。"""
        reward = 0.0
        info: Dict[str, float] = {}
        w = self.weights

        # 距离项使用归一化距离，border 是地图对角参考长度。
        # 权重通常为负，因此越靠近当前目标节点惩罚越小。
        distance = state_dict.get("distance_to_target", 0.0)
        distance_ratio = distance / np.linalg.norm(self.border)
        r_distance = w["distance"] * distance_ratio
        reward += r_distance
        info["r_distance"] = r_distance

        # collected 是一步事件，只在成功进入采集半径并完成数据传输时触发。
        if state_dict.get("collected", False):
            reward += w["collection"]
            info["r_collection"] = w["collection"]

        # 碰撞/撞底作为强负反馈；episode 终止由 env 处理，这里只给 reward 信号。
        if state_dict.get("collided", False) or state_dict.get("seafloor_collision", False):
            reward += w["collision"]
            info["r_collision"] = w["collision"]

        position = state_dict.get("position", np.zeros(3))
        # 边界惩罚在接近边界时提前生效，避免 agent 学到“贴边走”的策略。
        boundary_penalty = self._calc_boundary_penalty(position)
        if boundary_penalty > 0:
            r_boundary = w["boundary"] * boundary_penalty
            reward += r_boundary
            info["r_boundary"] = r_boundary

        # 地形惩罚在 safe_dist 内连续增长，比只在撞底时惩罚更容易学习。
        terrain_penalty = self._calc_terrain_penalty(position)
        if terrain_penalty > 0:
            r_terrain = w["terrain"] * terrain_penalty
            reward += r_terrain
            info["r_terrain"] = r_terrain

        # energy_step 由 EnergyMonitor/环境传入，权重通常为负。
        energy = state_dict.get("energy_step", 0.0)
        r_energy = w["energy"] * energy
        reward += r_energy
        info["r_energy"] = r_energy

        # 节点缓存溢出说明巡检不及时，按溢出节点比例惩罚。
        overflow_count = state_dict.get("overflow_count", 0)
        if overflow_count > 0:
            r_overflow = w["overflow"] * (overflow_count / self.n_nodes)
            reward += r_overflow
            info["r_overflow"] = r_overflow

        info["total"] = reward
        return reward, info

    def _calc_boundary_penalty(self, position: np.ndarray) -> float:
        """计算贴近水平边界的连续惩罚因子。"""
        penalty = 0.0
        threshold = 1.5 * self.safe_dist

        # x/y 分别计算距最近边界的距离；距离小于 threshold 时线性增长。
        x_dist = min(position[0] - self.x_min, self.x_max - position[0])
        if x_dist < threshold:
            penalty += (threshold - x_dist) / threshold

        y_dist = min(position[1] - self.y_min, self.y_max - position[1])
        if y_dist < threshold:
            penalty += (threshold - y_dist) / threshold

        return penalty

    def _calc_terrain_penalty(self, position: np.ndarray) -> float:
        """计算贴近海底的连续惩罚因子。"""
        if self.terrain is None:
            return 0.0

        terrain_z = self.terrain.get_seafloor_z(position[0], position[1])
        terrain_dist = position[2] - terrain_z  # 距离海底（NED 坐标系中 z 向下为正）

        if terrain_dist < self.safe_dist:
            # 0 表示安全，1 表示已经贴到/低于海底安全距离下界。
            return max(0.0, (self.safe_dist - terrain_dist) / self.safe_dist)

        return 0.0
