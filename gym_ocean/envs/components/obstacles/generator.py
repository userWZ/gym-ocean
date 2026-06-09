"""
障碍物生成器。

这个模块只负责“从配置生成一组可放置的障碍物”，不负责碰撞判断、
FLS 回波计算或 episode 终止；这些分别由 obstacle model、传感器和
TerminationTracker 处理。这样拆分后，任务环境在 reset 时只需要提供：
边界、地形、出生点和任务参考几何，即可得到一组满足基本安全约束的障碍物。
"""

from typing import Any, Dict, List, Optional
import numpy as np

from ....config import ObstacleConfig, BoundsConfig
from .models import Obstacle, MovingObstacle, MovementPattern

__all__ = ["ObstacleGenerator"]


class ObstacleGenerator:
    """生成环境障碍物。

    主要职责：
    1. 将 preset/count/custom_obstacles 解析成具体障碍物对象；
    2. 按任务参考几何选择放置策略（随机、路径附近、目标附近）；
    3. 根据地形和边界修正 z 坐标，避免球体穿透海底或浮出水面；
    4. 过滤与起点、目标、已有障碍物过近的位置。
    """

    def generate(
        self,
        config: ObstacleConfig,
        *,
        bounds: BoundsConfig,
        terrain: Any,
        spawn_position: Optional[np.ndarray] = None,
        reference_path: Optional[Any] = None,
        reference_points: Optional[np.ndarray] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Any]:
        """
        生成障碍物，确保不穿透地形。

        默认生成移动障碍物（更符合海洋实际情况）。
        静态障碍物应通过地形特征实现（礁石等）。

        障碍物约束:
        1. 不能与目标重叠 (距离 > radius + 10m)
        2. 障碍物之间最小间距 3m
        3. 障碍物底部不能低于海底 (考虑地形)
        4. 障碍物不能与起点重叠

        Args:
            config: 障碍物配置
            bounds: 边界配置
            terrain: 地形对象
            spawn_position: 载具出生点，用于避免起点重叠
            reference_path: 任务参考路径/轨迹，用于 on_path 放置
            reference_points: 任务参考点集（航点/目标点等）

        Returns:
            障碍物列表（MovingObstacle 或 Obstacle）
        """
        # 优先使用 Gymnasium env 传入的 self.np_random，保证 reset(seed=...)
        # 能控制障碍物布局；仅在单独调用生成器时才创建临时随机源。
        if rng is None:
            rng = np.random.default_rng()

        # 自定义障碍物是最高优先级：用于复现实验场景或手工构造困难 case。
        # 此路径仍会做地形修正，避免配置文件中给出的深度不合法。
        if config.custom_obstacles:
            obstacles = []
            for i, obs_def in enumerate(config.custom_obstacles):
                pos = np.array(obs_def["position"])
                radius = obs_def.get("radius", 5.0)

                # 自定义位置可能来自旧配置或手写 YAML，因此仍统一走地形约束。
                if terrain is not None:
                    pos = self._adjust_obstacle_to_terrain(pos, radius, terrain, bounds)

                # moving 字段允许单个障碍物覆盖全局 config.moving。
                if obs_def.get("moving", config.moving):
                    obstacle = self._create_moving_obstacle(
                        pos, radius, i, obs_def, config, bounds, rng
                    )
                else:
                    obstacle = Obstacle(pos, radius, obstacle_id=i)
                obstacles.append(obstacle)
            return obstacles

        # count 显式给出时覆盖 preset；preset 保持简单、可读，方便实验配置快速切换。
        if config.count is not None:
            n_obstacles = config.count
        else:
            preset_counts = {
                "none": 0,
                "sparse": 5,
                "dense": 15,
                "very_dense": 30,
            }
            n_obstacles = preset_counts.get(config.preset, 0)

        if n_obstacles == 0:
            return []

        # moving_ratio 只决定前 n_moving 个成功采样的障碍物类型，不改变总数量。
        n_moving = int(n_obstacles * config.moving_ratio) if config.moving else 0

        # 采样可能因地形太浅或与关键点重叠而失败，因此给足尝试次数。
        # 若失败次数耗尽，函数返回少量障碍物而不是强行放置非法障碍物。
        obstacles = []
        max_attempts = n_obstacles * 20
        obstacle_id = 0

        for _ in range(max_attempts):
            if len(obstacles) >= n_obstacles:
                break

            # placement 决定先验采样区域；后续 overlap/terrain 检查仍会统一执行。
            if config.placement == "on_path" and reference_path is not None:
                pos = self._generate_obstacle_on_path(reference_path, config, rng)
            elif config.placement == "around_goal" and reference_points is not None:
                pos = self._generate_obstacle_around_goal(reference_points, config, rng)
            else:
                pos = self._generate_random_obstacle_position(reference_points, config, bounds, rng)

            # 生成半径
            radius = rng.uniform(config.radius_min, config.radius_max)

            # 地形约束可能返回 None，表示该水平位置水深不足以容纳该半径。
            if terrain is not None:
                pos = self._adjust_obstacle_to_terrain(pos, radius, terrain, bounds)
                if pos is None:
                    continue

            # 先生成移动障碍物，使 dense/sparse preset 中移动比例更稳定。
            is_moving = len(obstacles) < n_moving

            if is_moving:
                obstacle = self._create_moving_obstacle(
                    pos, radius, obstacle_id, {}, config, bounds, rng
                )
            else:
                obstacle = Obstacle(pos, radius, obstacle_id=obstacle_id)

            # 这里做最终过滤，确保任务目标、出生点和已有障碍物都保留安全间隔。
            if not self._check_obstacle_overlap_extended(
                obstacle,
                obstacles,
                reference_path=reference_path,
                reference_points=reference_points,
                spawn_position=spawn_position,
                terrain=terrain,
            ):
                obstacles.append(obstacle)
                obstacle_id += 1

        return obstacles

    def _generate_obstacle_on_path(
        self,
        path: Any,
        config: ObstacleConfig,
        rng: np.random.Generator,
    ):
        """在路径中段附近生成障碍物位置。

        只在 30%-70% 进度之间采样，避免一 reset 就把障碍物放在出生点附近，
        也避免直接堵在终点导致任务不可达。
        """
        u = rng.uniform(0.3, 0.7) * path.length
        path_pos = path(u)

        # 横向偏移保持足够随机，垂直偏移较小，避免球体离参考路径太远。
        offset = rng.uniform(-15, 15, 3)
        offset[2] = rng.uniform(-5, 5)  # 较小的垂直偏移

        return path_pos + offset

    def _generate_obstacle_around_goal(
        self,
        waypoints: np.ndarray,
        config: ObstacleConfig,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """在目标区域周围生成障碍物。

        用于 docking/waypoint 等任务制造终端避障压力；最终仍由 overlap 检查
        保证不会直接覆盖目标点。
        """
        goal = waypoints[-1]
        distance = rng.uniform(10, 30)
        angle = rng.uniform(0, 2 * np.pi)

        pos = goal + np.array(
            [distance * np.cos(angle), distance * np.sin(angle), rng.uniform(-5, 5)]
        )
        return pos

    def _generate_random_obstacle_position(
        self,
        waypoints: Optional[np.ndarray],
        config: ObstacleConfig,
        bounds: BoundsConfig,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """使用任务边界生成随机障碍物位置。"""
        # z 使用 operational_z_range，而不是裸 z_bounds，避免采到贴近水面/海底的区域。
        x_min, x_max = bounds.x_bounds
        y_min, y_max = bounds.y_bounds
        z_min, z_max = bounds.operational_z_range

        pos = np.array(
            [rng.uniform(x_min, x_max), rng.uniform(y_min, y_max), rng.uniform(z_min, z_max)]
        )
        return pos

    def _check_obstacle_overlap(
        self,
        new_obstacle: Any,
        existing: List[Any],
        reference_path: Any,
        reference_points: Optional[np.ndarray],
    ) -> bool:
        """检查障碍物是否与现有障碍物或任务关键点重叠。"""
        # 默认只保护最后一个 reference point（通常是目标/终点）。
        # 起点保护在 _check_obstacle_overlap_extended 中处理。
        if reference_points is not None and len(reference_points) > 0:
            goal = reference_points[-1]
            if np.linalg.norm(goal - new_obstacle.position) < new_obstacle.radius + 10:
                return True

        # 球体之间保留 3m 额外间距，降低 FLS 回波和碰撞判定的边界抖动。
        for obs in existing:
            dist = np.linalg.norm(obs.position - new_obstacle.position)
            if dist < obs.radius + new_obstacle.radius + 3:
                return True

        return False

    def _create_moving_obstacle(
        self,
        position: np.ndarray,
        radius: float,
        obstacle_id: int,
        obs_def: Dict[str, Any],
        config: ObstacleConfig,
        bounds: BoundsConfig,
        rng: np.random.Generator,
    ) -> Any:
        """
        创建移动障碍物。

        根据配置随机选择运动模式：
        - RANDOM_WALK: 鱼群、海洋生物
        - CURRENT_DRIFT: 漂浮物、海藻
        - LINEAR: 其他船只（简单）
        - WAYPOINT_PATH: 其他船只（复杂路径）
        - OSCILLATING: 浮标
        """

        # 自定义配置可指定 pattern；未知字符串回退到随机游走，避免 reset 崩溃。
        pattern_str = obs_def.get("pattern", None)

        if pattern_str:
            try:
                pattern = MovementPattern(pattern_str)
            except ValueError:
                pattern = MovementPattern.RANDOM_WALK
        else:
            # 默认权重偏向 RANDOM_WALK / CURRENT_DRIFT，更贴近海洋动态障碍。
            patterns = [
                (MovementPattern.RANDOM_WALK, 0.35),  # 鱼群
                (MovementPattern.CURRENT_DRIFT, 0.30),  # 漂浮物
                (MovementPattern.LINEAR, 0.20),  # 船只
                (MovementPattern.OSCILLATING, 0.15),  # 浮标
            ]
            weights = [p[1] for p in patterns]
            pattern = rng.choice([p[0] for p in patterns], p=weights)

        # speed 可为标量或向量；具体解释由各 movement pattern 决定。
        speed = obs_def.get("speed", rng.uniform(0.3, config.max_speed))

        # movement_params 直接透传给 MovingObstacle，用 setdefault 补齐缺省值。
        movement_params = obs_def.get("movement_params", {})

        if pattern == MovementPattern.RANDOM_WALK:
            movement_params.setdefault("change_interval", rng.uniform(3.0, 8.0))

        elif pattern == MovementPattern.CURRENT_DRIFT:
            movement_params.setdefault("current_coupling", rng.uniform(0.6, 1.0))
            # 即使没有洋流输入，也保留一点低速基础漂移。
            movement_params.setdefault("base_drift", rng.uniform(-0.1, 0.1, 3))

        elif pattern == MovementPattern.LINEAR:
            # 标量 speed 会被转换成随机方向的速度向量；z 分量缩小，避免频繁撞底/出水。
            if "velocity" not in obs_def:
                direction = rng.standard_normal(3)
                direction[2] *= 0.3  # 减少垂直运动
                direction = direction / np.linalg.norm(direction)
                speed = speed * direction
            else:
                speed = np.array(obs_def["velocity"])

        elif pattern == MovementPattern.OSCILLATING:
            movement_params.setdefault("frequency", rng.uniform(0.1, 0.3))
            # 对振荡模式，velocity 字段实际作为位移振幅使用。
            if not isinstance(speed, np.ndarray):
                amplitude = rng.uniform(2, 8)
                speed = np.array([amplitude, 0, amplitude * 0.3])

        elif pattern == MovementPattern.WAYPOINT_PATH:
            if "waypoints" not in movement_params:
                # 没有显式路径时，围绕当前位置生成一条短的往返路径。
                offset = rng.uniform(30, 60)
                direction = rng.standard_normal(2)
                direction = direction / np.linalg.norm(direction)
                wp1 = position.copy()
                wp2 = position.copy()
                wp2[0] += offset * direction[0]
                wp2[1] += offset * direction[1]
                movement_params["waypoints"] = [wp1.tolist(), wp2.tolist()]
            movement_params.setdefault("loop", True)

        return MovingObstacle(
            position=position,
            velocity=speed,
            radius=radius,
            obstacle_id=obstacle_id,
            movement_pattern=pattern,
            movement_params=movement_params,
            rng=rng,
        )

    def _adjust_obstacle_to_terrain(
        self,
        pos: np.ndarray,
        radius: float,
        terrain: Any,
        bounds: BoundsConfig,
        seafloor_margin: float = 2.0,
    ) -> Optional[np.ndarray]:
        """调整障碍物位置以确保球体不穿透地形，也不高出水面。"""
        x, y, z = pos

        # NED-like 坐标中 z 通常为负，seafloor_z 更深；这里按项目约定使用
        # terrain.get_seafloor_z 返回的可通航下边界。
        seafloor_z = terrain.get_seafloor_z(x, y)

        # 球体底部距离海床至少 seafloor_margin；因此中心 z 下界要加 radius。
        min_z = seafloor_z + radius + seafloor_margin

        # bounds.z_max 通常接近水面，中心还要留出 radius + surface_margin。
        max_z = bounds.z_max - radius - bounds.surface_margin

        # 水体空间容不下该球体时，不降半径，直接让上层重新采样。
        if min_z > max_z:
            return None

        # 只修正 z，不改 x/y；水平位置合法性由 bounds 和采样策略保证。
        if z < min_z:
            z = min_z
        elif z > max_z:
            z = max_z

        return np.array([x, y, z])

    def _check_obstacle_overlap_extended(
        self,
        new_obstacle: Any,
        existing: List[Any],
        reference_path: Any,
        reference_points: Optional[np.ndarray],
        spawn_position: Optional[np.ndarray],
        terrain: Any,
    ) -> bool:
        """扩展的障碍物重叠检查，包括出生点检查。"""
        if self._check_obstacle_overlap(new_obstacle, existing, reference_path, reference_points):
            return True

        # spawn_position 优先于 reference_points[0]，因为部分任务会在 reset 后
        # 对车辆初始位置做额外扰动，二者不一定完全一致。
        if spawn_position is not None:
            dist_to_spawn = np.linalg.norm(np.asarray(spawn_position) - new_obstacle.position)
            if dist_to_spawn < new_obstacle.radius + 5:
                return True
        elif reference_points is not None and len(reference_points) > 0:
            start = reference_points[0]
            dist_to_start = np.linalg.norm(start - new_obstacle.position)
            if dist_to_start < new_obstacle.radius + 5:
                return True

        return False
