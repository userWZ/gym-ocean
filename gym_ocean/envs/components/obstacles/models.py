"""
环境障碍物模型。

本文件定义障碍物的几何表示和运动模型：
- 静态球体/胶囊体/圆柱体提供 distance_to 与 ray_intersect；
- MovingObstacle 在静态球体基础上叠加时间更新逻辑；
- FLS、碰撞检测、渲染都通过这些统一接口访问障碍物。
"""

from enum import Enum
from typing import Optional, Dict, Any, List

import numpy as np


class MovementPattern(Enum):
    """动态障碍物运动模式。"""

    STATIC = "static"
    LINEAR = "linear"
    CIRCULAR = "circular"
    RANDOM_WALK = "random_walk"
    OSCILLATING = "oscillating"
    CURRENT_DRIFT = "current_drift"  # 随洋流漂移
    WAYPOINT_PATH = "waypoint_path"  # 沿航点路径运动


class Obstacle:
    """静态球形障碍物。

    这是最常用的障碍物形状，也是 MovingObstacle 的基类。
    distance_to 返回“到球面”的有符号/近似距离，ray_intersect 用于声纳射线。
    """

    shape: str = "sphere"

    def __init__(
        self, position: np.ndarray, radius: float = 5.0, obstacle_id: Optional[int] = None
    ):
        self.position = np.asarray(position, dtype=np.float64)
        self.radius = radius
        self.obstacle_id = obstacle_id

    def distance_to(self, point: np.ndarray) -> float:
        """返回点到球体表面的距离；负值表示点在球体内部。"""
        center_distance = np.linalg.norm(point - self.position)
        return center_distance - self.radius

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        """
        Ray-sphere intersection.

        Args:
            origin: Ray origin [x, y, z]
            direction: Unit direction vector [dx, dy, dz]

        Returns:
            Distance to hit point, or None if no intersection within the ray's
            forward direction.
        """
        # 标准射线-球体二次方程：|origin + t*direction - center|^2 = r^2。
        # direction 由调用方保证归一化，因此 t 就是米制距离。
        oc = origin - self.position
        b = 2.0 * np.dot(direction, oc)
        c = np.dot(oc, oc) - self.radius * self.radius
        disc = b * b - 4.0 * c
        if disc < 0:
            return None
        sqrt_disc = np.sqrt(disc)
        # 选最近的正根；如果射线起点在球内，t1 为负、t2 为离开球体的距离。
        t1 = (-b - sqrt_disc) * 0.5
        t2 = (-b + sqrt_disc) * 0.5
        if t1 >= 0:
            return float(t1)
        if t2 >= 0:
            return float(t2)
        return None

    def return_plot_variables(self) -> List[np.ndarray]:
        """返回球面网格，用于 PyVista/Matplotlib 等可视化。"""
        u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
        x = self.position[0] + self.radius * np.cos(u) * np.sin(v)
        y = self.position[1] + self.radius * np.sin(u) * np.sin(v)
        z = self.position[2] + self.radius * np.cos(v)
        return [x, y, z]


class CapsuleObstacle:
    """
    Capsule (line-segment + hemispherical caps) obstacle.

    Models pipes, cables, and elongated structures.

    Attributes:
        point_a: Start point of the central axis [x, y, z]
        point_b: End point of the central axis [x, y, z]
        radius: Capsule radius (meters)
    """

    shape: str = "capsule"

    def __init__(
        self,
        point_a: np.ndarray,
        point_b: np.ndarray,
        radius: float = 2.0,
        obstacle_id: Optional[int] = None,
    ):
        self.point_a = np.asarray(point_a, dtype=np.float64)
        self.point_b = np.asarray(point_b, dtype=np.float64)
        self.radius = radius
        self.obstacle_id = obstacle_id
        # 缓存轴向量，distance/ray 查询会频繁调用，避免每次重复归一化。
        self._axis = self.point_b - self.point_a
        self._length = np.linalg.norm(self._axis)
        self._dir = self._axis / max(self._length, 1e-12)

    @property
    def position(self) -> np.ndarray:
        """胶囊体中心点，供通用碰撞/渲染逻辑作为近似位置使用。"""
        return (self.point_a + self.point_b) * 0.5

    def distance_to(self, point: np.ndarray) -> float:
        """返回点到胶囊体表面的距离。"""
        ap = point - self.point_a
        # 将点投影到中心线段，投影参数裁剪到 [0, 1] 后得到最近轴点。
        t = np.clip(np.dot(ap, self._dir) / max(self._length, 1e-12), 0, 1)
        closest = self.point_a + t * self._axis
        return float(np.linalg.norm(point - closest) - self.radius)

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        """
        Ray-capsule intersection via ray vs infinite cylinder + clamp to segment
        + test hemispherical caps.
        """
        best_t: Optional[float] = None

        def _update(t_val):
            # 多个子形状可能命中，保留最近的正向交点。
            nonlocal best_t
            if t_val is not None and t_val >= 0:
                if best_t is None or t_val < best_t:
                    best_t = t_val

        # 胶囊体 = 有限圆柱体 + 两端半球；分别求交后取最近命中。
        _update(self._ray_cylinder(origin, direction))
        _update(self._ray_sphere_at(origin, direction, self.point_a))
        _update(self._ray_sphere_at(origin, direction, self.point_b))
        return best_t

    def _ray_cylinder(self, O: np.ndarray, D: np.ndarray) -> Optional[float]:
        """Ray vs finite cylinder along self._dir."""
        d = self._dir
        oc = O - self.point_a
        # 去掉轴向分量后，在垂直于轴的平面内求射线-圆柱侧面交点。
        D_perp = D - np.dot(D, d) * d
        oc_perp = oc - np.dot(oc, d) * d

        a = np.dot(D_perp, D_perp)
        if a < 1e-12:
            # 射线几乎平行于胶囊轴时，侧面求交退化；端帽球会处理可能命中。
            return None
        b = 2.0 * np.dot(D_perp, oc_perp)
        c = np.dot(oc_perp, oc_perp) - self.radius * self.radius
        disc = b * b - 4.0 * a * c
        if disc < 0:
            return None

        sqrt_disc = np.sqrt(disc)
        for sign in (-1, 1):
            t = (-b + sign * sqrt_disc) / (2.0 * a)
            if t < 0:
                continue
            hit = O + t * D
            proj = np.dot(hit - self.point_a, d)
            # 无限圆柱命中后，还需要确认命中点落在线段长度范围内。
            if 0 <= proj <= self._length:
                return float(t)
        return None

    def _ray_sphere_at(self, O: np.ndarray, D: np.ndarray, center: np.ndarray) -> Optional[float]:
        """射线与胶囊端帽球求交。"""
        oc = O - center
        b = 2.0 * np.dot(D, oc)
        c = np.dot(oc, oc) - self.radius * self.radius
        disc = b * b - 4.0 * c
        if disc < 0:
            return None
        sqrt_disc = np.sqrt(disc)
        t1 = (-b - sqrt_disc) * 0.5
        if t1 >= 0:
            return float(t1)
        t2 = (-b + sqrt_disc) * 0.5
        if t2 >= 0:
            return float(t2)
        return None

    def return_plot_variables(self) -> List[np.ndarray]:
        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, 1, 10)
        uu, vv = np.meshgrid(u, v)
        pts = self.point_a[None, None, :] + vv[:, :, None] * self._axis[None, None, :]
        perp1 = np.cross(self._dir, [0, 0, 1] if abs(self._dir[2]) < 0.9 else [1, 0, 0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(self._dir, perp1)
        offset = self.radius * (np.cos(uu)[:, :, None] * perp1 + np.sin(uu)[:, :, None] * perp2)
        pts = pts + offset
        return [pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]]


class CylinderObstacle:
    """
    Finite cylinder obstacle (no hemispherical caps).

    Models pillars, columns, and structural elements.

    Attributes:
        center: Center of the cylinder [x, y, z]
        axis: Axis direction (unit vector)
        half_height: Half-height along axis (meters)
        radius: Cylinder radius (meters)
    """

    shape: str = "cylinder"

    def __init__(
        self,
        center: np.ndarray,
        axis: np.ndarray = np.array([0.0, 0.0, 1.0]),
        half_height: float = 5.0,
        radius: float = 3.0,
        obstacle_id: Optional[int] = None,
    ):
        self.position = np.asarray(center, dtype=np.float64)
        self.axis = np.asarray(axis, dtype=np.float64)
        # axis 可由配置传入任意长度向量，统一归一化为方向。
        self.axis = self.axis / max(np.linalg.norm(self.axis), 1e-12)
        self.half_height = half_height
        self.radius = radius
        self.obstacle_id = obstacle_id

    def distance_to(self, point: np.ndarray) -> float:
        """返回点到有限圆柱表面的非负距离近似。"""
        diff = point - self.position
        axial = np.dot(diff, self.axis)
        radial_vec = diff - axial * self.axis
        radial_dist = np.linalg.norm(radial_vec)
        # 分别计算超出端盖和超出侧面的距离，再合成到圆柱外部距离。
        axial_dist_to_cap = max(0, abs(axial) - self.half_height)
        radial_dist_to_surf = max(0, radial_dist - self.radius)
        return float(np.sqrt(axial_dist_to_cap**2 + radial_dist_to_surf**2))

    def ray_intersect(self, origin: np.ndarray, direction: np.ndarray) -> Optional[float]:
        """Ray-finite-cylinder: lateral surface + two circular end-caps."""
        best_t: Optional[float] = None
        d = self.axis

        def _update(t_val):
            # 圆柱侧面和两个端盖都可能命中，保留最近交点。
            nonlocal best_t
            if t_val is not None and t_val >= 0:
                if best_t is None or t_val < best_t:
                    best_t = t_val

        oc = origin - self.position
        # 侧面求交：把射线和 origin-center 都投影到垂直轴的平面。
        D_perp = direction - np.dot(direction, d) * d
        oc_perp = oc - np.dot(oc, d) * d

        a = np.dot(D_perp, D_perp)
        if a > 1e-12:
            b = 2.0 * np.dot(D_perp, oc_perp)
            c = np.dot(oc_perp, oc_perp) - self.radius * self.radius
            disc = b * b - 4.0 * a * c
            if disc >= 0:
                sqrt_disc = np.sqrt(disc)
                for sign in (-1, 1):
                    t = (-b + sign * sqrt_disc) / (2.0 * a)
                    if t < 0:
                        continue
                    hit = origin + t * direction
                    proj = np.dot(hit - self.position, d)
                    # 侧面命中还需要落在有限高度内。
                    if abs(proj) <= self.half_height:
                        _update(t)
                        break

        # 端盖求交：分别与两个盖面平面求交，再检查是否落在圆盘半径内。
        for sign in (-1.0, 1.0):
            cap_center = self.position + sign * self.half_height * d
            denom = np.dot(direction, sign * d)
            if abs(denom) < 1e-12:
                continue
            t = np.dot(cap_center - origin, sign * d) / denom
            if t < 0:
                continue
            hit = origin + t * direction
            if np.linalg.norm(hit - cap_center - np.dot(hit - cap_center, d) * d) <= self.radius:
                _update(t)

        return best_t

    def return_plot_variables(self) -> List[np.ndarray]:
        u = np.linspace(0, 2 * np.pi, 20)
        h = np.linspace(-self.half_height, self.half_height, 10)
        uu, hh = np.meshgrid(u, h)
        perp1 = np.cross(self.axis, [0, 0, 1] if abs(self.axis[2]) < 0.9 else [1, 0, 0])
        perp1 = perp1 / np.linalg.norm(perp1)
        perp2 = np.cross(self.axis, perp1)
        pts = (
            self.position[None, None, :]
            + hh[:, :, None] * self.axis[None, None, :]
            + self.radius * np.cos(uu)[:, :, None] * perp1
            + self.radius * np.sin(uu)[:, :, None] * perp2
        )
        return [pts[:, :, 0], pts[:, :, 1], pts[:, :, 2]]


class MovingObstacle(Obstacle):
    """带运动模型的球形动态障碍物。

    运动更新只改变 position/velocity，不主动做边界反弹或地形约束；
    当前环境把它作为可移动威胁源，越界处理由上层场景配置控制。
    """

    def __init__(
        self,
        position: np.ndarray,
        velocity: Optional[np.ndarray] = None,
        radius: float = 5.0,
        obstacle_id: Optional[int] = None,
        movement_pattern: MovementPattern = MovementPattern.LINEAR,
        movement_params: Optional[Dict[str, Any]] = None,
        rng: Optional[np.random.Generator] = None,
    ):
        """
        Initialize moving obstacle.

        Args:
            position: Initial 3D position [x, y, z]
            velocity: 3D velocity [vx, vy, vz] or scalar speed
            radius: Obstacle radius in meters
            obstacle_id: Optional identifier
            movement_pattern: Movement pattern (LINEAR, CIRCULAR, etc.)
            movement_params: Movement-specific parameters
        """
        super().__init__(position, radius, obstacle_id)
        # initial_position 用于 reset 和振荡模式的中心参考。
        self.initial_position = self.position.copy()
        self.movement_pattern = movement_pattern
        self.time = 0.0
        self._rng = rng if rng is not None else np.random.default_rng()

        self._setup_movement(velocity, movement_params)

    def _setup_movement(
        self, velocity: Optional[np.ndarray], movement_params: Optional[Dict[str, Any]]
    ) -> None:
        """根据 movement_pattern 初始化速度、路径和缓存参数。"""
        if movement_params is None:
            movement_params = {}
        self.movement_params = movement_params

        if self.movement_pattern == MovementPattern.STATIC:
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.LINEAR:
            if velocity is None:
                velocity = np.array([1.0, 0.0, 0.0])
            if np.isscalar(velocity):
                # 标量速度随机采样方向；向量速度直接作为世界系速度。
                direction = self._rng.standard_normal(3)
                direction = direction / np.linalg.norm(direction)
                self.velocity = direction * velocity
            else:
                self.velocity = np.asarray(velocity, dtype=np.float64)

        elif self.movement_pattern == MovementPattern.CIRCULAR:
            # 圆周运动保存中心、半径和轴，update 时按当前时间解析位置。
            self.velocity_magnitude = velocity if np.isscalar(velocity) else 1.0
            self.radius_circular = movement_params.get("radius", 10.0)
            axis = movement_params.get("axis", [0, 0, 1])
            self.axis = np.array(axis, dtype=np.float64)
            self.axis = self.axis / np.linalg.norm(self.axis)
            self.center = np.array(
                movement_params.get("center", self.initial_position), dtype=np.float64
            )
            self.phase = 0.0
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.RANDOM_WALK:
            # 随机游走以固定间隔重新采样方向，速度模长保持不变。
            self.velocity_magnitude = velocity if np.isscalar(velocity) else 1.0
            self.change_direction_interval = movement_params.get("change_interval", 5.0)
            self.last_direction_change = 0.0
            direction = self._rng.standard_normal(3)
            self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude

        elif self.movement_pattern == MovementPattern.OSCILLATING:
            if velocity is None:
                velocity = np.array([1.0, 0.0, 0.0])
            # 这里的 velocity 参数表达振荡幅值，不是瞬时速度。
            self.velocity_amplitude = np.asarray(velocity, dtype=np.float64)
            self.frequency = movement_params.get("frequency", 0.5)
            self.phase_offset = movement_params.get("phase_offset", 0.0)
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            # 随洋流漂移 - 速度由外部洋流提供
            self.current_coupling = movement_params.get("current_coupling", 0.8)
            self.base_drift = movement_params.get("base_drift", np.zeros(3))
            self.velocity = np.array(self.base_drift, dtype=np.float64)
            self._current_velocity = np.zeros(3)  # 由外部 set_current_velocity 设置

        elif self.movement_pattern == MovementPattern.WAYPOINT_PATH:
            # 沿航点路径运动
            waypoints = movement_params.get("waypoints", None)
            if waypoints is None:
                waypoints = [self.initial_position, self.initial_position + [50, 0, 0]]
            self.waypoints = np.array(waypoints, dtype=np.float64)
            self.current_waypoint_idx = 0
            self.velocity_magnitude = velocity if np.isscalar(velocity) else 1.0
            self.loop = movement_params.get("loop", True)
            self._update_waypoint_velocity()

    def update(self, dt: float) -> None:
        """
        Update obstacle position based on movement pattern.

        Args:
            dt: Time step in seconds
        """
        self.time += dt

        if self.movement_pattern == MovementPattern.STATIC:
            # 静态模式保留在 MovingObstacle 中，便于配置统一生成。
            pass

        elif self.movement_pattern == MovementPattern.LINEAR:
            self.position = self.position + self.velocity * dt

        elif self.movement_pattern == MovementPattern.CIRCULAR:
            angle = self.velocity_magnitude * self.time / self.radius_circular + self.phase

            # 构造圆周平面的两个正交基向量。
            if abs(self.axis[0]) < 0.9:
                u = np.cross(self.axis, [1, 0, 0])
            else:
                u = np.cross(self.axis, [0, 1, 0])
            u = u / np.linalg.norm(u)
            v = np.cross(self.axis, u)

            offset = self.radius_circular * (u * np.cos(angle) + v * np.sin(angle))
            self.position = self.center + offset

        elif self.movement_pattern == MovementPattern.RANDOM_WALK:
            if self.time - self.last_direction_change >= self.change_direction_interval:
                # 每到 change_interval 重新采样方向，形成低频随机转向。
                direction = self._rng.standard_normal(3)
                self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude
                self.last_direction_change = self.time
            self.position = self.position + self.velocity * dt

        elif self.movement_pattern == MovementPattern.OSCILLATING:
            offset = self.velocity_amplitude * np.sin(
                2 * np.pi * self.frequency * self.time + self.phase_offset
            )
            self.position = self.initial_position + offset

        elif self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            # 漂移 = 基础漂移 + 洋流耦合
            drift_velocity = self.base_drift + self.current_coupling * self._current_velocity
            self.position = self.position + drift_velocity * dt
            self.velocity = drift_velocity

        elif self.movement_pattern == MovementPattern.WAYPOINT_PATH:
            # 沿航点移动
            if self.current_waypoint_idx < len(self.waypoints):
                target = self.waypoints[self.current_waypoint_idx]
                direction = target - self.position
                distance = np.linalg.norm(direction)

                if distance < self.velocity_magnitude * dt * 2:
                    # 到达航点，切换到下一个
                    self.current_waypoint_idx += 1
                    if self.current_waypoint_idx >= len(self.waypoints) and self.loop:
                        self.current_waypoint_idx = 0
                    self._update_waypoint_velocity()
                else:
                    self.position = self.position + self.velocity * dt

    def reset(self) -> None:
        """重置到初始位置和初始运动相位。"""
        self.position = self.initial_position.copy()
        self.time = 0.0
        if self.movement_pattern == MovementPattern.RANDOM_WALK:
            self.last_direction_change = 0.0
            direction = self._rng.standard_normal(3)
            self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude
        elif self.movement_pattern == MovementPattern.WAYPOINT_PATH:
            self.current_waypoint_idx = 0
            self._update_waypoint_velocity()
        elif self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            self._current_velocity = np.zeros(3)
            self.velocity = np.array(self.base_drift, dtype=np.float64)

    def set_current_velocity(self, current_velocity: np.ndarray) -> None:
        """
        Set the current velocity for CURRENT_DRIFT mode.

        Args:
            current_velocity: 3D current velocity [vx, vy, vz]
        """
        if self.movement_pattern == MovementPattern.CURRENT_DRIFT:
            # 只取前三维，兼容 current.get_velocity 返回诊断附加字段的实现。
            self._current_velocity = np.asarray(current_velocity[:3], dtype=np.float64)

    def _update_waypoint_velocity(self) -> None:
        """更新指向当前航点的速度向量。"""
        if self.movement_pattern != MovementPattern.WAYPOINT_PATH:
            return
        if self.current_waypoint_idx >= len(self.waypoints):
            self.velocity = np.zeros(3)
            return

        target = self.waypoints[self.current_waypoint_idx]
        direction = target - self.position
        distance = np.linalg.norm(direction)
        if distance > 1e-6:
            # 速度大小恒定，方向对准当前目标航点。
            self.velocity = (direction / distance) * self.velocity_magnitude
        else:
            self.velocity = np.zeros(3)

    def return_plot_variables(self) -> List[np.ndarray]:
        """
        Generate mesh grid for 3D sphere visualization.

        Returns:
            List of [X, Y, Z] mesh grids for plotting
        """
        u, v = np.mgrid[0 : 2 * np.pi : 20j, 0 : np.pi : 10j]
        x = self.position[0] + self.radius * np.cos(u) * np.sin(v)
        y = self.position[1] + self.radius * np.sin(u) * np.sin(v)
        z = self.position[2] + self.radius * np.cos(v)
        return [x, y, z]


def create_obstacles_on_path(
    path,
    n_obstacles: int = 5,
    min_radius: float = 4.0,
    max_radius: float = 10.0,
    offset_range: float = 15.0,
    seed: Optional[int] = None,
) -> list:
    """在路径附近创建静态球形障碍物。

    Args:
        path: Path object with __call__ method
        n_obstacles: Number of obstacles to create
        min_radius: Minimum obstacle radius
        max_radius: Maximum obstacle radius
        offset_range: Max perpendicular offset from path
        seed: Random seed for reproducibility

    Returns:
        List of Obstacle objects
    """
    rng = np.random.default_rng(seed)

    obstacles = []

    # 沿路径中段均匀布置，避免起点/终点处直接阻塞。
    if hasattr(path, "length"):
        path_length = path.length
    else:
        path_length = 100.0  # Default assumption

    positions = np.linspace(0.2 * path_length, 0.8 * path_length, n_obstacles)

    for i, s in enumerate(positions):
        # QPMI/path 对象按弧长参数 s 返回路径点。
        path_point = path(s)

        # 这里没有严格计算路径法向，只做局部随机偏移；适合简单可视化/测试。
        offset = rng.uniform(-offset_range, offset_range, size=3)
        offset[2] = rng.uniform(-5, 5)  # Smaller vertical offset

        position = path_point + offset
        radius = rng.uniform(min_radius, max_radius)

        obstacles.append(Obstacle(position, radius, obstacle_id=i))

    return obstacles


def create_random_obstacles(
    n_obstacles: int = 5,
    bounds: tuple = ((-50, 50), (-50, 50), (-30, -5)),
    min_radius: float = 4.0,
    max_radius: float = 10.0,
    seed: Optional[int] = None,
) -> list:
    """在给定盒式边界内创建随机静态球形障碍物。

    Args:
        n_obstacles: Number of obstacles
        bounds: ((x_min, x_max), (y_min, y_max), (z_min, z_max))
        min_radius: Minimum obstacle radius
        max_radius: Maximum obstacle radius
        seed: Random seed

    Returns:
        List of Obstacle objects
    """
    rng = np.random.default_rng(seed)

    obstacles = []

    for i in range(n_obstacles):
        position = np.array(
            [
                rng.uniform(bounds[0][0], bounds[0][1]),
                rng.uniform(bounds[1][0], bounds[1][1]),
                rng.uniform(bounds[2][0], bounds[2][1]),
            ]
        )
        radius = rng.uniform(min_radius, max_radius)
        obstacles.append(Obstacle(position, radius, obstacle_id=i))

    return obstacles
