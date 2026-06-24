"""
任务配置层级体系。

每个任务类型有独立的 TaskConfig 子类，字段全部为显式 typed 字段。

层级结构:
    BaseTaskConfig                  ← 所有任务共享（obstacles, 姿态/速度限制）
    ├── PathFollowingTaskConfig     ← 需要路径
    ├── TerrainFollowingTaskConfig  ← 需要路径
    ├── TrajectoryTrackingTaskConfig← 需要路径
    ├── HoverTaskConfig             ← 无路径
    ├── DockingTaskConfig           ← 无路径
    ├── DataCollectionTaskConfig    ← 无路径
    └── TidalNavTaskConfig          ← 无路径
"""

from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# PathConfig（仅路径生成相关字段）
# ---------------------------------------------------------------------------


@dataclass
class PathConfig:
    """路径/轨迹生成配置。"""

    type: str = "random_3d"
    n_waypoints: int = 10
    waypoints: Optional[List[List[float]]] = None
    complexity: str = "medium"
    depth_range: tuple = (-5, -30)
    spread: float = 200.0


# ---------------------------------------------------------------------------
# ObstacleConfig
# ---------------------------------------------------------------------------


@dataclass
class ObstacleConfig:
    """障碍物配置（动态实体：船只、鱼群、漂浮物等）。"""

    preset: str = "none"
    count: Optional[int] = None
    placement: str = "random"
    radius_min: float = 3.0
    radius_max: float = 8.0
    moving: bool = True
    moving_ratio: float = 1.0
    max_speed: float = 1.0
    min_speed: float = 0.3
    current_coupling: float = 0.8
    custom_obstacles: Optional[List[Dict]] = None


# ---------------------------------------------------------------------------
# 解析辅助函数
# ---------------------------------------------------------------------------


def _parse_path_config(raw: Any) -> PathConfig:
    if isinstance(raw, PathConfig):
        return raw
    if isinstance(raw, dict):
        valid = {f.name for f in fields(PathConfig)}
        return PathConfig(**{k: v for k, v in raw.items() if k in valid})
    return PathConfig()


def _parse_obstacle_config(raw: Any) -> ObstacleConfig:
    if isinstance(raw, ObstacleConfig):
        return raw
    if isinstance(raw, str):
        return ObstacleConfig(preset=raw)
    if isinstance(raw, dict):
        valid = {f.name for f in fields(ObstacleConfig)}
        return ObstacleConfig(**{k: v for k, v in raw.items() if k in valid})
    return ObstacleConfig()


# ---------------------------------------------------------------------------
# BaseTaskConfig — 所有任务共享
# ---------------------------------------------------------------------------


@dataclass
class BaseTaskConfig:
    """
    所有任务配置的基类。

    共享字段:
        obstacles              : 障碍物配置
        seed                   : 随机种子
        cruise_speed           : 自动推力控制器巡航速度
        max_roll / max_pitch   : 姿态截断阈值
    """

    obstacles: ObstacleConfig = field(default_factory=ObstacleConfig)
    seed: Optional[int] = None
    cruise_speed: float = 1.5
    max_roll: float = 1.05
    max_pitch: float = 1.22
    enable_fls: bool = False
    fls: Optional[Dict] = None
    enable_dvl: bool = False
    dvl: Optional[Dict] = None
    enable_usbl: bool = False
    usbl: Optional[Dict] = None
    observe_components: List[str] = field(default_factory=lambda: ["vehicle"])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BaseTaskConfig":
        """从字典构建。自动根据 dataclass fields 提取值。"""
        if not data:
            return cls()
        data = dict(data)

        parsed: Dict[str, Any] = {}

        # 解析 obstacles（所有任务都有）
        if "obstacles" in data:
            parsed["obstacles"] = _parse_obstacle_config(data.pop("obstacles"))

        # 解析 path（仅当子类声明了 path 字段时才传入）
        has_path = "path" in {f.name for f in fields(cls)}
        if "path" in data:
            raw_path = data.pop("path")
            if has_path:
                parsed["path"] = _parse_path_config(raw_path)

        # 自动收集简单字段
        known = {f.name for f in fields(cls)} - {"obstacles", "path"}
        for name in known:
            if name in data:
                parsed[name] = data[name]

        return cls(**parsed)

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)


# ---------------------------------------------------------------------------
# 需要路径的任务
# ---------------------------------------------------------------------------


@dataclass
class PathFollowingTaskConfig(BaseTaskConfig):
    """路径跟踪任务配置。

    Lookahead 设计准则:
        lookahead_distance 必须 > 初始 cross-track 误差，否则 LOS 制导律会
        饱和到 ±π/2，使得任何控制器都无法稳定恢复。建议 ≥ 10m。

    初始化噪声:
        spawn_position_noise / spawn_heading_noise 应与 lookahead 协调，
        否则即使训练好的策略在初始几步也会被截断。
    """

    path: PathConfig = field(default_factory=PathConfig)
    lookahead_distance: float = 10.0
    waypoint_acceptance: float = 2.0
    max_cross_track_error: float = 15.0
    goal_threshold: float = 5.0
    vortex_min_distance_ratio: float = 0.3
    spawn_position_noise: float = 2.0
    spawn_heading_noise_deg: float = 15.0
    enable_fls: bool = True
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls", "dvl", "energy"]
    )


@dataclass
class TerrainFollowingTaskConfig(BaseTaskConfig):
    """地形跟踪任务配置。

    与 PathFollowing 同样需要 lookahead_distance ≥ 10m，否则贴地飞行时
    俯仰指令震荡，无法稳定。
    """

    path: PathConfig = field(default_factory=PathConfig)
    lookahead_distance: float = 10.0
    waypoint_acceptance: float = 2.0
    max_cross_track_error: float = 15.0
    goal_threshold: float = 5.0
    clearance_range: tuple = (5.0, 12.0)
    y_amplitude: float = 30.0
    randomness: float = 0.3
    min_clearance_band_occupancy: float = 0.85
    success_progress_ratio: float = 0.98
    critical_clearance: float = 1.0
    max_reference_pitch: float = 0.75
    route_generation_attempts: int = 8
    route_feasibility_samples: int = 200
    surface_margin: float = 2.0
    spawn_position_noise: float = 2.0
    spawn_heading_noise_deg: float = 15.0
    enable_fls: bool = True
    max_roll: float = 1.31
    max_pitch: float = 1.48
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls"]
    )


@dataclass
class TrajectoryTrackingTaskConfig(BaseTaskConfig):
    """轨迹跟踪任务配置。"""

    trajectory_duration: float = 120.0
    cruise_speed: float = 1.5
    lookahead_distance: float = 10.0
    max_position_error: float = 10.0
    goal_threshold: float = 5.0
    depth_range: tuple = (-15.0, -5.0)
    spread: float = 100.0
    trajectory_type: str = "sinusoidal"
    n_laps: int = 1
    amplitude: float = 30.0
    randomness: float = 0.2
    enable_fls: bool = True
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls", "dvl", "energy"]
    )


# ---------------------------------------------------------------------------
# 不需要路径的任务
# ---------------------------------------------------------------------------


@dataclass
class HoverTaskConfig(BaseTaskConfig):
    """悬停任务配置。"""

    spawn_center: Optional[List[float]] = None
    spawn_radius: float = 0.0
    position_tolerance: float = 2.0
    hold_duration: int = 100
    max_position_error: float = 20.0
    enable_fls: bool = True
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls", "dvl", "energy"]
    )


@dataclass
class DockingTaskConfig(BaseTaskConfig):
    """对接任务配置（v3：含漏斗几何 + 接触速度约束）。"""

    docking_position: Optional[List[float]] = None
    docking_station: Optional[Dict] = None
    docking_distance: float = 1.0
    alignment_threshold: float = 10.0
    max_distance: float = 50.0
    max_contact_velocity: float = 0.3
    approach_cone: Optional[Dict] = None
    funnel: Optional[Dict] = None
    beacons: Optional[Dict] = None
    randomization: Optional[Dict] = None
    difficulty: str = "medium"
    beacon_noise: str = "no_noise"
    enable_fls: bool = True
    enable_usbl: bool = True
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls", "dvl", "energy"]
    )


@dataclass
class DataCollectionTaskConfig(BaseTaskConfig):
    """数据采集任务配置。"""

    n_nodes: int = 10
    max_collections: int = 5
    safe_dist: float = 10.0
    enable_fls: bool = True
    lambda_options: List[int] = field(default_factory=lambda: [4, 6, 9, 12])
    buffer_capacity: float = 5000.0
    collection_radius: float = 15.0
    frequency_khz: float = 20.0
    bandwidth: float = 1.0
    transmit_power: float = 9e-2
    target_selection_lambda: float = 0.05
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls", "dvl", "energy"]
    )


@dataclass
class TidalNavTaskConfig(BaseTaskConfig):
    """潮流导航任务配置。"""

    goal_threshold: float = 5.0
    max_goal_distance: float = 300.0
    spawn_distance_range: List[float] = field(default_factory=lambda: [50.0, 200.0])
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "fls", "dvl", "current", "energy"]
    )


@dataclass
class DepthTrackingTaskConfig(BaseTaskConfig):
    """深度跟踪任务配置。"""

    profile: str = "sinusoidal"  # constant / sinusoidal / step
    target_depth: float = -20.0  # constant 模式的目标深度
    depth_range: List[float] = field(default_factory=lambda: [-40.0, -5.0])
    amplitude: float = 10.0  # sinusoidal 振幅 (m)
    period_steps: int = 800  # sinusoidal 周期 (步数)
    step_interval: int = 400  # step 模式切换间隔 (步数)
    max_depth_error: float = 8.0  # 截断阈值 (m)
    hold_duration: int = 100  # constant 模式成功需保持步数
    spawn_x_range: List[float] = field(default_factory=lambda: [-50.0, 50.0])
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "fls", "dvl", "current", "energy"]
    )


@dataclass
class TargetTrackingTaskConfig(BaseTaskConfig):
    """动态目标追踪任务配置。"""

    target_distance: float = 12.0
    distance_tolerance: float = 4.0
    max_distance: float = 80.0
    hold_duration: int = 60
    lost_steps_limit: int = 40
    spawn_radius: float = 25.0
    target_depth_range: List[float] = field(default_factory=lambda: [-35.0, -10.0])
    target_speed: float = 1.0
    max_target_speed: float = 1.5
    motion_pattern: str = "patrol"
    heading_noise_std: float = 0.08
    turn_rate: float = 0.2
    vertical_rate: float = 0.08
    target_collision_distance: float = 2.5
    azimuth_tolerance_deg: float = 30.0
    elevation_tolerance_deg: float = 20.0
    enable_fls: bool = True
    enable_usbl: bool = True
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "current", "fls", "dvl", "energy"]
    )


@dataclass
class WaypointNavTaskConfig(BaseTaskConfig):
    """航点导航任务配置。"""

    n_waypoints: int = 5
    waypoint_threshold: float = 10.0
    max_leg_distance: float = 150.0
    leg_distance_range: List[float] = field(default_factory=lambda: [30.0, 80.0])
    depth_range: List[float] = field(default_factory=lambda: [-50.0, -5.0])
    observe_components: List[str] = field(
        default_factory=lambda: ["vehicle", "fls", "dvl", "current", "energy"]
    )


# ---------------------------------------------------------------------------
# 注册表 & 工厂
# ---------------------------------------------------------------------------

TASK_CONFIG_REGISTRY: Dict[str, type] = {
    "path_following": PathFollowingTaskConfig,
    "hover": HoverTaskConfig,
    "docking": DockingTaskConfig,
    "trajectory_tracking": TrajectoryTrackingTaskConfig,
    "data_collection": DataCollectionTaskConfig,
    "terrain_following": TerrainFollowingTaskConfig,
    "tidal_nav": TidalNavTaskConfig,
    "waypoint_nav": WaypointNavTaskConfig,
    "depth_tracking": DepthTrackingTaskConfig,
    "target_tracking": TargetTrackingTaskConfig,
}


def resolve_task_config(task: str, data: Dict[str, Any]) -> BaseTaskConfig:
    """根据 task 名称分发到正确的 TaskConfig 子类。"""
    cls = TASK_CONFIG_REGISTRY.get(task, BaseTaskConfig)
    return cls.from_dict(data)


__all__ = [
    "PathConfig",
    "ObstacleConfig",
    "BaseTaskConfig",
    "PathFollowingTaskConfig",
    "HoverTaskConfig",
    "DockingTaskConfig",
    "TrajectoryTrackingTaskConfig",
    "DataCollectionTaskConfig",
    "TerrainFollowingTaskConfig",
    "TidalNavTaskConfig",
    "WaypointNavTaskConfig",
    "DepthTrackingTaskConfig",
    "TargetTrackingTaskConfig",
    "TASK_CONFIG_REGISTRY",
    "resolve_task_config",
]
