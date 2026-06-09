"""
轨迹生成模块。

包含：
- Trajectory: 时间参数化轨迹 p_d(t)，由解析函数定义
- TrajectoryConfig: 轨迹生成配置
- generate_trajectory(): 根据配置生成轨迹

支持的轨迹类型：
- helix: 螺旋下潜/上升
- figure8: 水平 8 字形 (Lissajous)
- lawnmower: 锯齿形覆盖
- sinusoidal: 正弦蛇形路径
- straight: 等速直线（baseline）

与路径跟踪不同，轨迹跟踪的参考点由“时间 t”决定，而不是由 AUV 在路径上的
最近投影决定。因此 Trajectory 必须同时提供 position/velocity/acceleration，
方便 reward、观测和期望姿态从同一时间参数获得一致参考。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

import numpy as np


class Trajectory:
    """
    时间参数化轨迹 p_d(t)。

    由三个解析函数直接定义 position(t) / velocity(t) / acceleration(t)。
    """

    def __init__(
        self,
        pos_fn: Callable[[float], np.ndarray],
        vel_fn: Callable[[float], np.ndarray],
        acc_fn: Callable[[float], np.ndarray],
        duration: float,
    ):
        # 三个函数均应接受标量 t 并返回 3D numpy 向量；这里不关心具体轨迹类型。
        self._pos_fn = pos_fn
        self._vel_fn = vel_fn
        self._acc_fn = acc_fn
        self._duration = duration
        self._length: Optional[float] = None

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def start_time(self) -> float:
        return 0.0

    @property
    def end_time(self) -> float:
        return self._duration

    def position(self, t: float) -> np.ndarray:
        """期望位置 p_d(t) → [x, y, z]。"""
        # 所有查询都 clip 到有效时间区间，避免 episode 末尾越界采样。
        t = np.clip(t, 0, self._duration)
        return np.asarray(self._pos_fn(t), dtype=np.float64)

    def velocity(self, t: float) -> np.ndarray:
        """期望速度 v_d(t) → [vx, vy, vz]（世界系）。"""
        # velocity 用于构造期望 heading/pitch，也是 tracking reward 的参考速度。
        t = np.clip(t, 0, self._duration)
        return np.asarray(self._vel_fn(t), dtype=np.float64)

    def acceleration(self, t: float) -> np.ndarray:
        """期望加速度 a_d(t) → [ax, ay, az]。"""
        # 目前多数 env 不直接使用 acceleration，但保留接口便于控制器/PINN 扩展。
        t = np.clip(t, 0, self._duration)
        return np.asarray(self._acc_fn(t), dtype=np.float64)

    def __call__(self, t: float) -> np.ndarray:
        return self.position(t)

    def attitude(self, t: float) -> np.ndarray:
        """从速度向量推导 [roll, pitch, yaw]。"""
        v = self.velocity(t)
        speed = np.linalg.norm(v)
        if speed < 1e-6:
            # 速度退化时无法定义航向，返回零姿态作为稳定 fallback。
            return np.array([0.0, 0.0, 0.0])
        yaw = np.arctan2(v[1], v[0])
        pitch = np.arctan2(-v[2], np.sqrt(v[0] ** 2 + v[1] ** 2))
        return np.array([0.0, pitch, yaw])

    def get_direction_angles(self, t: float) -> Tuple[float, float]:
        """返回 (azimuth, elevation)。"""
        v = self.velocity(t)
        azimuth = float(np.arctan2(v[1], v[0]))
        elevation = float(np.arctan2(-v[2], np.sqrt(v[0] ** 2 + v[1] ** 2)))
        return azimuth, elevation

    def is_complete(self, t: float) -> bool:
        """判断时间参数是否到达轨迹终点。"""
        return t >= self._duration

    @property
    def length(self) -> float:
        """弧长（数值积分近似，带缓存）。"""
        if self._length is None:
            # 采样频率随 duration 增长，保证长轨迹的弧长估计不会过粗。
            n = max(int(self._duration * 10), 100)
            ts = np.linspace(0, self._duration, n)
            pts = np.array([self.position(t) for t in ts])
            self._length = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        return self._length

    def sample(self, n: int = 100) -> np.ndarray:
        """沿轨迹均匀采样 n 个点，返回 (n, 3) 数组。用于可视化等。"""
        ts = np.linspace(0, self._duration, n)
        return np.array([self.position(t) for t in ts])


@dataclass
class TrajectoryConfig:
    """轨迹生成配置。"""

    type: Literal["helix", "figure8", "lawnmower", "sinusoidal", "straight"] = "sinusoidal"
    cruise_speed: float = 1.5
    duration: float = 120.0
    depth_range: Tuple[float, float] = (-15.0, -5.0)
    spread: float = 100.0
    n_laps: int = 1
    amplitude: float = 30.0
    start_position: Optional[Tuple[float, float, float]] = None
    randomness: float = 0.2
    seed: Optional[int] = None

    @classmethod
    def from_dict(cls, data) -> "TrajectoryConfig":
        """从 dict/TrajectoryConfig/None 容错构造配置对象。"""
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if isinstance(data, dict):
            # YAML 里可能包含额外字段；这里只保留 dataclass 已声明字段。
            known = {f.name for f in __import__("dataclasses").fields(cls)}
            return cls(**{k: v for k, v in data.items() if k in known})
        return cls()


def generate_trajectory(
    config: TrajectoryConfig,
    terrain=None,
    rng: Optional[np.random.Generator] = None,
) -> Trajectory:
    """
    根据配置生成 Trajectory 对象。

    Args:
        config: 轨迹配置
        terrain: 可选的 Terrain 对象（用于地形约束）
        rng: 可选随机数生成器；未提供时回退到 config.seed

    Returns:
        Trajectory（Trajectory 子类），position/velocity/acceleration 均由解析公式定义
    """
    generators = {
        "helix": _build_helix,
        "figure8": _build_figure8,
        "lawnmower": _build_lawnmower,
        "sinusoidal": _build_sinusoidal,
        "straight": _build_straight,
    }
    build_fn = generators.get(config.type)
    if build_fn is None:
        raise ValueError(
            f"Unknown trajectory type: {config.type}. " f"Available: {list(generators.keys())}"
        )

    if rng is None:
        # 优先使用调用方传入的 env.np_random；缺省时才使用 config.seed。
        rng = np.random.default_rng(config.seed)
    return build_fn(config, rng, terrain)


# ══════════════════════════════════════════════════════════════════════════
# 螺旋轨迹
# ══════════════════════════════════════════════════════════════════════════


def _build_helix(
    cfg: TrajectoryConfig,
    rng: np.random.Generator,
    terrain,
) -> Trajectory:
    """
    螺旋轨迹。AUV 沿圆柱螺旋线运动，同时匀速下潜/上升。

    参数方程（t ∈ [0, T]）：
        x(t) = x0 + R cos(ω t)
        y(t) = y0 + R sin(ω t)
        z(t) = z0 + (z1 - z0) * t / T
    """
    R = cfg.spread / 4
    z0, z1 = cfg.depth_range
    T = cfg.duration
    # omega 由圈数和总时长决定，dz 是 z 方向常速度。
    omega = 2.0 * np.pi * cfg.n_laps / T
    dz = (z1 - z0) / T

    x0, y0, z_start = cfg.start_position or (0.0, 0.0, z0)

    def pos(t):
        # z_start 使用 start_position 中的 z，而不是强制 depth_range[0]。
        return np.array(
            [
                x0 + R * np.cos(omega * t),
                y0 + R * np.sin(omega * t),
                z_start + dz * t,
            ]
        )

    def vel(t):
        return np.array(
            [
                -R * omega * np.sin(omega * t),
                R * omega * np.cos(omega * t),
                dz,
            ]
        )

    def acc(t):
        return np.array(
            [
                -R * omega**2 * np.cos(omega * t),
                -R * omega**2 * np.sin(omega * t),
                0.0,
            ]
        )

    return Trajectory(pos, vel, acc, T)


# ══════════════════════════════════════════════════════════════════════════
# 8 字形轨迹 (Lissajous 1:2)
# ══════════════════════════════════════════════════════════════════════════


def _build_figure8(
    cfg: TrajectoryConfig,
    rng: np.random.Generator,
    terrain,
) -> Trajectory:
    """
    水平 8 字形轨迹（Lissajous 曲线 freq_x : freq_y = 1 : 2）。

    参数方程（t ∈ [0, T]）：
        x(t) = x0 + a sin(ω t)
        y(t) = y0 + b sin(2 ω t)
        z(t) = z0 + δz sin(ω t)
    """
    a = cfg.spread / 3
    b = cfg.amplitude / 2 if cfg.amplitude > 0 else cfg.spread / 4
    T = cfg.duration
    # x/y 频率比 1:2 形成水平 8 字，z 只做小幅同步摆动。
    omega = 2.0 * np.pi * cfg.n_laps / T

    x0, y0, z0 = cfg.start_position or (0.0, 0.0, np.mean(cfg.depth_range))
    dz = (cfg.depth_range[1] - cfg.depth_range[0]) * 0.1

    def pos(t):
        return np.array(
            [
                x0 + a * np.sin(omega * t),
                y0 + b * np.sin(2 * omega * t),
                z0 + dz * np.sin(omega * t),
            ]
        )

    def vel(t):
        return np.array(
            [
                a * omega * np.cos(omega * t),
                b * 2 * omega * np.cos(2 * omega * t),
                dz * omega * np.cos(omega * t),
            ]
        )

    def acc(t):
        return np.array(
            [
                -a * omega**2 * np.sin(omega * t),
                -b * 4 * omega**2 * np.sin(2 * omega * t),
                -dz * omega**2 * np.sin(omega * t),
            ]
        )

    return Trajectory(pos, vel, acc, T)


# ══════════════════════════════════════════════════════════════════════════
# 正弦蛇形轨迹
# ══════════════════════════════════════════════════════════════════════════


def _build_sinusoidal(
    cfg: TrajectoryConfig,
    rng: np.random.Generator,
    terrain,
) -> Trajectory:
    """
    正弦蛇形轨迹。AUV 沿 x 方向匀速前进，y 方向正弦振荡。

    参数方程（t ∈ [0, T]）：
        x(t) = x0 + vx * t
        y(t) = y0 + A sin(ω t)
        z(t) = z0 + δz sin(0.5 ω t)
    """
    T = cfg.duration
    x0, y0, z0 = cfg.start_position or (0.0, 0.0, np.mean(cfg.depth_range))

    # spread/duration 决定 x 方向巡航速度；amplitude 决定横向摆幅。
    vx = cfg.spread / T
    A = cfg.amplitude
    omega = 2.0 * np.pi * cfg.n_laps / T
    dz = (cfg.depth_range[1] - cfg.depth_range[0]) * 0.15

    def pos(t):
        return np.array(
            [
                x0 + vx * t,
                y0 + A * np.sin(omega * t),
                z0 + dz * np.sin(0.5 * omega * t),
            ]
        )

    def vel(t):
        return np.array(
            [
                vx,
                A * omega * np.cos(omega * t),
                dz * 0.5 * omega * np.cos(0.5 * omega * t),
            ]
        )

    def acc(t):
        return np.array(
            [
                0.0,
                -A * omega**2 * np.sin(omega * t),
                -dz * 0.25 * omega**2 * np.sin(0.5 * omega * t),
            ]
        )

    return Trajectory(pos, vel, acc, T)


# ══════════════════════════════════════════════════════════════════════════
# 等速直线轨迹
# ══════════════════════════════════════════════════════════════════════════


def _build_straight(
    cfg: TrajectoryConfig,
    rng: np.random.Generator,
    terrain,
) -> Trajectory:
    """
    等速直线轨迹（baseline / sanity check）。

    参数方程（t ∈ [0, T]）：
        p(t) = p0 + v * t   (常速度，零加速度)
    """
    T = cfg.duration
    x0, y0, z0 = cfg.start_position or (0.0, 0.0, np.mean(cfg.depth_range))
    # straight 可在 randomness>0 时随机朝向，便于 sanity 时测试不同 heading。
    heading = rng.uniform(0, 2 * np.pi) if cfg.randomness > 0 else 0.0

    vx = cfg.cruise_speed * np.cos(heading)
    vy = cfg.cruise_speed * np.sin(heading)

    def pos(t):
        return np.array([x0 + vx * t, y0 + vy * t, z0])

    def vel(t):
        return np.array([vx, vy, 0.0])

    def acc(t):
        return np.zeros(3)

    return Trajectory(pos, vel, acc, T)


# ══════════════════════════════════════════════════════════════════════════
# 锯齿形覆盖轨迹
# ══════════════════════════════════════════════════════════════════════════


def _build_lawnmower(
    cfg: TrajectoryConfig,
    rng: np.random.Generator,
    terrain,
) -> Trajectory:
    """
    锯齿形（割草机）轨迹。由多段直线+转弯组成。

    由于锯齿形路径有尖角，不适合用单一解析函数表达——
    使用分段线性+圆弧过渡的 Trajectory 实现。
    """
    n_legs = max(cfg.n_laps * 2, 4)
    leg_length = cfg.spread
    leg_spacing = cfg.amplitude / max(n_legs - 1, 1)
    z_mean = np.mean(cfg.depth_range)
    x0, y0, _ = cfg.start_position or (0.0, 0.0, z_mean)
    speed = cfg.cruise_speed

    segments = []
    t_acc = 0.0

    for i in range(n_legs):
        # 偶数腿向前、奇数腿向后，形成覆盖式往返扫描。
        y_off = y0 + i * leg_spacing
        if i % 2 == 0:
            sx, ex = x0, x0 + leg_length
        else:
            sx, ex = x0 + leg_length, x0

        leg_dist = abs(ex - sx)
        leg_dt = leg_dist / speed
        segments.append(["leg", t_acc, t_acc + leg_dt, sx, ex, y_off, z_mean])
        t_acc += leg_dt

        if i < n_legs - 1:
            # 转弯段简化为横向直线过渡，acceleration 返回 0，适合作为 RL 参考轨迹。
            turn_dt = leg_spacing / speed
            y_next = y0 + (i + 1) * leg_spacing
            segments.append(["turn", t_acc, t_acc + turn_dt, ex, ex, y_off, y_next, z_mean])
            t_acc += turn_dt

    T = cfg.duration
    # 原始段时长由 cruise_speed 决定，再整体缩放到指定 duration。
    time_scale = T / t_acc if t_acc > 1e-9 else 1.0
    for seg in segments:
        seg[1] *= time_scale
        seg[2] *= time_scale

    def _find_segment(t):
        # 查找当前 t 所在分段；闭区间容忍浮点误差。
        for seg in segments:
            if seg[0] == "leg":
                _, ts, te, sx, ex, y, z = seg
                if ts <= t <= te + 1e-9:
                    return seg
            else:
                _, ts, te, *_ = seg
                if ts <= t <= te + 1e-9:
                    return seg
        return segments[-1]

    def pos(t):
        seg = _find_segment(t)
        if seg[0] == "leg":
            _, ts, te, sx, ex, y, z = seg
            frac = (t - ts) / max(te - ts, 1e-9)
            return np.array([sx + (ex - sx) * frac, y, z])
        else:
            # turn 分段保持 x 不变，只改变 y。
            _, ts, te, x, _, y_from, y_to, z = seg
            frac = (t - ts) / max(te - ts, 1e-9)
            return np.array([x, y_from + (y_to - y_from) * frac, z])

    def vel(t):
        seg = _find_segment(t)
        if seg[0] == "leg":
            _, ts, te, sx, ex, y, z = seg
            dt = max(te - ts, 1e-9)
            return np.array([(ex - sx) / dt, 0.0, 0.0])
        else:
            # 分段常速度模型，所以 acceleration 统一为零。
            _, ts, te, x, _, y_from, y_to, z = seg
            dt = max(te - ts, 1e-9)
            return np.array([0.0, (y_to - y_from) / dt, 0.0])

    def acc(t):
        return np.zeros(3)

    return Trajectory(pos, vel, acc, T)
