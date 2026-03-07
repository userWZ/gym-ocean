"""
LOS (Line-of-Sight) 导引 + PID 控制器。

实现基于 LOS 导引律的地形跟踪控制器，作为 Safe RL 的传统方法基线。

核心思想：
1. LOS 计算期望航向（水平面路径跟踪）
2. 离底高度控制器计算期望俯仰角
3. PID 跟踪期望航向和俯仰

参考文献：
- Breivik & Fossen (2005) "Guidance-based path following for AUVs"
- Fossen (2021) Handbook of Marine Craft Hydrodynamics and Motion Control
- Lekkas & Fossen (2014) "Integral LOS path following for curved paths"

Author: Wang Zihao
Date: 2026-01-04
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class PIDGains:
    """PID 增益参数。"""
    Kp: float = 1.0
    Ki: float = 0.0
    Kd: float = 0.0
    
    # 积分限制
    integral_limit: float = 10.0
    
    # 输出限制
    output_min: float = -1.0
    output_max: float = 1.0


class PIDController:
    """标准 PID 控制器。"""
    
    def __init__(self, gains: PIDGains, dt: float = 0.1):
        """
        初始化 PID 控制器。
        
        Args:
            gains: PID 增益
            dt: 控制周期
        """
        self.gains = gains
        self.dt = dt
        
        # 状态
        self._integral = 0.0
        self._last_error = 0.0
        self._initialized = False
    
    def reset(self) -> None:
        """重置控制器状态。"""
        self._integral = 0.0
        self._last_error = 0.0
        self._initialized = False
    
    def compute(self, error: float) -> float:
        """
        计算 PID 控制输出（含 anti-windup）。
        
        Args:
            error: 当前误差
        
        Returns:
            控制输出
        """
        p_term = self.gains.Kp * error
        
        if self._initialized:
            derivative = (error - self._last_error) / self.dt
        else:
            derivative = 0.0
            self._initialized = True
        d_term = self.gains.Kd * derivative
        
        self._last_error = error
        
        # Anti-windup: only integrate when output is not saturated,
        # or when the error would reduce the integral (back-calculation).
        candidate = p_term + self.gains.Ki * self._integral + d_term
        saturated_high = candidate >= self.gains.output_max
        saturated_low = candidate <= self.gains.output_min
        
        if not (saturated_high and error > 0) and not (saturated_low and error < 0):
            self._integral += error * self.dt
            self._integral = np.clip(
                self._integral,
                -self.gains.integral_limit,
                self.gains.integral_limit,
            )
        
        i_term = self.gains.Ki * self._integral
        output = p_term + i_term + d_term
        return np.clip(output, self.gains.output_min, self.gains.output_max)


class LOSGuidance:
    """
    Line-of-Sight 导引律。
    
    计算期望航向角以跟踪路径。
    """
    
    def __init__(
        self,
        lookahead_distance: float = 15.0,
        cross_track_gain: float = 0.1,
        integral_gain: float = 0.0,
    ):
        """
        初始化 LOS 导引。
        
        Args:
            lookahead_distance: 前视距离 (Δ)
            cross_track_gain: 横向误差增益
            integral_gain: 积分 LOS 增益（用于补偿海流）
        """
        self.delta = lookahead_distance
        self.k_ct = cross_track_gain
        self.k_i = integral_gain
        
        # 积分状态（用于 Integral LOS）
        self._integral_cross_track = 0.0
    
    def reset(self) -> None:
        """重置导引状态。"""
        self._integral_cross_track = 0.0
    
    def compute_desired_heading(
        self,
        position: np.ndarray,
        path_tangent: np.ndarray,
        cross_track_error: float,
        dt: float = 0.1,
    ) -> float:
        """
        计算期望航向角。
        
        基于 LOS 导引律：
        χ_d = χ_p - arctan(e_ct / Δ) - arctan(k_i * ∫e_ct dt)
        
        Args:
            position: 当前位置 [x, y, z]
            path_tangent: 路径切向量 [tx, ty, tz]
            cross_track_error: 横向误差（正值表示在路径右侧）
            dt: 时间步长
        
        Returns:
            期望航向角 (rad)
        """
        # 路径方向（水平面）
        path_heading = np.arctan2(path_tangent[1], path_tangent[0])
        
        # 基本 LOS 校正
        los_correction = -np.arctan2(cross_track_error, self.delta)
        
        # 积分 LOS 校正（补偿海流）
        if self.k_i > 0:
            self._integral_cross_track += cross_track_error * dt
            self._integral_cross_track = np.clip(
                self._integral_cross_track, -100.0, 100.0
            )
            integral_correction = -np.arctan2(
                self.k_i * self._integral_cross_track, self.delta
            )
        else:
            integral_correction = 0.0
        
        # 期望航向
        desired_heading = path_heading + los_correction + integral_correction
        
        # 归一化到 [-π, π]
        while desired_heading > np.pi:
            desired_heading -= 2 * np.pi
        while desired_heading < -np.pi:
            desired_heading += 2 * np.pi
        
        return desired_heading


class AltitudeController:
    """
    高度/离底高度控制器。
    
    控制 AUV 保持与海底的目标距离。
    """
    
    def __init__(
        self,
        target_clearance: float = 10.0,
        max_pitch: float = 0.3,  # rad, ~17°
        gains: Optional[PIDGains] = None,
    ):
        """
        初始化高度控制器。
        
        Args:
            target_clearance: 目标离底高度 (m)
            max_pitch: 最大俯仰角 (rad)
            gains: PID 增益
        """
        self.target_clearance = target_clearance
        self.max_pitch = max_pitch
        
        if gains is None:
            gains = PIDGains(Kp=0.1, Ki=0.01, Kd=0.05)
        
        self.pid = PIDController(gains)
    
    def reset(self) -> None:
        """重置控制器。"""
        self.pid.reset()
    
    def compute_desired_pitch(
        self,
        clearance: float,
        velocity: float = 1.0,
    ) -> float:
        """
        计算期望俯仰角。
        
        Args:
            clearance: 当前离底高度 (m)
            velocity: 当前速度 (m/s)，用于前馈
        
        Returns:
            期望俯仰角 (rad)
        """
        # 高度误差（正值表示需要下潜）
        altitude_error = self.target_clearance - clearance
        
        # 限制误差范围
        altitude_error = np.clip(altitude_error, -20.0, 20.0)
        
        # PID 计算
        pitch = self.pid.compute(altitude_error)
        
        # 限制俯仰角
        return np.clip(pitch, -self.max_pitch, self.max_pitch)


class LOSPIDController:
    """
    LOS 导引 + PID 地形跟踪控制器。
    
    组合 LOS 导引律和 PID 控制器实现地形跟踪。
    
    使用示例：
        >>> controller = LOSPIDController(
        ...     lookahead_distance=15.0,
        ...     target_clearance=10.0,
        ... )
        >>> controller.reset()
        >>> 
        >>> # 在环境循环中
        >>> action = controller.compute_action(
        ...     position=vehicle_position,
        ...     velocity=vehicle_velocity,
        ...     attitude=vehicle_attitude,
        ...     clearance=current_clearance,
        ...     path=path,
        ...     progress=current_progress,
        ... )
    """
    
    def __init__(
        self,
        # LOS 参数
        lookahead_distance: float = 15.0,
        cross_track_gain: float = 0.1,
        integral_los_gain: float = 0.01,
        
        # 高度控制参数
        target_clearance: float = 10.0,
        max_pitch: float = 0.3,
        
        # 航向 PID
        heading_gains: Optional[PIDGains] = None,
        
        # 俯仰 PID
        pitch_gains: Optional[PIDGains] = None,
        
        # 离底高度 PID
        altitude_gains: Optional[PIDGains] = None,
        
        # 控制周期
        dt: float = 0.1,
    ):
        """
        初始化 LOS-PID 控制器。
        
        Args:
            lookahead_distance: LOS 前视距离
            cross_track_gain: 横向误差增益
            integral_los_gain: 积分 LOS 增益
            target_clearance: 目标离底高度
            max_pitch: 最大俯仰角
            heading_gains: 航向 PID 增益
            pitch_gains: 俯仰 PID 增益
            altitude_gains: 高度 PID 增益
            dt: 控制周期
        """
        self.dt = dt
        
        # LOS 导引
        self.los = LOSGuidance(
            lookahead_distance=lookahead_distance,
            cross_track_gain=cross_track_gain,
            integral_gain=integral_los_gain,
        )
        
        # 高度控制器
        self.altitude_controller = AltitudeController(
            target_clearance=target_clearance,
            max_pitch=max_pitch,
            gains=altitude_gains or PIDGains(Kp=0.1, Ki=0.01, Kd=0.05),
        )
        
        if heading_gains is None:
            heading_gains = PIDGains(Kp=1.0, Ki=0.02, Kd=0.2, integral_limit=1.0)
        self.heading_pid = PIDController(heading_gains, dt)
        
        if pitch_gains is None:
            pitch_gains = PIDGains(Kp=0.6, Ki=0.01, Kd=0.3, integral_limit=0.5)
        self.pitch_pid = PIDController(pitch_gains, dt)
        
        # 状态
        self._desired_heading = 0.0
        self._desired_pitch = 0.0
    
    def reset(self) -> None:
        """重置所有控制器状态。"""
        self.los.reset()
        self.altitude_controller.reset()
        self.heading_pid.reset()
        self.pitch_pid.reset()
        self._desired_heading = 0.0
        self._desired_pitch = 0.0
    
    def compute_action(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        attitude: np.ndarray,
        clearance: float,
        path,  # QPMI path object
        progress: float,
        terrain_gradient: float = 0.0,
    ) -> np.ndarray:
        """
        计算控制动作。
        
        Args:
            position: 当前位置 [x, y, z]
            velocity: 当前速度 [u, v, w]
            attitude: 当前姿态 [roll, pitch, yaw]
            clearance: 当前离底高度
            path: 路径对象（需要支持 evaluate 和 get_tangent）
            progress: 路径进度 (0-1)
            terrain_gradient: 地形梯度（可选，用于前馈）
        
        Returns:
            action: [俯仰舵, 方向舵] 控制量，范围 [-1, 1]
        """
        # 1. 获取路径信息
        path_point = path.evaluate(progress)
        path_tangent = path.get_tangent(progress)
        
        # 2. 计算横向误差
        cross_track_error = self._compute_cross_track_error(
            position[:2], path_point[:2], path_tangent[:2]
        )
        
        # 3. LOS 计算期望航向
        self._desired_heading = self.los.compute_desired_heading(
            position, path_tangent, cross_track_error, self.dt
        )
        
        # 4. 高度控制计算期望俯仰
        speed = np.linalg.norm(velocity[:3])
        self._desired_pitch = self.altitude_controller.compute_desired_pitch(
            clearance, speed
        )
        
        # 5. 考虑地形梯度的前馈（可选）
        if terrain_gradient > 0:
            # 在上坡时增加俯仰角
            gradient_feedforward = -0.1 * terrain_gradient
            self._desired_pitch += gradient_feedforward
            self._desired_pitch = np.clip(
                self._desired_pitch,
                -self.altitude_controller.max_pitch,
                self.altitude_controller.max_pitch
            )
        
        # 6. PID 跟踪期望航向和俯仰
        current_heading = attitude[2]  # yaw
        current_pitch = attitude[1]    # pitch
        
        heading_error = self._normalize_angle(self._desired_heading - current_heading)
        pitch_error = self._desired_pitch - current_pitch
        
        rudder = self.heading_pid.compute(heading_error)
        elevator = self.pitch_pid.compute(pitch_error)
        
        return np.array([elevator, rudder], dtype=np.float32)
    
    def _compute_cross_track_error(
        self,
        position: np.ndarray,
        path_point: np.ndarray,
        path_tangent: np.ndarray,
    ) -> float:
        """计算横向误差。"""
        # 位置到路径点的向量
        pos_to_path = path_point - position
        
        # 归一化切向量
        tangent_norm = path_tangent / (np.linalg.norm(path_tangent) + 1e-6)
        
        # 横向误差 = 叉积的 z 分量（二维）
        cross_track = pos_to_path[0] * tangent_norm[1] - pos_to_path[1] * tangent_norm[0]
        
        return cross_track
    
    def _normalize_angle(self, angle: float) -> float:
        """归一化角度到 [-π, π]。"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def get_info(self) -> Dict[str, Any]:
        """获取控制器状态信息。"""
        return {
            'desired_heading': self._desired_heading,
            'desired_pitch': self._desired_pitch,
            'heading_integral': self.heading_pid._integral,
            'pitch_integral': self.pitch_pid._integral,
            'altitude_integral': self.altitude_controller.pid._integral,
        }


def create_los_pid_controller(
    config: Optional[Dict[str, Any]] = None,
) -> LOSPIDController:
    """
    创建 LOS-PID 控制器的便捷函数。
    
    Args:
        config: 配置字典
    
    Returns:
        LOSPIDController 实例
    """
    config = config or {}
    
    return LOSPIDController(
        lookahead_distance=config.get('lookahead_distance', 15.0),
        cross_track_gain=config.get('cross_track_gain', 0.1),
        integral_los_gain=config.get('integral_los_gain', 0.01),
        target_clearance=config.get('target_clearance', 10.0),
        max_pitch=config.get('max_pitch', 0.3),
        dt=config.get('dt', 0.1),
    )
