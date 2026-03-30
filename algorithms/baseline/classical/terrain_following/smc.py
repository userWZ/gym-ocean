"""
滑模控制器 (Sliding Mode Control, SMC) 用于地形跟踪。

实现鲁棒滑模控制器，作为 Safe RL 的传统方法基线。

核心思想：
1. 设计滑模面使系统状态收敛到期望值
2. 使用符号函数（或边界层）驱动系统到滑模面
3. 滑模面上系统对干扰具有强鲁棒性

参考文献：
- Slotine & Li (1991) Applied Nonlinear Control
- Zhang et al. (2018) "SMC-based path following control for AUVs"
- Lapierre & Jouvencel (2008) "Robust nonlinear path following for AUVs"

Author: Wang Zihao
Date: 2026-01-04
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


@dataclass
class SMCParams:
    """滑模控制参数。"""
    
    # 滑模面参数
    lambda_s: float = 1.0  # 滑模面斜率
    
    # 控制增益
    k_s: float = 1.0       # 切换增益
    eta: float = 0.1       # 到达律增益
    
    # 边界层（用于消除抖振）
    phi: float = 0.1       # 边界层厚度
    
    # 输出限制
    output_min: float = -1.0
    output_max: float = 1.0


class SMCController:
    """
    单输入单输出滑模控制器。
    
    滑模面设计: s = ė + λ * e
    控制律: u = -k_s * sat(s/φ) - η * s
    """
    
    def __init__(self, params: SMCParams, dt: float = 0.1):
        """
        初始化 SMC 控制器。
        
        Args:
            params: SMC 参数
            dt: 控制周期
        """
        self.params = params
        self.dt = dt
        
        # 状态
        self._last_error = 0.0
        self._initialized = False
    
    def reset(self) -> None:
        """重置控制器状态。"""
        self._last_error = 0.0
        self._initialized = False
    
    def compute(self, error: float, error_dot: Optional[float] = None) -> float:
        """
        计算 SMC 控制输出。
        
        Args:
            error: 当前误差
            error_dot: 误差导数（可选，若不提供则数值计算）
        
        Returns:
            控制输出
        """
        # 计算误差导数
        if error_dot is None:
            if self._initialized:
                error_dot = (error - self._last_error) / self.dt
            else:
                error_dot = 0.0
                self._initialized = True
        
        self._last_error = error
        
        # 滑模面
        s = error_dot + self.params.lambda_s * error
        
        # 饱和函数（边界层内线性，外饱和）
        sat_s = self._saturation(s / self.params.phi)
        
        # 控制律
        u = -self.params.k_s * sat_s - self.params.eta * s
        
        return np.clip(u, self.params.output_min, self.params.output_max)
    
    def _saturation(self, x: float) -> float:
        """饱和函数（边界层）。"""
        if x > 1.0:
            return 1.0
        elif x < -1.0:
            return -1.0
        else:
            return x


class AdaptiveSMC:
    """
    自适应滑模控制器。
    
    具有不确定性估计和自适应增益调整。
    """
    
    def __init__(
        self,
        params: SMCParams,
        adapt_rate: float = 0.1,
        dt: float = 0.1,
    ):
        """
        初始化自适应 SMC。
        
        Args:
            params: 基础 SMC 参数
            adapt_rate: 自适应增益调整率
            dt: 控制周期
        """
        self.base_params = params
        self.adapt_rate = adapt_rate
        self.dt = dt
        
        # 自适应增益
        self._k_adapt = params.k_s
        
        # 状态
        self._last_error = 0.0
        self._last_s = 0.0
        self._initialized = False
    
    def reset(self) -> None:
        """重置控制器状态。"""
        self._k_adapt = self.base_params.k_s
        self._last_error = 0.0
        self._last_s = 0.0
        self._initialized = False
    
    def compute(self, error: float, error_dot: Optional[float] = None) -> float:
        """
        计算自适应 SMC 控制输出。
        
        Args:
            error: 当前误差
            error_dot: 误差导数（可选）
        
        Returns:
            控制输出
        """
        # 计算误差导数
        if error_dot is None:
            if self._initialized:
                error_dot = (error - self._last_error) / self.dt
            else:
                error_dot = 0.0
                self._initialized = True
        
        self._last_error = error
        
        # 滑模面
        s = error_dot + self.base_params.lambda_s * error
        
        # 自适应增益更新
        # 如果 s 变大，增加增益
        if self._initialized:
            s_dot = (s - self._last_s) / self.dt
            if abs(s) > self.base_params.phi and s * self._last_s > 0:
                # 滑模面方向未改变且距离大，增加增益
                self._k_adapt += self.adapt_rate * abs(s)
            else:
                # 缓慢降低增益
                self._k_adapt = max(
                    self.base_params.k_s,
                    self._k_adapt - 0.01 * self.adapt_rate
                )
        
        self._last_s = s
        
        # 限制自适应增益
        self._k_adapt = np.clip(self._k_adapt, 0.5, 5.0)
        
        # 控制律
        sat_s = self._saturation(s / self.base_params.phi)
        u = -self._k_adapt * sat_s - self.base_params.eta * s
        
        return np.clip(u, self.base_params.output_min, self.base_params.output_max)
    
    def _saturation(self, x: float) -> float:
        """饱和函数。"""
        return np.clip(x, -1.0, 1.0)


class TerrainFollowingSMC:
    """
    地形跟踪滑模控制器。
    
    组合多个 SMC 通道实现地形跟踪：
    - 航向通道：跟踪路径方向
    - 高度通道：跟踪离底高度
    - （可选）速度通道：维持巡航速度
    
    使用示例：
        >>> controller = TerrainFollowingSMC(
        ...     target_clearance=10.0,
        ...     max_pitch=0.3,
        ... )
        >>> controller.reset()
        >>> 
        >>> action = controller.compute_action(
        ...     position=vehicle_position,
        ...     velocity=vehicle_velocity,
        ...     attitude=vehicle_attitude,
        ...     clearance=current_clearance,
        ...     desired_heading=desired_heading,
        ... )
    """
    
    def __init__(
        self,
        # 目标
        target_clearance: float = 10.0,
        max_pitch: float = 0.3,
        
        # 航向 SMC 参数
        heading_params: Optional[SMCParams] = None,
        
        # 俯仰/高度 SMC 参数
        altitude_params: Optional[SMCParams] = None,
        
        # 使用自适应 SMC
        use_adaptive: bool = False,
        adapt_rate: float = 0.1,
        
        # 控制周期
        dt: float = 0.1,
    ):
        """
        初始化地形跟踪 SMC。
        
        Args:
            target_clearance: 目标离底高度 (m)
            max_pitch: 最大俯仰角 (rad)
            heading_params: 航向 SMC 参数
            altitude_params: 高度 SMC 参数
            use_adaptive: 是否使用自适应 SMC
            adapt_rate: 自适应增益率
            dt: 控制周期
        """
        self.target_clearance = target_clearance
        self.max_pitch = max_pitch
        self.dt = dt
        
        # 默认参数
        if heading_params is None:
            heading_params = SMCParams(
                lambda_s=1.5,
                k_s=1.2,
                eta=0.15,
                phi=0.1,
            )
        
        if altitude_params is None:
            altitude_params = SMCParams(
                lambda_s=1.0,
                k_s=1.0,
                eta=0.1,
                phi=0.15,
            )
        
        # 创建控制器
        if use_adaptive:
            self.heading_smc = AdaptiveSMC(heading_params, adapt_rate, dt)
            self.altitude_smc = AdaptiveSMC(altitude_params, adapt_rate, dt)
        else:
            self.heading_smc = SMCController(heading_params, dt)
            self.altitude_smc = SMCController(altitude_params, dt)
        
        # 状态
        self._last_clearance = target_clearance
    
    def reset(self) -> None:
        """重置所有控制器。"""
        self.heading_smc.reset()
        self.altitude_smc.reset()
        self._last_clearance = self.target_clearance
    
    def compute_action(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        attitude: np.ndarray,
        clearance: float,
        desired_heading: float,
        terrain_gradient: float = 0.0,
    ) -> np.ndarray:
        """
        计算控制动作。
        
        Args:
            position: 当前位置 [x, y, z]
            velocity: 当前速度 [u, v, w]
            attitude: 当前姿态 [roll, pitch, yaw]
            clearance: 当前离底高度
            desired_heading: 期望航向
            terrain_gradient: 地形梯度
        
        Returns:
            action: [俯仰舵, 方向舵] 控制量，范围 [-1, 1]
        """
        current_heading = attitude[2]  # yaw
        current_pitch = attitude[1]    # pitch
        
        # 1. 航向控制
        heading_error = self._normalize_angle(desired_heading - current_heading)
        heading_rate = velocity[5] if len(velocity) > 5 else 0.0  # r (yaw rate)
        rudder = self.heading_smc.compute(heading_error, -heading_rate)
        
        # 2. 高度控制
        # 高度误差（正值表示需要下潜）
        altitude_error = self.target_clearance - clearance
        
        # 高度变化率（数值微分）
        clearance_rate = (clearance - self._last_clearance) / self.dt
        self._last_clearance = clearance
        
        # 期望俯仰角
        desired_pitch = self._compute_desired_pitch(
            altitude_error, clearance_rate, terrain_gradient
        )
        
        # 俯仰误差
        pitch_error = desired_pitch - current_pitch
        pitch_rate = velocity[4] if len(velocity) > 4 else 0.0  # q (pitch rate)
        elevator = self.altitude_smc.compute(pitch_error, -pitch_rate)
        
        return np.array([elevator, rudder], dtype=np.float32)
    
    def _compute_desired_pitch(
        self,
        altitude_error: float,
        clearance_rate: float,
        terrain_gradient: float,
    ) -> float:
        """
        计算期望俯仰角。
        
        基于高度误差和地形梯度。
        """
        # 基于高度误差的比例控制
        pitch_from_error = -0.1 * altitude_error
        
        # 地形梯度前馈
        pitch_from_gradient = -0.2 * terrain_gradient
        
        # 组合
        desired_pitch = pitch_from_error + pitch_from_gradient
        
        return np.clip(desired_pitch, -self.max_pitch, self.max_pitch)
    
    def _normalize_angle(self, angle: float) -> float:
        """归一化角度到 [-π, π]。"""
        while angle > np.pi:
            angle -= 2 * np.pi
        while angle < -np.pi:
            angle += 2 * np.pi
        return angle
    
    def get_info(self) -> Dict[str, Any]:
        """获取控制器状态信息。"""
        info = {
            'target_clearance': self.target_clearance,
            'last_clearance': self._last_clearance,
        }
        
        # 自适应增益（如果使用）
        if hasattr(self.heading_smc, '_k_adapt'):
            info['heading_k_adapt'] = self.heading_smc._k_adapt
            info['altitude_k_adapt'] = self.altitude_smc._k_adapt
        
        return info


class IntegralSMC:
    """
    积分滑模控制器。
    
    在滑模面中加入积分项以消除稳态误差：
    s = ė + λ₁*e + λ₀*∫e dt
    """
    
    def __init__(
        self,
        lambda_1: float = 1.0,   # 比例项系数
        lambda_0: float = 0.1,   # 积分项系数
        k_s: float = 1.0,        # 切换增益
        eta: float = 0.1,        # 到达律增益
        phi: float = 0.1,        # 边界层
        integral_limit: float = 10.0,
        dt: float = 0.1,
    ):
        self.lambda_1 = lambda_1
        self.lambda_0 = lambda_0
        self.k_s = k_s
        self.eta = eta
        self.phi = phi
        self.integral_limit = integral_limit
        self.dt = dt
        
        self._integral = 0.0
        self._last_error = 0.0
        self._initialized = False
    
    def reset(self) -> None:
        """重置控制器。"""
        self._integral = 0.0
        self._last_error = 0.0
        self._initialized = False
    
    def compute(self, error: float) -> float:
        """计算控制输出。"""
        # 积分
        self._integral += error * self.dt
        self._integral = np.clip(self._integral, -self.integral_limit, self.integral_limit)
        
        # 误差导数
        if self._initialized:
            error_dot = (error - self._last_error) / self.dt
        else:
            error_dot = 0.0
            self._initialized = True
        
        self._last_error = error
        
        # 积分滑模面
        s = error_dot + self.lambda_1 * error + self.lambda_0 * self._integral
        
        # 控制律
        sat_s = np.clip(s / self.phi, -1.0, 1.0)
        u = -self.k_s * sat_s - self.eta * s
        
        return np.clip(u, -1.0, 1.0)


def create_terrain_following_smc(
    config: Optional[Dict[str, Any]] = None,
) -> TerrainFollowingSMC:
    """
    创建地形跟踪 SMC 的便捷函数。
    
    Args:
        config: 配置字典
    
    Returns:
        TerrainFollowingSMC 实例
    """
    config = config or {}
    
    return TerrainFollowingSMC(
        target_clearance=config.get('target_clearance', 10.0),
        max_pitch=config.get('max_pitch', 0.3),
        use_adaptive=config.get('use_adaptive', False),
        adapt_rate=config.get('adapt_rate', 0.1),
        dt=config.get('dt', 0.1),
    )
