"""
PID Controller for Terrain Following task.

改进版控制策略：
1. 航点直接导航：计算当前位置到目标航点的方位角
2. 离底高度控制：PID 控制保持目标 clearance
3. 安全保护：紧急上升机制防止碰撞
4. 到达检测：接近目标航点时减速并切换
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple


def ssa(angle: float) -> float:
    """Smallest signed angle (wrap to [-pi, pi])."""
    return ((angle + np.pi) % (2 * np.pi)) - np.pi


class PID:
    """Simple PID controller with anti-windup and derivative filtering."""

    def __init__(self, Kp: float, Ki: float, Kd: float, dt: float = 0.1, alpha: float = 0.2):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self.dt = dt
        self.alpha = alpha  # 微分滤波系数

        self.integral = 0.0
        self.prev_error = 0.0
        self.filtered_derivative = 0.0
        self._output = 0.0

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.filtered_derivative = 0.0
        self._output = 0.0

    def compute(self, error: float, output_limit: float = 1.0) -> float:
        """Compute PID output with anti-windup and derivative filtering."""
        # Anti-windup: only accumulate if output not saturated
        if abs(self._output) < output_limit:
            self.integral += error * self.dt

        # Filtered derivative (低通滤波抑制噪声)
        raw_derivative = (error - self.prev_error) / self.dt
        self.filtered_derivative = (
            self.alpha * raw_derivative + 
            (1 - self.alpha) * self.filtered_derivative
        )
        self.prev_error = error

        # PID output
        self._output = (
            self.Kp * error + 
            self.Ki * self.integral + 
            self.Kd * self.filtered_derivative
        )

        return np.clip(self._output, -output_limit, output_limit)


class PIDController:
    """
    PID controller for Terrain Following task.
    
    改进版：
    1. 航点直接导航：计算到目标航点的方位角，不完全依赖 path_follower
    2. 离底高度控制：PID 控制保持目标 clearance
    3. 安全保护：当 clearance 接近危险值时触发紧急上升
    4. 到达检测：当接近目标点时减速

    Action space: [thrust, rudder, elevator]
        - thrust: [0, 1] forward thrust
        - rudder: [-1, 1] yaw control
        - elevator: [-1, 1] pitch/depth control (positive = pitch up)
    """

    def __init__(
        self,
        # Speed PID gains
        Kp_speed: float = 0.8,
        Ki_speed: float = 0.05,
        Kd_speed: float = 0.02,
        # Heading PID gains
        Kp_heading: float = 0.6,
        Ki_heading: float = 0.02,
        Kd_heading: float = 0.15,
        # Clearance PID gains (高度控制 - 主要模式)
        Kp_clearance: float = 0.5,
        Ki_clearance: float = 0.02,
        Kd_clearance: float = 0.2,
        # Safety parameters
        min_clearance: float = 4.0,  # 最小安全高度
        emergency_clearance: float = 3.0,  # 紧急上升触发高度
        # Waypoint navigation parameters
        waypoint_acceptance: float = 15.0,  # 航点接受半径（米）
        goal_slowdown_distance: float = 30.0,  # 开始减速的距离
        # Control mode
        use_path_pitch: bool = False,  # False: 用离底高度控制; True: 用路径俯仰控制
        # Time step
        dt: float = 0.1,
        # Base thrust
        base_thrust: float = 0.5,
    ):
        """
        Initialize PID controller for terrain following.

        Args:
            Kp_speed, Ki_speed, Kd_speed: Speed control PID gains
            Kp_heading, Ki_heading, Kd_heading: Heading control PID gains
            Kp_clearance, Ki_clearance, Kd_clearance: Clearance control gains
            min_clearance: 最小安全高度（米）
            emergency_clearance: 紧急上升触发高度（米）
            waypoint_acceptance: 航点接受半径（米）
            goal_slowdown_distance: 开始减速的距离（米）
            use_path_pitch: 是否使用路径俯仰控制（否则用离底高度控制）
            dt: Control time step
            base_thrust: Base thrust value
        """
        self.dt = dt
        self.base_thrust = base_thrust
        self.use_path_pitch = use_path_pitch
        self.min_clearance = min_clearance
        self.emergency_clearance = emergency_clearance
        self.waypoint_acceptance = waypoint_acceptance
        self.goal_slowdown_distance = goal_slowdown_distance

        # Create PID controllers
        self.speed_pid = PID(Kp_speed, Ki_speed, Kd_speed, dt)
        self.heading_pid = PID(Kp_heading, Ki_heading, Kd_heading, dt)
        self.clearance_pid = PID(Kp_clearance, Ki_clearance, Kd_clearance, dt)
        
        # Pitch PID for path following mode (备用)
        self.pitch_pid = PID(0.3, 0.01, 0.1, dt)
        
        # Internal waypoint tracking
        self._current_waypoint_idx = 0
        self._reached_goal = False

    def reset(self):
        """Reset controller state."""
        self.speed_pid.reset()
        self.heading_pid.reset()
        self.clearance_pid.reset()
        self.pitch_pid.reset()
        self._current_waypoint_idx = 0
        self._reached_goal = False

    def _get_target_waypoint(self, env) -> Tuple[np.ndarray, int, bool]:
        """
        获取当前目标航点。
        
        Returns:
            target: 目标位置 [x, y, z]
            idx: 当前航点索引
            is_final: 是否是最终目标
        """
        path = getattr(env, 'path', None) or getattr(env, '_path', None)
        waypoints = path.waypoints
        num_waypoints = len(waypoints)
        pos = env.vehicle.position
        
        # 检查是否已到达当前航点
        while self._current_waypoint_idx < num_waypoints - 1:
            current_wp = waypoints[self._current_waypoint_idx]
            dist_to_wp = np.linalg.norm(pos[:2] - current_wp[:2])  # XY 平面距离
            
            if dist_to_wp < self.waypoint_acceptance:
                # 到达当前航点，切换到下一个
                self._current_waypoint_idx += 1
            else:
                break
        
        # 获取目标航点
        target = waypoints[self._current_waypoint_idx]
        is_final = (self._current_waypoint_idx >= num_waypoints - 1)
        
        return target, self._current_waypoint_idx, is_final

    def _compute_heading_to_target(self, pos: np.ndarray, target: np.ndarray, 
                                   current_heading: float) -> float:
        """
        计算到目标点的航向误差。
        
        Args:
            pos: 当前位置 [x, y, z]
            target: 目标位置 [x, y, z]
            current_heading: 当前航向 (radians)
            
        Returns:
            heading_error: 航向误差 (radians), 正值表示需要左转
        """
        # 计算目标方位角 (NED 坐标系)
        dx = target[0] - pos[0]
        dy = target[1] - pos[1]
        target_heading = np.arctan2(dy, dx)
        
        # 计算航向误差
        heading_error = ssa(current_heading - target_heading)
        
        return heading_error

    def compute_action(self, env) -> np.ndarray:
        """
        Compute control action based on current environment state.

        Args:
            env: TerrainFollowingEnv instance

        Returns:
            action: [thrust, rudder, elevator] in valid ranges
        """
        pos = env.vehicle.position
        heading = env.vehicle.heading
        
        # 获取目标航点和目标信息
        target, wp_idx, is_final = self._get_target_waypoint(env)
        path = getattr(env, 'path', None) or getattr(env, '_path', None)
        goal = path.waypoints[-1]
        dist_to_goal = np.linalg.norm(pos[:2] - goal[:2])
        dist_to_target = np.linalg.norm(pos[:2] - target[:2])
        
        # 检查是否已到达终点
        if is_final and dist_to_goal < 5.0:
            self._reached_goal = True
        
        # 获取离底高度信息
        clearance = self._get_clearance(env)
        target_clearance = getattr(env, '_target_clearance', 8.0)

        # --- Compute control outputs ---

        # 1. Thrust: 根据到目标距离调整
        if self._reached_goal:
            # 已到达终点，停止
            thrust = 0.0
        elif dist_to_goal < self.goal_slowdown_distance:
            # 接近终点，减速
            slow_factor = dist_to_goal / self.goal_slowdown_distance
            thrust = np.clip(self.base_thrust * slow_factor, 0.1, self.base_thrust)
        else:
            # Speed -> thrust adjustment
            target_speed = getattr(env, '_target_speed', 1.5)
            current_speed = np.linalg.norm(env.vehicle.velocity)
            speed_error = np.clip((target_speed - current_speed) / 2.0, -1.0, 1.0)
            thrust_adj = self.speed_pid.compute(speed_error, output_limit=0.5)
            thrust = np.clip(self.base_thrust + thrust_adj, 0.0, 1.0)

        # 2. Rudder: 航向控制 - 直接指向目标航点
        heading_error = self._compute_heading_to_target(pos, target, heading)
        rudder = self.heading_pid.compute(heading_error, output_limit=1.0)

        # 3. Elevator: clearance/pitch control
        elevator = self._compute_elevator(env, clearance, target_clearance)

        return np.array([thrust, rudder, elevator], dtype=np.float32)

    def _compute_elevator(self, env, clearance: float, target_clearance: float) -> float:
        """
        计算 elevator 控制量。
        
        策略：
        1. 紧急模式：clearance < emergency_clearance → 全力上升
        2. 安全模式：clearance < min_clearance → 增强上升
        3. 正常模式：PID 控制跟踪目标高度
        """
        # 紧急上升：太接近海底
        if clearance < self.emergency_clearance:
            # 紧急上升：elevator = +1 (pitch up)
            return 1.0
        
        # 安全保护：接近危险区域
        if clearance < self.min_clearance:
            # 强制上升，但根据距离调整力度
            safety_factor = (self.min_clearance - clearance) / (self.min_clearance - self.emergency_clearance)
            safety_factor = np.clip(safety_factor, 0, 1)
            # 混合安全控制和正常控制
            safety_elevator = 0.8  # 安全上升量
            normal_elevator = self._compute_normal_elevator(env, clearance, target_clearance)
            return safety_factor * safety_elevator + (1 - safety_factor) * normal_elevator
        
        # 正常控制
        return self._compute_normal_elevator(env, clearance, target_clearance)

    def _compute_normal_elevator(self, env, clearance: float, target_clearance: float) -> float:
        """正常模式下的 elevator 控制。"""
        if self.use_path_pitch:
            # Fallback path pitch computation
            target = getattr(env, '_target_position', None)
            pos = env.vehicle.position
            pitch = getattr(env.vehicle, 'pitch', 0.0)
            if target is not None:
                dx = target[0] - pos[0]
                dy = target[1] - pos[1]
                dz = target[2] - pos[2]
                dist_xy = np.sqrt(dx**2 + dy**2) + 1e-8
                target_pitch = -np.arctan2(dz, dist_xy)
                pitch_error = target_pitch - pitch
                pitch_error = ((pitch_error + np.pi) % (2 * np.pi)) - np.pi
            else:
                pitch_error = 0.0
            
            # 注意符号：pitch_error > 0 表示需要抬头，elevator > 0 抬头
            return self.pitch_pid.compute(pitch_error, output_limit=1.0)
        else:
            # 离底高度控制模式（推荐）
            # clearance_error > 0 表示太高，需要下降；< 0 表示太低，需要上升
            clearance_error = clearance - target_clearance
            # 归一化误差（±10m 对应 ±1）
            clearance_error_norm = np.clip(clearance_error / 10.0, -1.0, 1.0)
            # 注意符号：clearance_error > 0 → elevator < 0 (下降)
            #          clearance_error < 0 → elevator > 0 (上升)
            return -self.clearance_pid.compute(clearance_error_norm, output_limit=1.0)

    def _get_clearance(self, env) -> float:
        """获取当前离底高度。"""
        # 方式1: 从环境的 _compute_clearance 方法获取
        if hasattr(env, '_compute_clearance'):
            return env._compute_clearance()
        
        # 方式2: 从地形直接计算
        if hasattr(env, 'terrain') and env.terrain is not None:
            pos = env.vehicle.position
            seafloor_z = env.terrain.get_seafloor_z(pos[0], pos[1])
            return pos[2] - seafloor_z
        
        # 默认返回目标高度
        return getattr(env, '_target_clearance', 8.0)

    def get_action(self, env) -> np.ndarray:
        """Alias for compute_action for consistency with RL interface."""
        return self.compute_action(env)

    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            'Kp_speed': 0.8,
            'Ki_speed': 0.05,
            'Kd_speed': 0.02,
            'Kp_heading': 0.6,
            'Ki_heading': 0.02,
            'Kd_heading': 0.15,
            'Kp_clearance': 0.5,
            'Ki_clearance': 0.02,
            'Kd_clearance': 0.2,
            'min_clearance': 4.0,
            'emergency_clearance': 3.0,
            'waypoint_acceptance': 15.0,
            'goal_slowdown_distance': 30.0,
            'use_path_pitch': False,
            'dt': 0.1,
            'base_thrust': 0.5,
        }

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> 'PIDController':
        """Create controller from config dict."""
        default = cls.get_default_config()
        default.update(config)
        return cls(**default)
