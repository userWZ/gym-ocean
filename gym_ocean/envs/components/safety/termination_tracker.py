"""
终止原因追踪器

提供统一的 AUV 任务失败/成功原因追踪机制。
"""

from enum import Enum
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


class TerminationReason(str, Enum):
    """任务终止原因枚举"""
    
    # 成功
    SUCCESS = "success"  # 任务成功完成
    
    # 碰撞类失败
    COLLISION_OBSTACLE = "collision_obstacle"  # 撞击障碍物
    COLLISION_SEAFLOOR = "collision_seafloor"  # 撞击海底
    COLLISION_BOUNDARY = "collision_boundary"  # 撞击边界
    
    # 偏离类失败
    CROSS_TRACK_EXCEEDED = "cross_track_exceeded"  # 路径偏离过大
    HEADING_DEVIATION = "heading_deviation"  # 航向偏离过大（如反向行驶）
    ALTITUDE_EXCEEDED = "altitude_exceeded"  # 高度偏离过大
    OUT_OF_BOUNDS = "out_of_bounds"  # 超出工作区域
    VORTEX_DANGER = "vortex_danger"  # 进入流危险区域
    PROGRESS_STALLED = "progress_stalled"  # 进度停滞（未能前进）
    
    # 资源类失败
    MAX_STEPS_EXCEEDED = "max_steps_exceeded"  # 步数超限
    ENERGY_DEPLETED = "energy_depleted"  # 能量耗尽
    LOW_REWARD = "low_reward"  # 累积奖励过低
    
    # 稳定性失败
    NUMERICAL_INSTABILITY = "numerical_instability"  # 数值不稳定
    ATTITUDE_EXCEEDED = "attitude_exceeded"  # 姿态超限（滚转/俯仰过大）
    
    # 对接类失败
    CONTACT_OVERSPEED = "contact_overspeed"  # 对接接触速度过大
    
    # 其他
    UNKNOWN = "unknown"  # 未知原因
    NOT_TERMINATED = "not_terminated"  # 尚未终止
    
    @property
    def is_success(self) -> bool:
        """是否为成功终止"""
        return self == TerminationReason.SUCCESS
    
    @property
    def is_collision(self) -> bool:
        """是否为碰撞/接触类失败"""
        return self in (
            TerminationReason.COLLISION_OBSTACLE,
            TerminationReason.COLLISION_SEAFLOOR,
            TerminationReason.COLLISION_BOUNDARY,
            TerminationReason.CONTACT_OVERSPEED,
        )
    
    @property
    def is_deviation(self) -> bool:
        """是否为偏离类失败"""
        return self in (
            TerminationReason.CROSS_TRACK_EXCEEDED,
            TerminationReason.ALTITUDE_EXCEEDED,
            TerminationReason.OUT_OF_BOUNDS,
            TerminationReason.VORTEX_DANGER
        )
    
    @property
    def is_resource(self) -> bool:
        """是否为资源类失败"""
        return self in (
            TerminationReason.MAX_STEPS_EXCEEDED,
            TerminationReason.ENERGY_DEPLETED,
            TerminationReason.LOW_REWARD
        )


@dataclass
class TerminationInfo:
    """终止信息数据类"""
    reason: TerminationReason = TerminationReason.NOT_TERMINATED
    terminated: bool = False
    truncated: bool = False
    
    # 详细信息
    step_count: int = 0
    details: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def done(self) -> bool:
        """是否已结束（终止或截断）"""
        return self.terminated or self.truncated
    
    @property
    def success(self) -> bool:
        """是否成功"""
        return self.reason == TerminationReason.SUCCESS
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典，便于放入 info"""
        return {
            'reason': self.reason.value,
            'reason_category': self._get_category(),
            'terminated': self.terminated,
            'truncated': self.truncated,
            'success': self.success,
            'step_count': self.step_count,
            'details': self.details,
        }
    
    def _get_category(self) -> str:
        """获取失败类别"""
        if self.reason.is_success:
            return 'success'
        if self.reason.is_collision:
            return 'collision'
        if self.reason.is_deviation:
            return 'deviation'
        if self.reason.is_resource:
            return 'resource'
        return 'other'
    
    def __str__(self) -> str:
        status = "✓ SUCCESS" if self.success else f"✗ FAILED: {self.reason.value}"
        return f"[Step {self.step_count}] {status}"


class TerminationTracker:
    """
    终止原因追踪器
    
    用法示例：
        tracker = TerminationTracker()
        
        # 在 reset 时重置
        tracker.reset()
        
        # 在 step 时检查各种终止条件
        tracker.check_collision(state_dict)
        tracker.check_path_deviation(state_dict, max_error=15.0)
        tracker.check_step_limit(current_step, max_steps)
        
        # 获取终止信息
        info = tracker.get_termination_info()
        terminated = info.terminated
        truncated = info.truncated
        
        # 添加到 step 返回的 info 中
        step_info['termination'] = info.to_dict()
    """
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self._reason: TerminationReason = TerminationReason.NOT_TERMINATED
        self._terminated: bool = False
        self._truncated: bool = False
        self._step_count: int = 0
        self._details: Dict[str, Any] = {}
    
    def reset(self) -> None:
        """重置追踪器状态"""
        self._reason = TerminationReason.NOT_TERMINATED
        self._terminated = False
        self._truncated = False
        self._step_count = 0
        self._details = {}
    
    def set_step_count(self, count: int) -> None:
        """设置当前步数"""
        self._step_count = count
    
    # ==================== 碰撞检查 ====================
    
    def check_collision(self, state_dict: Dict[str, Any]) -> bool:
        """
        检查碰撞情况。

        海底碰撞优先于障碍物碰撞判定，因为 CollisionDetector 在海床碰撞时
        会同时置 collided=True 和 seafloor_collision=True。
        
        Returns: 是否发生碰撞
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        # 海底碰撞（更具体的原因，优先匹配）
        if state_dict.get('seafloor_collision', False):
            self._set_truncated(
                TerminationReason.COLLISION_SEAFLOOR,
                seafloor_clearance=state_dict.get('seafloor_clearance', 0),
                position=list(state_dict.get('position', [0, 0, 0]))
            )
            return True
        
        # 障碍物碰撞
        if state_dict.get('collided', False):
            self._set_truncated(
                TerminationReason.COLLISION_OBSTACLE,
                closest_distance=state_dict.get('closest_obstacle_distance', 0),
                position=list(state_dict.get('position', [0, 0, 0]))
            )
            return True
        
        return False
    
    # ==================== 偏离检查 ====================
    
    def check_path_deviation(
        self,
        state_dict: Dict[str, Any],
        max_cross_track_error: float = 15.0
    ) -> bool:
        """
        检查路径偏离
        
        Args:
            state_dict: 状态字典
            max_cross_track_error: 最大允许的横向误差
            
        Returns: 是否偏离过大
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        cross_track_error = abs(state_dict.get('cross_track_error', 0.0))
        if cross_track_error > max_cross_track_error:
            self._set_truncated(
                TerminationReason.CROSS_TRACK_EXCEEDED,
                cross_track_error=cross_track_error,
                max_allowed=max_cross_track_error,
                position=list(state_dict.get('position', [0, 0, 0]))
            )
            return True
        
        return False
    
    def check_bounds(
        self,
        position,
        bounds
    ) -> bool:
        """
        检查是否超出边界
        
        Args:
            position: 当前位置 [x, y, z]
            bounds: 边界对象（需要有 contains 方法）
            
        Returns: 是否超出边界
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        if bounds is not None and hasattr(bounds, 'contains'):
            if not bounds.contains(position):
                self._set_truncated(
                    TerminationReason.OUT_OF_BOUNDS,
                    position=list(position)
                )
                return True
        
        return False
    
    # ==================== 资源检查 ====================
    
    def check_step_limit(
        self,
        current_step: int,
        max_steps: int
    ) -> bool:
        """
        检查步数限制
        
        Returns: 是否超出步数限制
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        if current_step >= max_steps:
            self._set_truncated(
                TerminationReason.MAX_STEPS_EXCEEDED,
                current_step=current_step,
                max_steps=max_steps
            )
            return True
        
        return False
    
    def check_reward_threshold(
        self,
        cumulative_reward: float,
        min_reward: float
    ) -> bool:
        """
        检查累积奖励阈值
        
        Returns: 是否奖励过低
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        if cumulative_reward < min_reward:
            self._set_truncated(
                TerminationReason.LOW_REWARD,
                cumulative_reward=cumulative_reward,
                min_reward=min_reward
            )
            return True
        
        return False
    
    def check_energy(
        self,
        energy_remaining: float,
        min_energy: float = 0.0
    ) -> bool:
        """
        检查能量是否耗尽
        
        Returns: 是否能量耗尽
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        if energy_remaining <= min_energy:
            self._set_truncated(
                TerminationReason.ENERGY_DEPLETED,
                energy_remaining=energy_remaining
            )
            return True
        
        return False
    
    # ==================== 流检查 ====================
    
    def check_vortex_proximity(
        self,
        position,
        current,
        min_distance_ratio: float = 0.3
    ) -> bool:
        """
        检查是否进入流危险区域
        
        当 AUV 距离流中心过近时，可能被卷入而失去控制。
        
        Args:
            position: AUV 当前位置 [x, y, z]
            current: 海流对象，需要有 eddy_field 属性
            min_distance_ratio: 最小安全距离与流半径的比例
                                默认 0.3 表示不能进入 30% 半径内
                                
        Returns: 是否进入危险区域
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        # 检查是否有流场
        if current is None:
            return False
        
        eddy_field = getattr(current, 'eddy_field', None)
        if eddy_field is None:
            return False
        
        eddies = getattr(eddy_field, 'eddies', [])
        if not eddies:
            return False
        
        import numpy as np
        pos_2d = np.array(position[:2])
        
        for eddy in eddies:
            # 获取流中心和半径
            center = getattr(eddy, 'center', None)
            radius = getattr(eddy, 'radius', None)
            
            if center is None or radius is None:
                continue
            
            # 计算距离
            distance = np.linalg.norm(pos_2d - center)
            min_safe_distance = radius * min_distance_ratio
            
            if distance < min_safe_distance:
                # 计算流强度
                strength = getattr(eddy, 'strength', 0.0)
                
                self._set_truncated(
                    TerminationReason.VORTEX_DANGER,
                    distance_to_center=float(distance),
                    vortex_radius=float(radius),
                    min_safe_distance=float(min_safe_distance),
                    vortex_strength=float(strength),
                    vortex_center=list(center),
                    position=list(position[:2])
                )
                return True
        
        return False
    
    # ==================== 稳定性检查 ====================
    
    def check_numerical_stability(
        self,
        state
    ) -> bool:
        """
        检查数值稳定性
        
        Args:
            state: 状态向量（numpy array）
            
        Returns: 是否数值不稳定
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        import numpy as np
        if not np.isfinite(state).all():
            self._set_truncated(
                TerminationReason.NUMERICAL_INSTABILITY
            )
            return True
        
        return False
    
    def check_attitude(
        self,
        roll: float,
        pitch: float,
        max_roll: float = 1.0,  # ~57 degrees
        max_pitch: float = 1.0
    ) -> bool:
        """
        检查姿态是否超限
        
        Args:
            roll: 滚转角（弧度）
            pitch: 俯仰角（弧度）
            max_roll: 最大滚转角
            max_pitch: 最大俯仰角
            
        Returns: 是否姿态超限
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._truncated
        
        if abs(roll) > max_roll or abs(pitch) > max_pitch:
            import numpy as np
            self._set_truncated(
                TerminationReason.ATTITUDE_EXCEEDED,
                roll_deg=np.rad2deg(roll),
                pitch_deg=np.rad2deg(pitch),
                max_roll_deg=np.rad2deg(max_roll),
                max_pitch_deg=np.rad2deg(max_pitch)
            )
            return True
        
        return False
    
    # ==================== 成功检查 ====================
    
    def check_success(
        self,
        state_dict: Dict[str, Any],
        success_key: str = 'reached_goal'
    ) -> bool:
        """
        检查是否成功完成任务
        
        Args:
            state_dict: 状态字典
            success_key: 成功标志的键名
            
        Returns: 是否成功
        """
        if self._reason != TerminationReason.NOT_TERMINATED:
            return self._terminated
        
        if state_dict.get(success_key, False):
            self._set_terminated(
                TerminationReason.SUCCESS,
                progress=state_dict.get('progress', 0),
                path_length=state_dict.get('path_length', 0)
            )
            return True
        
        return False
    
    def set_success(self, **details) -> None:
        """直接设置为成功（如果尚未终止）。"""
        if self._reason != TerminationReason.NOT_TERMINATED:
            return
        self._set_terminated(TerminationReason.SUCCESS, **details)
    
    def set_truncated(self, reason: TerminationReason, **details) -> None:
        """直接设置为截断（如果尚未终止）。"""
        if self._reason != TerminationReason.NOT_TERMINATED:
            return
        self._set_truncated(reason, **details)
    
    # ==================== 状态获取 ====================
    
    def get_termination_info(self) -> TerminationInfo:
        """获取终止信息"""
        return TerminationInfo(
            reason=self._reason,
            terminated=self._terminated,
            truncated=self._truncated,
            step_count=self._step_count,
            details=self._details.copy()
        )
    
    @property
    def is_done(self) -> bool:
        """是否已终止"""
        return self._terminated or self._truncated
    
    @property
    def is_terminated(self) -> bool:
        """是否成功终止"""
        return self._terminated
    
    @property
    def is_truncated(self) -> bool:
        """是否截断"""
        return self._truncated
    
    @property
    def reason(self) -> TerminationReason:
        """获取终止原因"""
        return self._reason
    
    # ==================== 内部方法 ====================
    
    def _set_terminated(self, reason: TerminationReason, **details) -> None:
        """设置为终止（成功）"""
        self._reason = reason
        self._terminated = True
        self._truncated = False
        self._details = details
        
        if self.verbose:
            print(f"[TerminationTracker] Terminated: {reason.value} at step {self._step_count}")
    
    def _set_truncated(self, reason: TerminationReason, **details) -> None:
        """设置为截断（失败）"""
        self._reason = reason
        self._terminated = False
        self._truncated = True
        self._details = details
        
        if self.verbose:
            print(f"[TerminationTracker] Truncated: {reason.value} at step {self._step_count}")
