"""
CACRL (Constraint-Aware Curriculum RL) 课程学习管理器。

实现双维度课程学习框架：
1. 地形难度课程：从平坦地形到复杂障碍物地形
2. 约束严格度课程：从宽松约束到严格约束

核心思想：
- 同时递进地形复杂度和约束严格度
- 在每个阶段达到目标性能和约束满足率后才进入下一阶段
- 支持模型迁移学习（继承上一阶段的策略）

参考文献：
- Bengio et al. (2009) "Curriculum Learning"
- Narvekar et al. (2020) "Curriculum Learning for RL"
- Ray et al. (2019) "Benchmarking Safe Exploration"

Author: Wang Zihao
Date: 2026-01-04
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import yaml


class CurriculumDimension(Enum):
    """课程维度枚举。"""
    TERRAIN = 'terrain'       # 地形难度
    CONSTRAINT = 'constraint' # 约束严格度
    BOTH = 'both'            # 双维度


@dataclass
class CACRLStage:
    """
    CACRL 课程阶段配置。
    
    定义一个课程阶段的所有参数，包括地形配置和约束配置。
    
    Attributes:
        stage_id: 阶段编号
        name: 阶段名称（用于日志）
        terrain_config: 地形配置路径（相对于 gym_ocean/config/）
        min_clearance: 最小离底高度约束 (m)
        cost_limit: Lagrangian PPO 的约束限制
        terrain_gradient_gain: 地形梯度增益（动态约束）
        velocity_margin_time: 速度裕度时间 (s)
        target_success_rate: 进阶所需的成功率
        target_csr: 进阶所需的约束满足率 (Constraint Satisfaction Rate)
        min_episodes: 评估前的最少训练 episode 数
        timesteps: 本阶段训练步数
    """
    
    stage_id: int
    name: str
    terrain_config: str
    
    # 约束参数
    min_clearance: float = 5.0
    cost_limit: float = 0.05
    terrain_gradient_gain: float = 0.5
    velocity_margin_time: float = 2.0
    
    # 进阶条件
    target_success_rate: float = 0.9
    target_csr: float = 0.95
    min_episodes: int = 50
    
    # 训练配置
    timesteps: int = 500_000
    
    def to_dict(self) -> Dict[str, Any]:
        """转为字典。"""
        return {
            'stage_id': self.stage_id,
            'name': self.name,
            'terrain_config': self.terrain_config,
            'min_clearance': self.min_clearance,
            'cost_limit': self.cost_limit,
            'terrain_gradient_gain': self.terrain_gradient_gain,
            'velocity_margin_time': self.velocity_margin_time,
            'target_success_rate': self.target_success_rate,
            'target_csr': self.target_csr,
            'min_episodes': self.min_episodes,
            'timesteps': self.timesteps,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CACRLStage':
        """从字典创建。"""
        return cls(**data)


# 预定义的 CACRL 阶段（双维度递进，匹配当前 terrain_following 课程）
DEFAULT_CACRL_STAGES = [
    CACRLStage(
        stage_id=1,
        name="Stage 1: Flat + Loose",
        terrain_config="terrain_following/safe_rl/stage1_basic",
        min_clearance=2.0,
        cost_limit=80.0,
        terrain_gradient_gain=0.0,
        velocity_margin_time=0.0,
        target_success_rate=0.85,
        target_csr=0.90,
        min_episodes=20,
        timesteps=300_000,
    ),
    CACRLStage(
        stage_id=2,
        name="Stage 2: Slope + Medium",
        terrain_config="terrain_following/safe_rl/stage2_slope",
        min_clearance=2.5,
        cost_limit=70.0,
        terrain_gradient_gain=0.2,
        velocity_margin_time=0.3,
        target_success_rate=0.85,
        target_csr=0.92,
        min_episodes=20,
        timesteps=400_000,
    ),
    CACRLStage(
        stage_id=3,
        name="Stage 3: Rocky + Strict",
        terrain_config="terrain_following/safe_rl/stage3_rocky",
        min_clearance=3.0,
        cost_limit=60.0,
        terrain_gradient_gain=0.3,
        velocity_margin_time=0.5,
        target_success_rate=0.85,
        target_csr=0.95,
        min_episodes=20,
        timesteps=600_000,
    ),
    CACRLStage(
        stage_id=4,
        name="Stage 4: Complex Terrain + Tight",
        terrain_config="terrain_following/safe_rl/stage4_complex",
        min_clearance=3.5,
        cost_limit=50.0,
        terrain_gradient_gain=0.4,
        velocity_margin_time=0.7,
        target_success_rate=0.80,
        target_csr=0.96,
        min_episodes=20,
        timesteps=800_000,
    ),
    CACRLStage(
        stage_id=5,
        name="Stage 5: Full Terrain + Current",
        terrain_config="terrain_following/safe_rl/stage5_full",
        min_clearance=3.5,
        cost_limit=45.0,
        terrain_gradient_gain=0.5,
        velocity_margin_time=0.8,
        target_success_rate=0.75,
        target_csr=0.97,
        min_episodes=20,
        timesteps=1_000_000,
    ),
]


@dataclass
class StageEvaluation:
    """阶段评估结果。"""
    
    stage_id: int
    episodes: int
    success_rate: float
    constraint_satisfaction_rate: float
    avg_cost: float
    avg_reward: float
    min_clearance: float
    collision_rate: float
    
    @property
    def passed(self) -> bool:
        """是否达到进阶条件。"""
        # 需要在 CACRLManager 中根据阶段目标判断
        return False


class CACRLManager:
    """
    约束感知课程学习管理器 (Constraint-Aware Curriculum RL Manager)。
    
    管理双维度课程的训练流程：
    1. 跟踪当前阶段
    2. 评估进阶条件
    3. 管理模型迁移
    4. 记录课程历史
    
    使用示例：
        >>> from safe_rl.curriculum import CACRLManager, DEFAULT_CACRL_STAGES
        >>> 
        >>> manager = CACRLManager(stages=DEFAULT_CACRL_STAGES)
        >>> 
        >>> while not manager.is_completed:
        ...     config = manager.get_current_config()
        ...     # 创建环境和模型
        ...     env = make_safe_env(config['terrain_config'], ...)
        ...     model = LagrangianPPO(..., cost_limit=config['cost_limit'])
        ...     
        ...     # 训练
        ...     model.learn(total_timesteps=config['timesteps'])
        ...     
        ...     # 评估并尝试进阶
        ...     eval_result = evaluate_model(model, env)
        ...     if manager.should_advance(eval_result):
        ...         manager.advance()
        ...         model.save(f"stage{manager.current_stage - 1}_model.zip")
    
    Args:
        stages: 课程阶段列表
        dimension: 课程维度（terrain/constraint/both）
        auto_advance: 是否自动进阶（达到条件后）
    """
    
    def __init__(
        self,
        stages: Optional[List[CACRLStage]] = None,
        dimension: CurriculumDimension = CurriculumDimension.BOTH,
        auto_advance: bool = False,
        verbose: int = 1,
    ):
        self.stages = stages or DEFAULT_CACRL_STAGES
        self.dimension = dimension
        self.auto_advance = auto_advance
        self.verbose = verbose
        
        # 状态
        self._current_stage_idx = 0
        self._stage_history: List[Dict[str, Any]] = []
        self._evaluation_history: List[StageEvaluation] = []
        
        # 回调
        self._on_advance_callbacks: List[Callable] = []
    
    @property
    def current_stage(self) -> int:
        """当前阶段编号（1-indexed）。"""
        return self._current_stage_idx + 1
    
    @property
    def current_stage_config(self) -> CACRLStage:
        """当前阶段配置。"""
        return self.stages[self._current_stage_idx]
    
    @property
    def total_stages(self) -> int:
        """总阶段数。"""
        return len(self.stages)
    
    @property
    def is_completed(self) -> bool:
        """是否完成所有阶段。"""
        return self._current_stage_idx >= len(self.stages)
    
    @property
    def progress(self) -> float:
        """课程进度 (0.0 - 1.0)。"""
        if self.is_completed:
            return 1.0
        return self._current_stage_idx / len(self.stages)
    
    def get_current_config(self) -> Dict[str, Any]:
        """
        获取当前阶段的完整配置。
        
        返回可直接用于创建环境和算法的配置字典。
        """
        if self.is_completed:
            raise RuntimeError("课程已完成，无更多阶段")
        
        stage = self.current_stage_config
        return {
            # 阶段信息
            'stage_id': stage.stage_id,
            'stage_name': stage.name,
            
            # 环境配置
            'terrain_config': stage.terrain_config,
            
            # 安全配置
            'min_clearance': stage.min_clearance,
            'terrain_gradient_gain': stage.terrain_gradient_gain,
            'velocity_margin_time': stage.velocity_margin_time,
            
            # 算法配置
            'cost_limit': stage.cost_limit,
            
            # 训练配置
            'timesteps': stage.timesteps,
            
            # 进阶条件
            'target_success_rate': stage.target_success_rate,
            'target_csr': stage.target_csr,
            'min_episodes': stage.min_episodes,
        }
    
    def get_safety_config(self) -> Dict[str, Any]:
        """获取当前阶段的安全配置（用于 SafetyConfig）。"""
        stage = self.current_stage_config
        return {
            'min_clearance': stage.min_clearance,
            'terrain_gradient_gain': stage.terrain_gradient_gain,
            'velocity_margin_time': stage.velocity_margin_time,
        }
    
    def should_advance(
        self,
        success_rate: float,
        constraint_satisfaction_rate: float,
        episodes: int,
    ) -> bool:
        """
        判断是否应该进入下一阶段。
        
        进阶条件：
        1. 成功率 >= 目标成功率
        2. 约束满足率 >= 目标约束满足率
        3. 评估 episode 数 >= 最少 episode 数
        
        Args:
            success_rate: 当前成功率
            constraint_satisfaction_rate: 当前约束满足率
            episodes: 评估的 episode 数
        
        Returns:
            是否应该进阶
        """
        if self.is_completed:
            return False
        
        stage = self.current_stage_config
        
        # 检查评估样本量
        if episodes < stage.min_episodes:
            if self.verbose > 0:
                print(f"评估 episode 数不足: {episodes} < {stage.min_episodes}")
            return False
        
        # 检查成功率
        if success_rate < stage.target_success_rate:
            if self.verbose > 0:
                print(
                    f"成功率未达标: {success_rate:.2%} < {stage.target_success_rate:.2%}"
                )
            return False
        
        # 检查约束满足率
        if constraint_satisfaction_rate < stage.target_csr:
            if self.verbose > 0:
                print(
                    f"约束满足率未达标: "
                    f"{constraint_satisfaction_rate:.2%} < {stage.target_csr:.2%}"
                )
            return False
        
        return True
    
    def advance(self, evaluation: Optional[StageEvaluation] = None) -> bool:
        """
        进入下一阶段。
        
        Args:
            evaluation: 可选的评估结果（用于记录历史）
        
        Returns:
            是否成功进阶
        """
        if self.is_completed:
            return False
        
        # 记录历史
        history_entry = {
            'stage_id': self.current_stage,
            'stage_name': self.current_stage_config.name,
            'completed_at': self._current_stage_idx,
        }
        
        if evaluation is not None:
            history_entry['evaluation'] = {
                'success_rate': evaluation.success_rate,
                'csr': evaluation.constraint_satisfaction_rate,
                'avg_cost': evaluation.avg_cost,
                'episodes': evaluation.episodes,
            }
            self._evaluation_history.append(evaluation)
        
        self._stage_history.append(history_entry)
        
        # 进阶
        prev_stage = self._current_stage_idx
        self._current_stage_idx += 1
        
        if self.verbose > 0:
            if self.is_completed:
                print(f"🎉 课程学习完成！共通过 {len(self.stages)} 个阶段")
            else:
                print(
                    f"✅ 进入阶段 {self.current_stage}/{self.total_stages}: "
                    f"{self.current_stage_config.name}"
                )
        
        # 触发回调
        for callback in self._on_advance_callbacks:
            callback(prev_stage, self._current_stage_idx)
        
        return True
    
    def register_advance_callback(
        self, 
        callback: Callable[[int, int], None]
    ) -> None:
        """注册进阶回调函数。"""
        self._on_advance_callbacks.append(callback)
    
    def reset(self) -> None:
        """重置课程到初始阶段。"""
        self._current_stage_idx = 0
        self._stage_history = []
        self._evaluation_history = []
        
        if self.verbose > 0:
            print(f"课程已重置到阶段 1: {self.current_stage_config.name}")
    
    def skip_to_stage(self, stage_id: int) -> None:
        """
        跳转到指定阶段。
        
        用于从检查点恢复或跳过简单阶段。
        """
        if stage_id < 1 or stage_id > len(self.stages):
            raise ValueError(f"无效的阶段 ID: {stage_id}")
        
        self._current_stage_idx = stage_id - 1
        
        if self.verbose > 0:
            print(f"跳转到阶段 {stage_id}: {self.current_stage_config.name}")
    
    def get_history(self) -> Dict[str, Any]:
        """获取课程历史。"""
        return {
            'current_stage': self.current_stage,
            'total_stages': self.total_stages,
            'is_completed': self.is_completed,
            'progress': self.progress,
            'stage_history': self._stage_history,
        }
    
    def save(self, path: str) -> None:
        """保存课程状态。"""
        state = {
            'current_stage_idx': self._current_stage_idx,
            'stage_history': self._stage_history,
            'stages': [s.to_dict() for s in self.stages],
        }
        
        with open(path, 'w') as f:
            yaml.dump(state, f, default_flow_style=False)
    
    @classmethod
    def load(cls, path: str, **kwargs) -> 'CACRLManager':
        """从文件加载课程状态。"""
        with open(path, 'r') as f:
            state = yaml.safe_load(f)
        
        stages = [CACRLStage.from_dict(s) for s in state['stages']]
        manager = cls(stages=stages, **kwargs)
        
        manager._current_stage_idx = state['current_stage_idx']
        manager._stage_history = state['stage_history']
        
        return manager
    
    def __repr__(self) -> str:
        return (
            f"CACRLManager("
            f"stage={self.current_stage}/{self.total_stages}, "
            f"progress={self.progress:.0%}, "
            f"completed={self.is_completed})"
        )


def create_terrain_only_curriculum() -> List[CACRLStage]:
    """创建只递增地形难度的课程（约束固定为严格）。"""
    terrain_configs = [
        'terrain_following/safe_rl/stage1_basic',
        'terrain_following/safe_rl/stage2_slope',
        'terrain_following/safe_rl/stage3_rocky',
        'terrain_following/safe_rl/stage4_complex',
        'terrain_following/safe_rl/stage5_full',
    ]
    return [
        CACRLStage(
            stage_id=i + 1,
            name=f"Terrain Stage {i + 1}",
            terrain_config=terrain_config,
            min_clearance=3.5,
            cost_limit=50.0,
            target_success_rate=0.85,
            target_csr=0.95,
            min_episodes=20,
        )
        for i, terrain_config in enumerate(terrain_configs)
    ]


def create_constraint_only_curriculum() -> List[CACRLStage]:
    """创建只递增约束严格度的课程（地形固定为简单）。"""
    constraints = [
        (2.0, 80.0),
        (2.5, 70.0),
        (3.0, 60.0),
        (3.5, 50.0),
        (3.5, 45.0),
    ]
    
    return [
        CACRLStage(
            stage_id=i + 1,
            name=f"Constraint Stage {i + 1}",
            terrain_config="terrain_following/safe_rl/stage3_rocky",
            min_clearance=h_min,
            cost_limit=cost_limit,
            target_success_rate=0.85,
            target_csr=0.90 + 0.02 * i,
            min_episodes=20,
        )
        for i, (h_min, cost_limit) in enumerate(constraints)
    ]
