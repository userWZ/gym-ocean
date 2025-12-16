"""
统一的环境配置系统。

提供结构化的数据类用于环境配置，
支持 YAML 文件加载和编程式配置。

示例:
    # 从 YAML 预设加载
    config = Config.from_yaml('path_following/default')

    # 编程式配置
    config = Config(
        task='hover',
        max_steps=2000,
        env=EnvironsConfig.create(ocean='moderate')
    )

    # 创建环境
    auv_env = AUVEnv(env_config=config)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import copy


@dataclass
class SonarConfig:
    """声纳传感器配置。"""
    horizontal_beams: int = 15      # 水平波束数
    vertical_beams: int = 15        # 垂直波束数
    horizontal_span: float = 140.0  # 水平扫描角度 (度)
    vertical_span: float = 140.0    # 垂直扫描角度 (度)
    range: float = 25.0             # 探测距离 (m)
    frequency: float = 1.0          # 更新频率 (Hz)
    mode: str = 'raw'               # 输出模式: 'raw', 'processed'
    downsample: bool = False        # 是否下采样声纳数据
    downsampled_size: List[int] = field(default_factory=lambda: [8, 8])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SonarConfig':
        """从字典创建（YAML sensors.sonar 块）。"""
        if not data:
            return cls()
        return cls(
            horizontal_beams=data.get('horizontal_beams', 15),
            vertical_beams=data.get('vertical_beams', 15),
            horizontal_span=data.get('horizontal_span', 140.0),
            vertical_span=data.get('vertical_span', 140.0),
            range=data.get('range', 25.0),
            frequency=data.get('frequency', 1.0),
            mode=data.get('mode', 'raw'),
            downsample=data.get('downsample', False),
            downsampled_size=data.get('downsampled_size', [8, 8]),
        )


@dataclass
class Config:
    """
    统一的环境配置。

    这是顶层配置数据类，聚合创建 AUV 环境所需的所有配置。
    采用扁平化设计，减少嵌套层级。

    示例:
        # 使用默认值创建
        config = Config()

        # 自定义配置
        config = Config(
            task='hover',
            thrust_mode='auto',
            max_steps=2000
        )

        # 从 YAML 加载
        config = Config.from_yaml('path_following/default')
    """

    # ===== 任务标识 =====
    task: str = 'path_following'    # 任务类型
    thrust_mode: str = 'manual'      # 推力模式: 'manual', 'auto'

    # ===== 载具配置 =====
    vehicle_type: str = 'ntnu'       # 载具类型: 'ntnu', 'remus100'

    # ===== 仿真参数 =====
    step_size: float = 0.1           # 仿真步长 (s)
    max_steps: int = 4000            # 最大步数
    min_reward: float = -1000.0      # 最小累积奖励（用于提前截断）

    # ===== 观测配置 =====
    observe_current: bool = True     # 是否观测洋流

    # ===== 能量监控 =====
    energy_enabled: bool = True              # 是否启用能量监控
    energy_penalty_coefficient: float = 0.1  # 能量惩罚系数
    energy_efficiency_coefficient: float = 0.05  # 能量效率系数

    # ===== 自动推力控制器 =====
    # 仅在 thrust_mode='auto' 时使用
    auto_thrust: Dict[str, float] = field(default_factory=lambda: {
        'Kp': 2.0,       # 比例增益
        'Ki': 1.5,       # 积分增益
    })

    # ===== 传感器配置 =====
    sonar: SonarConfig = field(default_factory=SonarConfig)

    # ===== 海洋环境配置（地形、洋流、边界）=====
    env: Optional['EnvironsConfig'] = None

    # ===== 任务配置（路径、障碍物、任务特定参数）=====
    task_config: Optional['TaskConfig'] = None

    # ===== 奖励配置（保持 dict 以保证灵活性）=====
    rewards: List[str] = field(default_factory=lambda: [
        'tracking', 'obstacle_avoidance', 'roll_stability',
        'rudder_usage', 'elevator_usage', 'energy'
    ])
    reward_weights: Dict[str, float] = field(default_factory=dict)
    reward_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # ===== 额外用户自定义键（保留用于任务特定参数）=====
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Config':
        """
        从字典创建 Config（例如从 YAML）。

        采用扁平格式：step_size, max_steps, vehicle_type 等直接在顶层。

        Args:
            data: 配置字典

        Returns:
            Config 实例
        """
        # 提取仿真参数
        step_size = data.get('step_size', 0.1)
        max_steps = data.get('max_steps', 4000)
        min_reward = data.get('min_reward', -1000.0)

        # 提取观测参数
        observe_current = data.get('observe_current', True)

        # 提取能量参数
        energy_enabled = data.get('energy_enabled', True)
        energy_penalty = data.get('energy_penalty_coefficient', 0.1)
        energy_efficiency = data.get('energy_efficiency_coefficient', 0.05)

        # 提取载具类型
        vehicle_type = data.get('vehicle_type', 'ntnu')

        # 提取自动推力控制器配置
        auto_thrust = data.get('auto_thrust', {'Kp': 2.0, 'Ki': 1.5})

        # 提取声纳配置
        sonar_data = data.get('sonar', {})
        sonar = SonarConfig.from_dict(sonar_data)

        # 处理海洋环境配置 (env)
        from .environs_config import EnvironsConfig
        from .task_config import TaskConfig
        
        env_data = data.get('env')
        env_config = None
        if env_data is not None:
            if isinstance(env_data, EnvironsConfig):
                env_config = env_data
            elif isinstance(env_data, dict):
                env_config = EnvironsConfig.create(**env_data)
        
        # 处理任务配置 (task_config)
        task_config_data = data.get('task_config', {})
        if isinstance(task_config_data, TaskConfig):
            task_config = task_config_data
        elif isinstance(task_config_data, dict):
            task_config = TaskConfig.from_dict(task_config_data)
        else:
            task_config = TaskConfig()

        # 收集未知/额外键以保留任务特定参数（自动从 dataclass 字段获取）
        known_keys = set(cls.__dataclass_fields__.keys())
        extra = {k: v for k, v in data.items() if k not in known_keys}

        return cls(
            task=data.get('task'),
            thrust_mode=data.get('thrust_mode'),
            vehicle_type=vehicle_type,
            step_size=step_size,
            max_steps=max_steps,
            min_reward=min_reward,
            observe_current=observe_current,
            energy_enabled=energy_enabled,
            energy_penalty_coefficient=energy_penalty,
            energy_efficiency_coefficient=energy_efficiency,
            auto_thrust=auto_thrust,
            sonar=sonar,
            env=env_config,
            rewards=data.get('rewards'),
            reward_weights=data.get('reward_weights'),
            reward_configs=data.get('reward_configs'),
            task_config=task_config,
            extra=extra,
        )

    @classmethod
    def from_yaml(cls, name: str, **overrides) -> 'Config':
        """
        从 YAML 预设加载配置。

        Args:
            name: 预设路径（例如 'path_following/default'）
            **overrides: 运行时参数覆盖

        Returns:
            Config 实例
        """
        from . import compose_config
        raw = compose_config(name, **overrides)
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        """
        转换为嵌套字典。

        Returns:
            配置字典
        """
        from dataclasses import asdict

        result = {
            'task': self.task,
            'thrust_mode': self.thrust_mode,
            'vehicle_type': self.vehicle_type,
            'step_size': self.step_size,
            'max_steps': self.max_steps,
            'min_reward': self.min_reward,
            'observe_current': self.observe_current,
            'energy_enabled': self.energy_enabled,
            'energy_penalty_coefficient': self.energy_penalty_coefficient,
            'energy_efficiency_coefficient': self.energy_efficiency_coefficient,
            'auto_thrust': self.auto_thrust,
            'sonar': asdict(self.sonar),
            'rewards': self.rewards,
            'reward_weights': self.reward_weights,
            'reward_configs': self.reward_configs,
        }

        # 海洋环境配置
        if self.env is not None:
            if hasattr(self.env, 'to_dict'):
                result['env'] = self.env.to_dict()
            else:
                result['env'] = self.env

        # 任务配置
        if self.task_config is not None:
            if hasattr(self.task_config, 'to_dict'):
                result['task_config'] = self.task_config.to_dict()
            else:
                result['task_config'] = self.task_config

        # 合并额外用户自定义键
        result.update(self.extra)

        return result

    def merge(self, overrides: Dict[str, Any]) -> 'Config':
        """
        创建应用覆盖后的新 Config。

        Args:
            overrides: 覆盖字典

        Returns:
            合并值后的新 Config
        """
        from . import _deep_merge
        current = self.to_dict()
        merged = _deep_merge(current, overrides)
        return Config.from_dict(merged)


# 导出配置类
__all__ = [
    'Config',
    'SonarConfig',
]
