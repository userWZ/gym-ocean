"""
统一的环境配置系统。

提供结构化的数据类用于环境配置，
支持 YAML 文件加载和编程式配置。

示例:
    # 从 YAML 预设加载
    config = EnvConfig.from_yaml('path_following/default')

    # 编程式配置
    config = EnvConfig(
        task='hover',
        max_steps=2000,
        world=WorldConfig.create(ocean='moderate')
    )

    # 创建环境
    env = AUVEnv(env_config=config)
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
class EnvConfig:
    """
    统一的环境配置。

    这是顶层配置数据类，聚合创建 AUV 环境所需的所有配置。
    采用扁平化设计，减少嵌套层级。

    示例:
        # 使用默认值创建
        config = EnvConfig()

        # 自定义配置
        config = EnvConfig(
            task='hover',
            thrust_mode='auto',
            max_steps=2000
        )

        # 从 YAML 加载
        config = EnvConfig.from_yaml('path_following/default')
    """

    # ===== 任务标识 =====
    task: str = 'path_following'    # 任务类型
    thrust_mode: str = 'manual'      # 推力模式: 'manual', 'auto'

    # ===== 载具配置 =====
    vehicle_type: str = 'ntnu'       # 载具类型: 'ntnu', 'remus100'

    # ===== 仿真参数（原 SimulationConfig）=====
    step_size: float = 0.1           # 仿真步长 (s)
    max_steps: int = 4000            # 最大步数
    min_reward: float = -1000.0      # 最小累积奖励（用于提前截断）

    # ===== 观测配置（原 ObservationConfig）=====
    observe_current: bool = True     # 是否观测洋流

    # ===== 能量监控（原 EnergyConfig）=====
    energy_enabled: bool = True              # 是否启用能量监控
    energy_penalty_coefficient: float = 0.1  # 能量惩罚系数
    energy_efficiency_coefficient: float = 0.05  # 能量效率系数

    # ===== 自动推力控制器（原 VehicleConfig 的 thrust_Kp/Ki）=====
    # 仅在 thrust_mode='auto' 时使用
    auto_thrust: Dict[str, float] = field(default_factory=lambda: {
        'Kp': 2.0,       # 比例增益
        'Ki': 1.5,       # 积分增益
    })

    # ===== 传感器配置 =====
    sonar: SonarConfig = field(default_factory=SonarConfig)

    # ===== 世界配置（物理世界: 地形、洋流、边界）=====
    world: Optional[Any] = None  # WorldConfig 或 dict

    # ===== 任务配置（任务相关: 路径、障碍物、任务特定参数）=====
    task_config: Optional[Any] = None  # TaskConfig 或 dict

    # ===== 边界配置 =====
    bounds: Optional[Dict[str, Any]] = None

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
    def from_dict(cls, data: Dict[str, Any]) -> 'EnvConfig':
        """
        从字典创建 EnvConfig（例如从 YAML）。

        采用扁平格式：step_size, max_steps, vehicle_type 等直接在顶层。

        Args:
            data: 配置字典

        Returns:
            EnvConfig 实例
        """
        # 提取仿真参数（扁平格式）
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

        # 处理世界配置
        world_data = data.get('world')
        world = None
        task_config = dict(data.get('task_config', {}))

        if world_data is not None:
            from .world_config import WorldConfig
            if isinstance(world_data, dict):
                # 从 world_data 中提取任务相关配置到 task_config
                world_dict = dict(world_data)
                path_data = world_dict.pop('path', None)
                obstacles_data = world_dict.pop('obstacles', None)

                # 将 path 和 obstacles 移到 task_config
                if path_data is not None and 'path' not in task_config:
                    task_config['path'] = path_data
                if obstacles_data is not None and 'obstacles' not in task_config:
                    task_config['obstacles'] = obstacles_data

                world = WorldConfig.create(**world_dict)
            else:
                world = world_data

        # 收集未知/额外键以保留任务特定参数
        known_keys = {
            'task', 'thrust_mode', 'vehicle_type',
            'step_size', 'max_steps', 'min_reward',
            'observe_current', 'sonar',
            'energy_enabled', 'energy_penalty_coefficient', 'energy_efficiency_coefficient',
            'auto_thrust', 'world', 'bounds', 'rewards', 'reward_weights',
            'reward_configs', 'task_config',
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        return cls(
            task=data.get('task', 'path_following'),
            thrust_mode=data.get('thrust_mode', 'manual'),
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
            world=world,
            bounds=data.get('bounds'),
            rewards=data.get('rewards', ['tracking', 'obstacle_avoidance', 
                                         'roll_stability', 'rudder_usage', 
                                         'elevator_usage', 'energy']),
            reward_weights=data.get('reward_weights', {}),
            reward_configs=data.get('reward_configs', {}),
            task_config=task_config if task_config else {},
            extra=extra,
        )

    @classmethod
    def from_yaml(cls, name: str, **overrides) -> 'EnvConfig':
        """
        从 YAML 预设加载配置。

        Args:
            name: 预设路径（例如 'path_following/default'）
            **overrides: 运行时参数覆盖

        Returns:
            EnvConfig 实例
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
            'task_config': self.task_config,
        }

        if self.world is not None:
            if hasattr(self.world, 'to_dict'):
                result['world'] = self.world.to_dict()
            else:
                result['world'] = self.world

        if self.bounds is not None:
            result['bounds'] = self.bounds

        # 合并额外用户自定义键
        result.update(self.extra)

        return result

    def merge(self, overrides: Dict[str, Any]) -> 'EnvConfig':
        """
        创建应用覆盖后的新 EnvConfig。

        Args:
            overrides: 覆盖字典

        Returns:
            合并值后的新 EnvConfig
        """
        current = self.to_dict()
        merged = _deep_merge_dicts(current, overrides)
        return EnvConfig.from_dict(merged)


def _deep_merge_dicts(base: Dict, override: Dict) -> Dict:
    """深度合并两个字典。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge_dicts(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# 导出配置类
__all__ = [
    'EnvConfig',
    'SonarConfig',
]
