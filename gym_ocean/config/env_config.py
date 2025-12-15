"""
Unified environment configuration system.

Provides structured dataclasses for environment configuration,
supporting both YAML file loading and programmatic configuration.

Example:
    # From YAML preset
    config = EnvConfig.from_yaml('path_following/default')

    # Programmatic configuration
    config = EnvConfig(
        task='hover',
        simulation=SimulationConfig(max_steps=2000),
        world=WorldConfig.create(ocean='moderate')
    )

    # Create environment
    env = AUVEnv(env_config=config)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
import copy


@dataclass
class SimulationConfig:
    """Simulation parameters."""
    step_size: float = 0.1
    max_steps: int = 4000
    min_reward: float = -1000.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SimulationConfig':
        """Create from dictionary (YAML simulation block)."""
        return cls(
            step_size=data.get('step_size', 0.1),
            max_steps=data.get('max_steps', 4000),
            min_reward=data.get('min_reward', -1000.0),
        )


@dataclass
class NavigationConfig:
    """Navigation parameters for path following."""
    lookahead_distance: float = 3.0
    cruise_speed: float = 1.5
    waypoint_acceptance: float = 1.0

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'NavigationConfig':
        """Create from dictionary (YAML navigation block)."""
        return cls(
            lookahead_distance=data.get('lookahead_distance', 3.0),
            cruise_speed=data.get('cruise_speed', 1.5),
            waypoint_acceptance=data.get('waypoint_acceptance', 1.0),
        )


@dataclass
class ObservationConfig:
    """Observation space configuration."""
    n_states: int = 9
    n_errors: int = 2
    n_inputs: int = 3
    observe_current: bool = True

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ObservationConfig':
        """Create from dictionary (YAML observation block)."""
        return cls(
            n_states=data.get('n_states', 9),
            n_errors=data.get('n_errors', 2),
            n_inputs=data.get('n_inputs', 3),
            observe_current=data.get('observe_current', True),
        )


@dataclass
class SonarConfig:
    """Sonar sensor configuration."""
    horizontal_beams: int = 15
    vertical_beams: int = 15
    horizontal_span: float = 140.0
    vertical_span: float = 140.0
    range: float = 25.0
    frequency: float = 1.0
    mode: str = 'raw'
    downsampled_size: List[int] = field(default_factory=lambda: [8, 8])

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SonarConfig':
        """Create from dictionary (YAML sensors.sonar block)."""
        return cls(
            horizontal_beams=data.get('horizontal_beams', 15),
            vertical_beams=data.get('vertical_beams', 15),
            horizontal_span=data.get('horizontal_span', 140.0),
            vertical_span=data.get('vertical_span', 140.0),
            range=data.get('range', 25.0),
            frequency=data.get('frequency', 1.0),
            mode=data.get('mode', 'raw'),
            downsampled_size=data.get('downsampled_size', [8, 8]),
        )


@dataclass
class SensorConfig:
    """Sensor system configuration."""
    sonar: SonarConfig = field(default_factory=SonarConfig)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SensorConfig':
        """Create from dictionary (YAML sensors block)."""
        sonar_data = data.get('sonar', {})
        return cls(sonar=SonarConfig.from_dict(sonar_data))


@dataclass
class EnergyConfig:
    """Energy monitoring configuration."""
    enabled: bool = True
    penalty_coefficient: float = 0.1
    efficiency_coefficient: float = 0.05  # 与 reward_configs.energy 保持一致

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnergyConfig':
        """Create from dictionary (YAML energy block)."""
        return cls(
            enabled=data.get('enabled', True),
            penalty_coefficient=data.get('penalty_coefficient', 0.1),
            efficiency_coefficient=data.get('efficiency_coefficient', 0.05),
        )


@dataclass
class VehicleConfig:
    """Vehicle configuration including thrust controller parameters."""
    type: str = 'ntnu'
    # PI thrust controller parameters (for auto mode)
    thrust_Kp: float = 2.0
    thrust_Ki: float = 1.5

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VehicleConfig':
        """Create from dictionary (YAML vehicle block)."""
        if isinstance(data, str):
            return cls(type=data)
        return cls(
            type=data.get('type', 'ntnu'),
            thrust_Kp=data.get('thrust_Kp', data.get('Kp', 2.0)),
            thrust_Ki=data.get('thrust_Ki', data.get('Ki', 1.5)),
        )


@dataclass
class EnvConfig:
    """
    Unified environment configuration.

    This is the top-level configuration dataclass that aggregates all
    sub-configurations needed to create an AUV environment.

    Example:
        # Create with defaults
        config = EnvConfig()

        # Create with custom settings
        config = EnvConfig(
            task='hover',
            thrust_mode='auto',
            simulation=SimulationConfig(max_steps=2000)
        )

        # Load from YAML
        config = EnvConfig.from_yaml('path_following/default')
    """

    # Task identification
    task: str = 'path_following'
    thrust_mode: str = 'manual'

    # Sub-configurations
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    observation: ObservationConfig = field(default_factory=ObservationConfig)
    sensors: SensorConfig = field(default_factory=SensorConfig)
    energy: EnergyConfig = field(default_factory=EnergyConfig)

    # World configuration (uses existing WorldConfig from envs.world)
    world: Optional[Any] = None  # WorldConfig or dict

    # Bounds configuration (uses existing BoundsConfig from envs.world)
    bounds: Optional[Dict[str, Any]] = None

    # Reward configuration (kept as dicts for flexibility)
    rewards: List[str] = field(default_factory=lambda: [
        'tracking', 'obstacle_avoidance', 'roll_stability',
        'rudder_usage', 'elevator_usage', 'energy'
    ])
    reward_weights: Dict[str, float] = field(default_factory=dict)
    reward_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Task-specific configuration
    task_config: Dict[str, Any] = field(default_factory=dict)
    # Extra user-defined keys (kept verbatim for task-specific params)
    extra: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnvConfig':
        """
        Create EnvConfig from a nested dictionary (e.g., from YAML).

        Args:
            data: Configuration dictionary with nested structure

        Returns:
            EnvConfig instance
        """
        # Parse sub-configurations
        simulation = SimulationConfig.from_dict(data.get('simulation', {}))
        navigation = NavigationConfig.from_dict(data.get('navigation', {}))
        observation = ObservationConfig.from_dict(data.get('observation', {}))
        sensors = SensorConfig.from_dict(data.get('sensors', {}))
        energy = EnergyConfig.from_dict(data.get('energy', {}))
        
        # Vehicle config can include thrust_controller parameters
        vehicle_data = data.get('vehicle', {})
        if isinstance(vehicle_data, dict):
            # Merge thrust_controller into vehicle if present
            thrust_data = data.get('thrust_controller', {})
            if thrust_data:
                vehicle_data = {**vehicle_data, **thrust_data}
        vehicle = VehicleConfig.from_dict(vehicle_data)

        # Handle world configuration
        world_data = data.get('world')
        world = None
        if world_data is not None:
            # Import here to avoid circular imports
            from .world_config import WorldConfig
            if isinstance(world_data, dict):
                world = WorldConfig.create(**world_data)
            elif isinstance(world_data, WorldConfig):
                world = world_data

        # Collect unknown / extra keys to preserve task-specific params
        known_keys = {
            'task', 'thrust_mode', 'vehicle', 'simulation', 'navigation', 'observation',
            'sensors', 'energy', 'world', 'bounds', 'rewards', 'reward_weights',
            'reward_configs', 'task_config', 'thrust_controller',
        }
        extra = {k: v for k, v in data.items() if k not in known_keys}

        return cls(
            task=data.get('task', 'path_following'),
            thrust_mode=data.get('thrust_mode', 'manual'),
            vehicle=vehicle,
            simulation=simulation,
            navigation=navigation,
            observation=observation,
            sensors=sensors,
            energy=energy,
            world=world,
            bounds=data.get('bounds'),
            rewards=data.get('rewards', cls.__dataclass_fields__['rewards'].default_factory()),
            reward_weights=data.get('reward_weights', {}),
            reward_configs=data.get('reward_configs', {}),
            task_config=data.get('task_config', {}),
            extra=extra,
        )

    @classmethod
    def from_yaml(cls, name: str, **overrides) -> 'EnvConfig':
        """
        Load configuration from YAML preset.

        Args:
            name: Preset path (e.g., 'path_following/default')
            **overrides: Runtime parameter overrides

        Returns:
            EnvConfig instance
        """
        from . import compose_config
        raw = compose_config(name, **overrides)
        return cls.from_dict(raw)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert to nested dictionary.

        Returns:
            Configuration dictionary
        """
        from dataclasses import asdict

        result = {
            'task': self.task,
            'thrust_mode': self.thrust_mode,
            'vehicle': asdict(self.vehicle),
            'simulation': asdict(self.simulation),
            'navigation': asdict(self.navigation),
            'observation': asdict(self.observation),
            'sensors': {'sonar': asdict(self.sensors.sonar)},
            'energy': asdict(self.energy),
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

        # Merge extra user-defined keys (task-specific params at top-level)
        result.update(self.extra)

        return result

    def merge(self, overrides: Dict[str, Any]) -> 'EnvConfig':
        """
        Create a new EnvConfig with overrides applied.

        Args:
            overrides: Dictionary of overrides

        Returns:
            New EnvConfig with merged values
        """
        current = self.to_dict()
        merged = _deep_merge_dicts(current, overrides)
        return EnvConfig.from_dict(merged)


def _deep_merge_dicts(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge_dicts(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# Export all config classes
__all__ = [
    'EnvConfig',
    'SimulationConfig',
    'NavigationConfig',
    'ObservationConfig',
    'SonarConfig',
    'SensorConfig',
    'EnergyConfig',
    'VehicleConfig',
]
