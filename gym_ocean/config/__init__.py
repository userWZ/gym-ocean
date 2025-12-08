"""
Configuration system for gym-ocean environments.

Supports Hydra-like configuration composition:
    defaults.yaml → {task}/default.yaml → preset.yaml → runtime overrides

Structure:
    config/
    ├── __init__.py              # Config loading utilities
    ├── defaults.yaml            # Global simulation parameters
    ├── path_following/          # Task folder
    │   ├── default.yaml         # Task default rewards/weights
    │   ├── curriculum/
    │   │   ├── level_1.yaml
    │   │   └── ...
    │   ├── benchmarks/
    │   └── safe_rl/
    ├── hover/
    │   ├── default.yaml
    │   └── ...
    └── ...

Usage:
    from gym_ocean.config import load_config, compose_config

    # Load raw config
    config = load_config('path_following/curriculum/level_1')

    # Compose config (defaults + task default + preset)
    config = compose_config('path_following/curriculum/level_1')

    # Create environment
    env = create_env_from_config('path_following/curriculum/level_1')
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import copy

# Try to import yaml
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False
    import json

# Config directory
CONFIG_DIR = Path(__file__).parent

# Available tasks (folders with default.yaml)
TASKS = ['path_following', 'hover', 'trajectory_tracking', 'docking', 'area_coverage', 'data_collection']


def _load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file."""
    if not HAS_YAML:
        raise ImportError(
            "PyYAML is required to load configurations. "
            "Install with: pip install pyyaml"
        )
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Deep merge two dictionaries. Override takes precedence."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _flatten_config(config: Dict) -> Dict[str, Any]:
    """Flatten nested YAML config to flat dict for AUVEnv compatibility."""
    flat = {}

    # Simulation
    if 'simulation' in config:
        sim = config['simulation']
        flat['step_size'] = sim.get('step_size', 0.1)
        flat['max_t_steps'] = sim.get('max_steps', 2000)
        flat['min_reward'] = sim.get('min_reward', -50.0)

    # Observation
    if 'observation' in config:
        obs = config['observation']
        flat['n_obs_states'] = obs.get('n_states', 9)
        flat['n_obs_errors'] = obs.get('n_errors', 2)
        flat['n_obs_inputs'] = obs.get('n_inputs', 3)
        flat['observe_current'] = obs.get('observe_current', True)

    # Sensors
    if 'sensors' in config and 'sonar' in config['sensors']:
        sonar = config['sensors']['sonar']
        flat['sensor_suite'] = [sonar.get('horizontal_beams', 15), sonar.get('vertical_beams', 15)]
        flat['sensor_span'] = [sonar.get('horizontal_span', 120), sonar.get('vertical_span', 40)]
        flat['sensor_frequency'] = sonar.get('frequency', 10.0)
        flat['sonar_range'] = sonar.get('range', 15.0)
        flat['sensor_input_size'] = flat['sensor_suite']
        flat['sonar_mode'] = sonar.get('mode', 'raw')

    # Navigation
    if 'navigation' in config:
        nav = config['navigation']
        flat['la_dist'] = nav.get('lookahead_distance', 10.0)
        flat['cruise_speed'] = nav.get('cruise_speed', 1.5)
        flat['accept_rad'] = nav.get('waypoint_acceptance', 5.0)

    # Energy
    if 'energy' in config:
        energy = config['energy']
        flat['enable_energy_constraint'] = energy.get('enabled', True)
        flat['energy_penalty_coeff'] = energy.get('penalty_coefficient', 0.1)
        flat['efficiency_reward_coeff'] = energy.get('efficiency_reward_coefficient', 0.2)

    # Keep reward_weights as nested dict (used by reward system)
    if 'reward_weights' in config:
        flat['reward_weights'] = config['reward_weights']

    # Add defaults for any missing keys
    flat.setdefault('n_actuators', 3)

    return flat


def _infer_task_from_path(name: str) -> Optional[str]:
    """Infer task name from config path (e.g., 'path_following/curriculum/level_1' -> 'path_following')."""
    parts = name.split('/')
    if parts and parts[0] in TASKS:
        return parts[0]
    return None


def get_raw_default_config() -> Dict[str, Any]:
    """
    Get the default configuration as raw YAML structure (nested).

    Returns:
        Dictionary with nested YAML structure.
    """
    defaults_path = CONFIG_DIR / 'defaults.yaml'

    if defaults_path.exists() and HAS_YAML:
        return _load_yaml(defaults_path)

    # Fallback to minimal hardcoded defaults
    return {
        'simulation': {'step_size': 0.1, 'max_steps': 2000},
        'reward_weights': {
            'tracking': 1.0,
            'position_tracking': 1.0,
            'trajectory_tracking': 1.0,
            'obstacle_avoidance': 0.5,
            'energy': 0.1,
            'smoothness': 0.1,
        }
    }


def get_default_config() -> Dict[str, Any]:
    """
    Get the default configuration dictionary (flattened for AUVEnv).

    Returns:
        Flattened dictionary with default environment parameters.

    Note:
        Vehicle-specific parameters are NOT included here.
        They are managed by vehicle configs (e.g., Remus100Config).
    """
    raw_config = get_raw_default_config()
    return _flatten_config(raw_config)


def load_task_config(task_name: str) -> Dict[str, Any]:
    """
    Load task-specific default configuration.

    Args:
        task_name: Task name ('path_following', 'hover', etc.)

    Returns:
        Task configuration dictionary, or empty dict if not found.
    """
    task_path = CONFIG_DIR / task_name / 'default.yaml'
    if task_path.exists():
        return _load_yaml(task_path)
    return {}


def load_config(name: str) -> Dict[str, Any]:
    """
    Load a configuration preset by name (raw, no composition).

    Args:
        name: Preset path (e.g., 'path_following/curriculum/level_1')

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If preset not found
    """
    config_path = CONFIG_DIR / f"{name}.yaml"

    if not config_path.exists():
        config_path = CONFIG_DIR / f"{name}.yml"

    if not config_path.exists():
        available = list_configs()
        raise FileNotFoundError(
            f"Configuration '{name}' not found. Available: {available}"
        )

    return _load_yaml(config_path)


def compose_config(
    name: Optional[str] = None,
    task: Optional[str] = None,
    **overrides
) -> Dict[str, Any]:
    """
    Compose a configuration with Hydra-like merging.

    Composition order (later overrides earlier):
        1. defaults.yaml
        2. {task}/default.yaml (task inferred from path or explicit)
        3. preset config (if name specified)
        4. runtime overrides

    Args:
        name: Preset path (e.g., 'path_following/curriculum/level_1')
        task: Task name override (usually inferred from path)
        **overrides: Runtime parameter overrides

    Returns:
        Composed configuration dictionary

    Example:
        # Defaults only
        config = compose_config()

        # Defaults + task default
        config = compose_config(task='hover')

        # Full composition (task inferred from path)
        config = compose_config('path_following/curriculum/level_1')

        # With runtime overrides
        config = compose_config('path_following/curriculum/level_1',
                                reward_weights={'tracking': 2.0})
    """
    # Start with defaults
    config = get_default_config()

    # Load preset if specified
    preset_config = {}
    if name is not None:
        preset_config = load_config(name)

    # Determine task: explicit > inferred from path > preset field > None
    effective_task = task
    if effective_task is None and name is not None:
        effective_task = _infer_task_from_path(name)
    if effective_task is None:
        effective_task = preset_config.get('task')

    # Merge task defaults if we have a task
    if effective_task:
        task_config = load_task_config(effective_task)
        config = _deep_merge(config, task_config)

    # Merge preset config
    if preset_config:
        config = _deep_merge(config, preset_config)

    # Apply runtime overrides
    if overrides:
        config = _deep_merge(config, overrides)

    return config


def list_configs() -> List[str]:
    """
    List all available configuration presets.

    Returns:
        List of preset paths (e.g., ['path_following/curriculum/level_1', ...])
    """
    configs = []

    for task in TASKS:
        task_dir = CONFIG_DIR / task
        if not task_dir.exists():
            continue

        # Add task default
        if (task_dir / 'default.yaml').exists():
            configs.append(f"{task}/default")

        # Add subcategories
        for category in ['curriculum', 'benchmarks', 'safe_rl', 'tests']:
            category_dir = task_dir / category
            if category_dir.exists():
                for f in category_dir.iterdir():
                    if f.suffix in ['.yaml', '.yml']:
                        configs.append(f"{task}/{category}/{f.stem}")

    return sorted(configs)


def list_tasks() -> List[str]:
    """List available tasks."""
    return [t for t in TASKS if (CONFIG_DIR / t / 'default.yaml').exists()]


def create_env_from_config(name: str, task: Optional[str] = None, render_mode: Optional[str] = None, **overrides):
    """
    Create an AUVEnv instance from a composed configuration.

    Args:
        name: Preset path (e.g., 'path_following/curriculum/level_1')
        task: Task name override
        render_mode: Rendering mode ('human' or 'rgb_array')
        **overrides: Parameters to override from preset

    Returns:
        AUVEnv instance

    Example:
        env = create_env_from_config('path_following/curriculum/level_1')
        env = create_env_from_config('hover/benchmarks/hover_stability')
        env = create_env_from_config('path_following/tests/reward_test', render_mode='human')
    """
    from ..envs import AUVEnv
    from ..envs.world import WorldConfig

    # Use compose_config for proper merging
    composed = compose_config(name, task=task, **overrides)

    # Extract AUVEnv-specific arguments
    env_kwargs = {
        'config': composed,  # Pass full config as base config
    }

    # Add render_mode if specified
    if render_mode is not None:
        env_kwargs['render_mode'] = render_mode

    # Extract task
    if 'task' in composed:
        env_kwargs['task'] = composed['task']

    # Extract rewards
    if 'rewards' in composed:
        env_kwargs['rewards'] = composed['rewards']

    # Extract reward_weights
    if 'reward_weights' in composed:
        env_kwargs['reward_weights'] = composed['reward_weights']

    # Convert world dict to WorldConfig
    if 'world' in composed and isinstance(composed['world'], dict):
        env_kwargs['world'] = WorldConfig.create(**composed['world'])

    return AUVEnv(**env_kwargs)


# Export public API
__all__ = [
    'CONFIG_DIR',
    'TASKS',
    'get_default_config',
    'get_raw_default_config',
    'load_config',
    'load_task_config',
    'compose_config',
    'list_configs',
    'list_tasks',
    'create_env_from_config',
]
