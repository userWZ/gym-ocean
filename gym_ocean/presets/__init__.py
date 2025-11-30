"""
Preset configuration system for gym-ocean environments.

Provides predefined configurations for common training scenarios.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union
import json

# Try to import yaml, fall back to json-only if not available
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False


# Preset directory
PRESETS_DIR = Path(__file__).parent


def load_preset(name: str) -> Dict[str, Any]:
    """
    Load a preset configuration by name.

    Args:
        name: Preset name (e.g., 'curriculum/level_1', 'benchmarks/hover_stability')

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If preset not found
        ValueError: If preset format is invalid
    """
    # Try different file extensions
    for ext in ['.yaml', '.yml', '.json']:
        preset_path = PRESETS_DIR / f"{name}{ext}"
        if preset_path.exists():
            return _load_file(preset_path)

    # Check built-in presets
    if name in BUILTIN_PRESETS:
        return BUILTIN_PRESETS[name].copy()

    available = list_presets()
    raise FileNotFoundError(
        f"Preset '{name}' not found. Available presets: {available}"
    )


def _load_file(path: Path) -> Dict[str, Any]:
    """Load configuration from file."""
    with open(path, 'r') as f:
        if path.suffix in ['.yaml', '.yml']:
            if not HAS_YAML:
                raise ImportError("PyYAML is required to load YAML presets. Install with: pip install pyyaml")
            return yaml.safe_load(f)
        else:
            return json.load(f)


def list_presets() -> list:
    """
    List all available presets.

    Returns:
        List of preset names
    """
    presets = list(BUILTIN_PRESETS.keys())

    # Scan preset directories
    for category in ['curriculum', 'benchmarks', 'safe_rl']:
        category_dir = PRESETS_DIR / category
        if category_dir.exists():
            for f in category_dir.iterdir():
                if f.suffix in ['.yaml', '.yml', '.json']:
                    presets.append(f"{category}/{f.stem}")

    return sorted(set(presets))


def save_preset(name: str, config: Dict[str, Any], format: str = 'yaml') -> None:
    """
    Save a configuration as a preset.

    Args:
        name: Preset name (e.g., 'custom/my_preset')
        config: Configuration dictionary
        format: File format ('yaml' or 'json')
    """
    ext = '.yaml' if format == 'yaml' else '.json'
    preset_path = PRESETS_DIR / f"{name}{ext}"

    # Create directory if needed
    preset_path.parent.mkdir(parents=True, exist_ok=True)

    with open(preset_path, 'w') as f:
        if format == 'yaml' and HAS_YAML:
            yaml.dump(config, f, default_flow_style=False)
        else:
            json.dump(config, f, indent=2)


# ============================================================
# Built-in Presets
# ============================================================

BUILTIN_PRESETS = {
    # Curriculum learning presets
    'curriculum/level_1': {
        'task': 'path_following',
        'rewards': ['tracking'],
        'reward_weights': {'tracking': 1.0},
        'world': {
            'path': {'type': 'straight', 'n_waypoints': 3},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'none'},
            'terrain': {'preset': 'flat'},
        },
    },

    'curriculum/level_2': {
        'task': 'path_following',
        'rewards': ['tracking', 'energy'],
        'reward_weights': {'tracking': 1.0, 'energy': 0.1},
        'world': {
            'path': {'type': 'curved', 'n_waypoints': 5},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'none'},
            'terrain': {'preset': 'flat'},
        },
    },

    'curriculum/level_3': {
        'task': 'path_following',
        'rewards': ['tracking', 'obstacle_avoidance', 'energy'],
        'reward_weights': {'tracking': 1.0, 'obstacle_avoidance': 0.5, 'energy': 0.1},
        'world': {
            'path': {'type': 'curved', 'n_waypoints': 5},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'sparse'},
            'terrain': {'preset': 'flat'},
        },
    },

    'curriculum/level_4': {
        'task': 'path_following',
        'rewards': ['tracking', 'obstacle_avoidance', 'energy', 'smoothness'],
        'reward_weights': {
            'tracking': 1.0,
            'obstacle_avoidance': 1.0,
            'energy': 0.1,
            'smoothness': 0.1,
        },
        'world': {
            'path': {'type': 'random_3d', 'n_waypoints': 7},
            'ocean': {'preset': 'moderate'},
            'obstacles': {'preset': 'sparse'},
            'terrain': {'preset': 'slope'},
        },
    },

    'curriculum/level_5': {
        'task': 'path_following',
        'rewards': ['tracking', 'obstacle_avoidance', 'energy', 'smoothness', 'safety'],
        'reward_weights': {
            'tracking': 1.0,
            'obstacle_avoidance': 1.5,
            'energy': 0.1,
            'smoothness': 0.1,
            'safety': 0.2,
        },
        'world': {
            'path': {'type': 'random_3d', 'n_waypoints': 10},
            'ocean': {'preset': 'rough'},
            'obstacles': {'preset': 'dense'},
            'terrain': {'preset': 'complex'},
        },
    },

    # Benchmark presets
    'benchmarks/path_accuracy': {
        'task': 'path_following',
        'rewards': ['tracking'],
        'reward_weights': {'tracking': 1.0},
        'world': {
            'path': {'type': 'curved', 'n_waypoints': 10},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'none'},
        },
        'task_config': {
            'max_cross_track_error': 10.0,
        },
    },

    'benchmarks/hover_stability': {
        'task': 'hover',
        'rewards': ['position_tracking', 'smoothness'],
        'reward_weights': {'position_tracking': 1.0, 'smoothness': 0.3},
        'world': {
            'path': {'type': 'hover', 'hover_position': [0, 0, -10]},
            'ocean': {'preset': 'moderate'},
            'obstacles': {'preset': 'none'},
        },
        'task_config': {
            'position_tolerance': 0.5,
            'hold_duration': 200,
        },
    },

    'benchmarks/energy_efficiency': {
        'task': 'path_following',
        'rewards': ['tracking', 'energy_efficiency'],
        'reward_weights': {'tracking': 0.5, 'energy_efficiency': 1.0},
        'world': {
            'path': {'type': 'random_3d', 'n_waypoints': 7},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'none'},
        },
    },

    'benchmarks/obstacle_avoidance': {
        'task': 'path_following',
        'rewards': ['tracking', 'obstacle_avoidance'],
        'reward_weights': {'tracking': 0.5, 'obstacle_avoidance': 1.0},
        'world': {
            'path': {'type': 'curved', 'n_waypoints': 5},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'dense', 'placement': 'on_path'},
        },
    },

    # Safe RL presets
    'safe_rl/constrained_navigation': {
        'task': 'path_following',
        'rewards': ['tracking', 'energy'],
        'reward_weights': {'tracking': 1.0, 'energy': 0.1},
        'costs': ['collision', 'velocity', 'attitude'],
        'cost_configs': {
            'collision': {'safety_distance': 3.0},
            'velocity': {'max_linear_velocity': 2.5},
        },
        'world': {
            'path': {'type': 'random_3d'},
            'ocean': {'preset': 'moderate'},
            'obstacles': {'preset': 'sparse'},
        },
    },

    'safe_rl/hover_with_constraints': {
        'task': 'hover',
        'rewards': ['position_tracking'],
        'reward_weights': {'position_tracking': 1.0},
        'costs': ['collision', 'velocity', 'attitude', 'depth'],
        'world': {
            'path': {'type': 'hover', 'hover_position': [0, 0, -10]},
            'ocean': {'preset': 'moderate'},
            'obstacles': {'preset': 'sparse'},
        },
    },

    'safe_rl/energy_constrained': {
        'task': 'path_following',
        'rewards': ['tracking'],
        'reward_weights': {'tracking': 1.0},
        'costs': ['collision', 'energy'],
        'cost_configs': {
            'energy': {'energy_budget': 30000.0},
        },
        'world': {
            'path': {'type': 'random_3d'},
            'ocean': {'preset': 'calm'},
            'obstacles': {'preset': 'none'},
        },
    },
}


def get_preset_info(name: str) -> Dict[str, Any]:
    """
    Get information about a preset without loading full config.

    Args:
        name: Preset name

    Returns:
        Dictionary with preset metadata
    """
    try:
        config = load_preset(name)
        return {
            'name': name,
            'task': config.get('task', 'unknown'),
            'rewards': config.get('rewards', []),
            'costs': config.get('costs', []),
            'has_obstacles': config.get('world', {}).get('obstacles', {}).get('preset', 'none') != 'none',
            'ocean_preset': config.get('world', {}).get('ocean', {}).get('preset', 'calm'),
        }
    except FileNotFoundError:
        return {'name': name, 'error': 'not found'}


def create_env_from_preset(name: str, **overrides):
    """
    Create an AUVEnv instance from a preset.

    Args:
        name: Preset name
        **overrides: Parameters to override from preset

    Returns:
        AUVEnv instance
    """
    from ..envs import AUVEnv
    from ..core import WorldConfig

    config = load_preset(name)
    config.update(overrides)

    # Convert world dict to WorldConfig
    if 'world' in config and isinstance(config['world'], dict):
        world_dict = config.pop('world')
        config['world'] = WorldConfig.create(**world_dict)

    return AUVEnv(**config)
