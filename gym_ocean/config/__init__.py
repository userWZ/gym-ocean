"""
gym-ocean 环境的配置系统。

支持类似 Hydra 的配置组合：
    defaults.yaml → {task}/default.yaml → preset.yaml → 运行时覆盖

目录结构：
    config/
    ├── __init__.py              # 配置加载工具
    ├── defaults.yaml            # 全局仿真参数
    ├── path_following/          # 任务文件夹
    │   ├── default.yaml         # 任务默认奖励/权重
    │   ├── curriculum/
    │   │   ├── level_1.yaml
    │   │   └── ...
    │   ├── benchmarks/
    │   └── safe_rl/
    ├── hover/
    │   ├── default.yaml
    │   └── ...
    └── ...

用法：
    from gym_ocean.config import load_config, compose_config

    # 加载原始配置
    config = load_config('path_following/curriculum/level_1')

    # 组合配置（defaults + 任务默认值 + 预设）
    config = compose_config('path_following/curriculum/level_1')

    # 创建环境
    env = create_env_from_config('path_following/curriculum/level_1')
"""

from pathlib import Path
from typing import Any, Dict, List, Optional
import copy

# 尝试导入 yaml
try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False
    import json

# Import config dataclasses
from .env_config import (
    EnvConfig,
    SimulationConfig,
    NavigationConfig,
    ObservationConfig,
    SonarConfig,
    SensorConfig,
    EnergyConfig,
    VehicleConfig,
)

# Import world config classes
from .world_config import (
    WorldConfig,
    PathConfig,
    OceanConfig,
    ObstacleConfig,
    TerrainConfig,
    BoundsConfig,
)

# 配置目录
CONFIG_DIR = Path(__file__).parent

# 可用任务（包含 default.yaml 的目录）
TASKS = ['path_following', 'hover', 'trajectory_tracking', 'docking', 'area_coverage', 'data_collection']


def _load_yaml(path: Path) -> Dict[str, Any]:
    """加载 YAML 文件。"""
    if not HAS_YAML:
        raise ImportError(
            "加载配置需要 PyYAML。"
            "使用 pip install pyyaml 安装"
        )
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """深度合并两个字典，覆盖项优先。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _infer_task_from_path(name: str) -> Optional[str]:
    """从配置路径推断任务名（如 'path_following/curriculum/level_1' → 'path_following'）。"""
    parts = name.split('/')
    if parts and parts[0] in TASKS:
        return parts[0]
    return None


def get_default_config() -> Dict[str, Any]:
    """
    获取默认配置（嵌套 YAML 结构）。

    Returns:
        包含嵌套 YAML 结构的字典。
    """
    defaults_path = CONFIG_DIR / 'defaults.yaml'

    if defaults_path.exists() and HAS_YAML:
        return _load_yaml(defaults_path)

    # 回退到最小的硬编码默认值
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


def load_task_default_config(task_name: str) -> Dict[str, Any]:
    """
    加载任务默认配置。

    Args:
        task_name: 任务名（如 'path_following'、'hover'）

    Returns:
        任务配置字典，若不存在则为空字典。
    """
    task_path = CONFIG_DIR / task_name / 'default.yaml'
    if task_path.exists():
        return copy.deepcopy(_load_yaml(task_path))
    return {}


def load_config(name: str) -> Dict[str, Any]:
    """
    按名称加载配置预设（原始，不做组合）。

    Args:
        name: 预设路径（例如 'path_following/curriculum/level_1'）

    Returns:
        配置字典

    Raises:
        FileNotFoundError: 当预设不存在时抛出
    """
    config_path = CONFIG_DIR / f"{name}.yaml"

    if not config_path.exists():
        config_path = CONFIG_DIR / f"{name}.yml"

    if not config_path.exists():
        available = list_configs()
        raise FileNotFoundError(
            f"未找到配置 '{name}'。可用预设：{available}"
        )

    return copy.deepcopy(_load_yaml(config_path))


def compose_config(
    name: Optional[str] = None,
    task: Optional[str] = None,
    **overrides
) -> Dict[str, Any]:
    """
    以类似 Hydra 的方式组合配置。

    合并顺序（后者覆盖前者）：
        1. defaults.yaml
        2. {task}/default.yaml（从路径推断或显式提供）
        3. 预设配置（若指定 name）
        4. 运行时覆盖

    Args:
        name: 预设路径（如 'path_following/curriculum/level_1'）
        task: 任务名覆盖（通常由路径推断）
        **overrides: 运行时参数覆盖

    Returns:
        组合后的配置字典

    示例：
        # 仅默认配置
        config = compose_config()

        # 默认 + 任务默认
        config = compose_config(task='hover')

        # 完整组合（任务由路径推断）
        config = compose_config('path_following/curriculum/level_1')

        # 带运行时覆盖
        config = compose_config('path_following/curriculum/level_1',
                                reward_weights={'tracking': 2.0})
    """
    # 从默认配置开始
    config = get_default_config()

    # 若指定预设则加载
    preset_config = {}
    if name is not None:
        preset_config = load_config(name)

    # 确定任务：显式 > 路径推断 > 预设字段 > None
    effective_task = task
    if effective_task is None and name is not None:
        effective_task = _infer_task_from_path(name)
    if effective_task is None:
        effective_task = preset_config.get('task')

    # 若存在任务则合并任务默认
    if effective_task:
        task_config = load_task_default_config(effective_task)
        config = _deep_merge(config, task_config)

    # 合并预设配置
    if preset_config:
        config = _deep_merge(config, preset_config)

    # 应用运行时覆盖
    if overrides:
        config = _deep_merge(config, copy.deepcopy(overrides))

    return config


def list_configs() -> List[str]:
    """
    列出所有可用的配置预设。

    Returns:
        预设路径列表（如 ['path_following/curriculum/level_1', ...]）
    """
    configs = []

    for task in TASKS:
        task_dir = CONFIG_DIR / task
        if not task_dir.exists():
            continue

        # 加入任务默认
        if (task_dir / 'default.yaml').exists():
            configs.append(f"{task}/default")

        # 加入子分类
        for category in ['curriculum', 'benchmarks', 'safe_rl', 'tests']:
            category_dir = task_dir / category
            if category_dir.exists():
                for f in category_dir.iterdir():
                    if f.suffix in ['.yaml', '.yml']:
                        configs.append(f"{task}/{category}/{f.stem}")

    return sorted(configs)


def list_tasks() -> List[str]:
    """列出可用的任务列表。"""
    return [t for t in TASKS if (CONFIG_DIR / t / 'default.yaml').exists()]


def load_env_config(name: Optional[str] = None, task: Optional[str] = None, **overrides) -> EnvConfig:
    """
    加载并组合配置，返回规范化的 EnvConfig 实例。

    这是推荐的配置加载方式，返回结构化的 EnvConfig 对象，
    支持类型检查和 IDE 自动补全。

    Args:
        name: 预设路径（如 'path_following/default'）
        task: 任务名覆盖
        **overrides: 运行时参数覆盖

    Returns:
        EnvConfig 实例

    示例：
        # 加载预设配置
        config = load_env_config('path_following/default')

        # 带运行时覆盖
        config = load_env_config(
            'path_following/default',
            simulation={'max_steps': 2000}
        )

        # 仅默认配置
        config = load_env_config()
    """
    raw = compose_config(name, task=task, **overrides)
    return EnvConfig.from_dict(raw)


def create_env_from_config(name: str, task: Optional[str] = None, render_mode: Optional[str] = None, **overrides):
    """
    通过组合配置创建一个 AUVEnv 实例。

    Args:
        name: 预设路径（如 'path_following/curriculum/level_1'）
        task: 任务名覆盖
        render_mode: 渲染模式（'human' 或 'rgb_array'）
        **overrides: 需要覆盖的预设参数

    Returns:
        AUVEnv 实例

    示例：
        env = create_env_from_config('path_following/curriculum/level_1')
        env = create_env_from_config('hover/benchmarks/hover_stability')
        env = create_env_from_config('path_following/tests/reward_test', render_mode='human')
    """
    from ..envs import AUVEnv

    # 使用 EnvConfig 加载并解析配置
    env_config = load_env_config(name, task=task, **overrides)

    return AUVEnv(env_config=env_config, render_mode=render_mode)


# 导出公共 API
__all__ = [
    # Constants
    'CONFIG_DIR',
    'TASKS',
    # Config dataclasses
    'EnvConfig',
    'SimulationConfig',
    'NavigationConfig',
    'ObservationConfig',
    'SonarConfig',
    'SensorConfig',
    'EnergyConfig',
    'VehicleConfig',
    # World config classes
    'WorldConfig',
    'PathConfig',
    'OceanConfig',
    'ObstacleConfig',
    'TerrainConfig',
    'BoundsConfig',
    # Functions
    'load_env_config',
    'create_env_from_config',
    'compose_config',
    'list_configs',
    'list_tasks',
]
