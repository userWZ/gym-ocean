"""
YAML 配置加载与组合。

支持类似 Hydra 的配置组合：
    defaults.yaml -> {task}/default.yaml -> preset.yaml -> 运行时覆盖
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
    HAS_YAML = True
except ImportError:
    HAS_YAML = False

CONFIG_DIR = Path(__file__).resolve().parent.parent

TASKS = [
    'path_following', 'hover', 'trajectory_tracking',
    'docking', 'data_collection', 'terrain_following', 'terrain_following_v2', 'tidal_nav',
    'waypoint_nav', 'depth_tracking', 'target_tracking',
]


def _load_yaml(path: Path) -> Dict[str, Any]:
    """加载 YAML 文件。"""
    if not HAS_YAML:
        raise ImportError("加载配置需要 PyYAML。使用 pip install pyyaml 安装")
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """深度合并两个字典，覆盖项优先。结果是新 dict，不修改输入。"""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _infer_task_from_path(name: str) -> Optional[str]:
    """从配置路径推断任务名。"""
    parts = name.split('/')
    if parts and parts[0] in TASKS:
        return parts[0]
    return None


def get_default_config() -> Dict[str, Any]:
    """获取默认配置（嵌套 YAML 结构）。"""
    defaults_path = CONFIG_DIR / 'defaults.yaml'
    if defaults_path.exists() and HAS_YAML:
        return _load_yaml(defaults_path)

    return {
        'step_size': 0.1,
        'max_steps': 2000,
        'reward_weights': {
            'tracking': 1.0,
            'obstacle_avoidance': 0.5,
            'energy': 0.1,
            'smoothness': 0.1,
        }
    }


def load_task_default_config(task_name: str) -> Dict[str, Any]:
    """加载任务默认配置。"""
    task_path = CONFIG_DIR / task_name / 'default.yaml'
    if task_path.exists():
        return _load_yaml(task_path)
    return {}


def load_config(name: str) -> Dict[str, Any]:
    """按名称加载配置预设（原始，不做组合）。"""
    config_path = CONFIG_DIR / f"{name}.yaml"
    if not config_path.exists():
        config_path = CONFIG_DIR / f"{name}.yml"
    if not config_path.exists():
        available = list_configs()
        raise FileNotFoundError(
            f"未找到配置 '{name}'。可用预设：{available}"
        )
    return _load_yaml(config_path)


def compose_config(
    name: Optional[str] = None,
    task: Optional[str] = None,
    **overrides
) -> Dict[str, Any]:
    """
    以类似 Hydra 的方式组合配置。

    合并顺序（后者覆盖前者）：
        1. defaults.yaml
        2. {task}/default.yaml
        3. 预设配置（若指定 name）
        4. 运行时覆盖
    """
    config = get_default_config()

    preset_config = {}
    if name is not None:
        preset_config = load_config(name)

    effective_task = task
    if effective_task is None and name is not None:
        effective_task = _infer_task_from_path(name)
    if effective_task is None:
        effective_task = preset_config.get('task')

    if effective_task:
        task_config = load_task_default_config(effective_task)
        config = _deep_merge(config, task_config)

    if preset_config:
        config = _deep_merge(config, preset_config)

    if overrides:
        config = _deep_merge(config, overrides)

    return config


def list_configs() -> List[str]:
    """列出所有可用的配置预设（自动扫描子目录）。"""
    configs = []

    for task in TASKS:
        task_dir = CONFIG_DIR / task
        if not task_dir.exists():
            continue

        if (task_dir / 'default.yaml').exists():
            configs.append(f"{task}/default")

        for sub in sorted(task_dir.iterdir()):
            if not sub.is_dir():
                continue
            for f in sorted(sub.iterdir()):
                if f.suffix in ('.yaml', '.yml'):
                    configs.append(f"{task}/{sub.name}/{f.stem}")

    for sub in sorted(CONFIG_DIR.iterdir()):
        if not sub.is_dir() or sub.name in TASKS or sub.name.startswith('_'):
            continue
        for f in sorted(sub.iterdir()):
            if f.suffix in ('.yaml', '.yml'):
                configs.append(f"{sub.name}/{f.stem}")

    return sorted(configs)


def list_tasks() -> List[str]:
    """列出可用的任务列表。"""
    return [t for t in TASKS if (CONFIG_DIR / t / 'default.yaml').exists()]
