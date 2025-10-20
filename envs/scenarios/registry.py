"""
Scenario registry system for automatic discovery and registration.
"""

import importlib
import os
from pathlib import Path
from typing import Dict, Type, Optional

from .base import BaseScenario


class ScenarioRegistry:
    """
    场景注册表，自动发现和管理所有场景类
    """

    def __init__(self):
        self._scenarios: Dict[str, Type[BaseScenario]] = {}
        self._discover_scenarios()

    def _discover_scenarios(self):
        """
        自动发现并注册所有场景类
        """
        scenarios_dir = Path(__file__).parent
        category_dirs = ['training', 'moving', 'missions', 'test']

        for category in category_dirs:
            category_path = scenarios_dir / category
            if not category_path.exists():
                continue

            # 扫描目录中的所有Python文件
            for file_path in category_path.glob('*.py'):
                if file_path.name == '__init__.py':
                    continue

                # 构建模块路径
                module_name = f".{category}.{file_path.stem}"

                try:
                    # 动态导入模块
                    module = importlib.import_module(module_name, package='gym_ocean.envs.scenarios')

                    # 查找场景类
                    for attr_name in dir(module):
                        attr = getattr(module, attr_name)
                        if (isinstance(attr, type) and
                            issubclass(attr, BaseScenario) and
                            attr != BaseScenario):
                            # 注册场景
                            scenario_name = attr.name
                            if scenario_name and scenario_name != "base_scenario":
                                self._scenarios[scenario_name] = attr
                                # Only print during initial discovery
                                if not hasattr(self, '_discovery_done'):
                                    print(f"Registered scenario: {scenario_name} from {module_name}")
                except Exception as e:
                    pass  # Silently skip failed imports

        self._discovery_done = True

    def register(self, name: str, scenario_class: Type[BaseScenario]):
        """
        手动注册场景类

        Args:
            name: 场景名称
            scenario_class: 场景类
        """
        self._scenarios[name] = scenario_class

    def get(self, name: str) -> Optional[Type[BaseScenario]]:
        """
        获取场景类

        Args:
            name: 场景名称

        Returns:
            场景类或None
        """
        return self._scenarios.get(name)

    def list_scenarios(self) -> list:
        """
        列出所有可用场景

        Returns:
            场景名称列表
        """
        return list(self._scenarios.keys())

    def get_scenarios_by_category(self) -> dict:
        """
        按类别获取场景列表

        Returns:
            类别到场景列表的字典
        """
        categories = {}
        for name, scenario_class in self._scenarios.items():
            category = scenario_class.category
            if category not in categories:
                categories[category] = []
            categories[category].append({
                'name': name,
                'description': scenario_class.description,
                'difficulty': scenario_class.difficulty
            })
        return categories

    def create_scenario(self, name: str, config: dict):
        """
        创建场景实例

        Args:
            name: 场景名称
            config: 环境配置

        Returns:
            场景实例

        Raises:
            ValueError: 如果场景不存在
        """
        scenario_class = self.get(name)
        if scenario_class is None:
            available = self.list_scenarios()
            raise ValueError(f"Unknown scenario: {name}. Available: {available}")

        return scenario_class(config)


# 全局注册表实例
_registry = None


def get_registry() -> ScenarioRegistry:
    """
    获取全局场景注册表

    Returns:
        ScenarioRegistry: 场景注册表实例
    """
    global _registry
    if _registry is None:
        _registry = ScenarioRegistry()
    return _registry


def register_scenario(name: str, scenario_class: Type[BaseScenario]):
    """
    注册场景类到全局注册表

    Args:
        name: 场景名称
        scenario_class: 场景类
    """
    get_registry().register(name, scenario_class)


def get_scenario(name: str) -> Optional[Type[BaseScenario]]:
    """
    从全局注册表获取场景类

    Args:
        name: 场景名称

    Returns:
        场景类或None
    """
    return get_registry().get(name)


def list_scenarios() -> list:
    """
    列出所有可用场景

    Returns:
        场景名称列表
    """
    return get_registry().list_scenarios()


def create_scenario(name: str, config: dict):
    """
    创建场景实例

    Args:
        name: 场景名称
        config: 环境配置

    Returns:
        场景实例
    """
    return get_registry().create_scenario(name, config)