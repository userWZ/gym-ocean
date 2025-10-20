"""
Main scenario generator that uses the registry system.
"""

from .registry import get_registry, create_scenario as create_from_registry


class ScenarioGenerator:
    """
    统一的场景生成器，使用注册表系统
    """

    def __init__(self, config):
        """
        初始化场景生成器

        Args:
            config: 环境配置字典
        """
        self.config = config
        self.registry = get_registry()

    def generate_scenario(self, scenario_name):
        """
        生成指定场景

        Args:
            scenario_name: 场景名称

        Returns:
            ScenarioConfig: 场景配置对象

        Raises:
            ValueError: 如果场景名称无效
        """
        scenario = create_from_registry(scenario_name, self.config)
        return scenario.generate()

    def get_available_scenarios(self):
        """
        获取所有可用场景列表

        Returns:
            list: 场景名称列表
        """
        return self.registry.list_scenarios()

    def get_scenario_description(self, scenario_name):
        """
        获取场景描述信息

        Args:
            scenario_name: 场景名称

        Returns:
            dict: 场景信息字典
        """
        scenario_class = self.registry.get(scenario_name)
        if scenario_class is None:
            return None

        return {
            'name': scenario_class.name,
            'category': scenario_class.category,
            'description': scenario_class.description,
            'difficulty': scenario_class.difficulty
        }

    def get_scenarios_by_category(self):
        """
        按类别获取场景信息

        Returns:
            dict: 类别到场景列表的字典
        """
        return self.registry.get_scenarios_by_category()