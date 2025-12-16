
from typing import Any, List, Tuple, TYPE_CHECKING
import numpy as np

if TYPE_CHECKING:
    from ...config import OceanConfig, BoundsConfig
    
from .ocean_environment import OceanEnvironment
from .configs import (
    get_ocean_preset,
    OceanConfig as FullOceanConfig,
    EddyFieldConfig,
    EddyConfig,
)

class OceanGenerator:
    """
    生成海洋环境条件。
    
    处理海流、湍流和涡流场的创建，
    确保满足地形和障碍物的约束。
    """
    
    def generate(
        self,
        config: 'OceanConfig',
        bounds: 'BoundsConfig',
        terrain: Any,
        obstacles: List[Any],
        initial_auv_pos: np.ndarray
    ) -> OceanEnvironment:
        """
        生成海流环境，涡流需要满足以下约束:

        1. 涡流深度范围与地形配合
        2. 涡流不能在障碍物附近
        3. 涡流不能在 AUV 初始位置附近
        4. 涡流之间保持合理间距（避免过密）
        5. 涡流密度不能过高，确保任务可完成

        Args:
            config: 海流配置
            bounds: 边界配置
            terrain: 地形对象
            obstacles: 障碍物列表
            initial_auv_pos: AUV 初始位置

        Returns:
            OceanEnvironment 对象
        """
        # 获取基础预设配置
        preset = config.preset
        ocean_config = get_ocean_preset(preset)

        # 如果涡流未启用，直接返回
        if not ocean_config.eddy_field.enabled:
            return OceanEnvironment(config=ocean_config)

        # 计算地形约束的深度范围
        if terrain is not None:
            # 获取地形的最深点
            min_seafloor_z = terrain.min_seafloor_z
            # 涡流深度范围应该在水面和海底之间
            eddy_depth_range = (min_seafloor_z + 5.0, bounds.z_max - 2.0)
        else:
            eddy_depth_range = (bounds.z_min + 5.0, bounds.z_max - 2.0)

        # 计算约束后的涡流
        constrained_eddies = self._generate_constrained_eddies(
            ocean_config.eddy_field,
            bounds,
            obstacles,
            initial_auv_pos,
            eddy_depth_range
        )

        # 创建新的涡流场配置
        new_eddy_config = EddyFieldConfig(
            enabled=True,
            model=ocean_config.eddy_field.model,
            count=0,  # 使用固定的 eddies 列表
            strength_range=ocean_config.eddy_field.strength_range,
            radius_range=ocean_config.eddy_field.radius_range,
            eddies=constrained_eddies if constrained_eddies else None,
            cutoff_factor=ocean_config.eddy_field.cutoff_factor,
        )

        # 如果没有有效的涡流，禁用涡流场
        if not constrained_eddies:
            new_eddy_config.enabled = False

        # 创建新的海流配置
        new_ocean_config = FullOceanConfig(
            mean_current=ocean_config.mean_current,
            eddy_field=new_eddy_config,
            turbulence=ocean_config.turbulence,
            seed=ocean_config.seed,
            dt=ocean_config.dt,
            bounds=(bounds.x_bounds, bounds.y_bounds),
        )

        return OceanEnvironment(config=new_ocean_config)

    def _generate_constrained_eddies(
        self,
        eddy_config: Any,
        bounds: 'BoundsConfig',
        obstacles: List[Any],
        initial_auv_pos: np.ndarray,
        depth_range: Tuple[float, float],
        auv_safety_distance: float = 30.0,
        obstacle_safety_distance: float = 20.0,
        min_eddy_separation_factor: float = 2.5,
        max_eddy_density: float = 0.0001,  # 每平方米最多涡流数
    ) -> List[Any]:
        """
        生成满足约束条件的涡流列表。
        """
        # 如果配置了固定涡流，验证并返回
        if eddy_config.eddies is not None:
            return self._validate_fixed_eddies(
                eddy_config.eddies,
                obstacles,
                initial_auv_pos,
                depth_range,
                auv_safety_distance,
                obstacle_safety_distance
            )

        # 计算区域面积和最大涡流数
        x_min, x_max = bounds.x_bounds
        y_min, y_max = bounds.y_bounds
        area = (x_max - x_min) * (y_max - y_min)

        # 限制涡流数量（避免过密）
        max_count = max(1, int(area * max_eddy_density))
        target_count = min(eddy_config.count, max_count)

        if target_count == 0:
            return []

        eddies = []
        max_radius = eddy_config.radius_range[1]
        margin = max_radius * 1.5

        # 提取障碍物位置用于快速检查
        obstacle_positions = []
        for obs in obstacles:
            if hasattr(obs, 'position'):
                obstacle_positions.append(obs.position[:2])

        for _ in range(target_count):
            for attempt in range(100):  # 增加尝试次数
                # 随机参数
                radius = np.random.uniform(*eddy_config.radius_range)
                strength = np.random.uniform(*eddy_config.strength_range)
                rotation = np.random.choice([-1, 1])

                # 随机位置（带边界 margin）
                x = np.random.uniform(x_min + margin, x_max - margin)
                y = np.random.uniform(y_min + margin, y_max - margin)
                center = np.array([x, y])

                # 检查与 AUV 初始位置的距离
                dist_to_auv = np.linalg.norm(center - initial_auv_pos[:2])
                if dist_to_auv < auv_safety_distance:
                    continue

                # 检查与障碍物的距离
                too_close_to_obstacle = False
                for obs_pos in obstacle_positions:
                    if np.linalg.norm(center - obs_pos) < obstacle_safety_distance + radius:
                        too_close_to_obstacle = True
                        break
                if too_close_to_obstacle:
                    continue

                # 检查与已有涡流的间距
                too_close_to_eddy = False
                for existing in eddies:
                    dist = np.linalg.norm(center - existing.center)
                    min_separation = min_eddy_separation_factor * (radius + existing.radius)
                    if dist < min_separation:
                        too_close_to_eddy = True
                        break
                if too_close_to_eddy:
                    continue

                # 所有约束都满足，添加涡流
                eddy = EddyConfig(
                    center=center,
                    strength=strength,
                    radius=radius,
                    rotation=rotation,
                    depth_range=depth_range,
                )
                eddies.append(eddy)
                break

        return eddies

    def _validate_fixed_eddies(
        self,
        eddies: List[Any],
        obstacles: List[Any],
        initial_auv_pos: np.ndarray,
        depth_range: Tuple[float, float],
        auv_safety_distance: float,
        obstacle_safety_distance: float
    ) -> List[Any]:
        """
        验证并调整固定配置的涡流。
        """
        validated = []
        obstacle_positions = [obs.position[:2] for obs in obstacles if hasattr(obs, 'position')]

        for eddy in eddies:
            center = eddy.center

            # 检查与 AUV 的距离
            if np.linalg.norm(center - initial_auv_pos[:2]) < auv_safety_distance:
                continue

            # 检查与障碍物的距离
            too_close = False
            for obs_pos in obstacle_positions:
                if np.linalg.norm(center - obs_pos) < obstacle_safety_distance:
                    too_close = True
                    break
            if too_close:
                continue

            # 更新深度范围
            new_eddy = EddyConfig(
                center=eddy.center,
                strength=eddy.strength,
                radius=eddy.radius,
                rotation=eddy.rotation,
                depth_range=depth_range,
            )
            validated.append(new_eddy)

        return validated
