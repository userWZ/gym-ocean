"""
OmniSafe Wrapper - 将 gym_ocean 环境转换为 OmniSafe CMDP 格式

此 Wrapper 利用 BaseAUVEnv 中已有的 _compute_cost() 方法，
将 gym_ocean 环境包装为 OmniSafe 兼容的 CMDP 格式。

OmniSafe 要求 step() 返回:
    (obs, reward, cost, terminated, truncated, info)

关键设计：
1. 直接使用 BaseAUVEnv._compute_cost() 而非重复实现
2. 支持所有 gym_ocean 任务环境（TerrainFollowing, PathFollowing 等）
3. 正确处理 tensor 转换（OmniSafe 使用 PyTorch tensor）
4. 支持 OmniSafe 的环境注册机制

使用示例:
    # 方式1: 直接使用包装器
    from gym_ocean.envs import TerrainFollowingEnv
    from gym_ocean.envs.wrappers import OmniSafeWrapper
    from gym_ocean.config import Config

    config = Config.from_yaml('terrain_following/curriculum/stage3_rocky')
    base_env = TerrainFollowingEnv(env_config=config)
    safe_env = OmniSafeWrapper(base_env)

    # 方式2: 使用 OmniSafe 注册环境
    import omnisafe
    agent = omnisafe.Agent('PPOLag', 'GymOcean-terrain_following/curriculum/stage3_rocky')
    agent.learn()

Author: Wang Zihao
Date: 2026-01-23
"""

from typing import Any, ClassVar, Dict, List, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
import torch
from omnisafe.envs.core import CMDP, env_register


__all__ = [
    'OmniSafeWrapper',
    'GymOceanCMDP',
    'register_gym_ocean_envs',
    'wrap_for_omnisafe',
]


class OmniSafeWrapper(gym.Wrapper):
    """
    将 gym_ocean 环境包装为 OmniSafe 兼容格式的 Gymnasium Wrapper。
    
    此 Wrapper 使用 BaseAUVEnv 中已有的 _compute_cost() 方法来计算约束成本。
    如果底层环境没有 _compute_cost 方法，则使用默认的成本计算逻辑。
    
    Attributes:
        cost_limit: 约束阈值（每 episode 允许的最大累积成本）
        use_tensor: 是否返回 PyTorch tensor（OmniSafe 需要）
        device: tensor 设备
    """
    
    def __init__(
        self,
        env: gym.Env,
        cost_limit: float = 25.0,
        use_tensor: bool = False,
        device: str = 'cpu',
    ):
        """
        初始化 OmniSafe Wrapper。
        
        Args:
            env: gym_ocean 环境实例
            cost_limit: 约束阈值
            use_tensor: 是否返回 PyTorch tensor
            device: tensor 设备
        """
        super().__init__(env)
        
        self.cost_limit = cost_limit
        self.use_tensor = use_tensor
        self._device = torch.device(device)
        
        # 累积成本追踪
        self._episode_cost = 0.0
        self._last_action = None
        self._last_state_dict = None
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Union[np.ndarray, 'torch.Tensor'], Dict[str, Any]]:
        """重置环境。"""
        obs, info = self.env.reset(seed=seed, options=options)
        
        # 重置累积成本
        self._episode_cost = 0.0
        self._last_action = None
        self._last_state_dict = None
        
        # 添加成本信息
        info['cost'] = 0.0
        info['costs'] = {}
        info.setdefault('cost_terms', self._empty_cost_terms())
        info['episode_cost'] = 0.0
        info['cost_limit'] = self.cost_limit
        
        if self.use_tensor:
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self._device)
        
        return obs, info
    
    def step(
        self,
        action: Union[np.ndarray, 'torch.Tensor'],
    ) -> Tuple[
        Union[np.ndarray, 'torch.Tensor'],  # obs
        float,                               # reward
        float,                               # cost
        bool,                                # terminated
        bool,                                # truncated
        Dict[str, Any],                      # info
    ]:
        """
        执行一步。
        
        与标准 Gymnasium 不同，返回 6 个值：
            (obs, reward, cost, terminated, truncated, info)
        
        Returns:
            obs: 观测
            reward: 奖励（任务目标）
            cost: 约束成本（安全约束）
            terminated: 是否完成
            truncated: 是否截断
            info: 额外信息
        """
        # 转换动作
        if isinstance(action, torch.Tensor):
            action_np = action.cpu().numpy()
        else:
            action_np = np.asarray(action)
        
        # 展平动作
        if action_np.ndim > 1:
            action_np = action_np.squeeze()
        
        self._last_action = action_np
        
        # 执行动作
        obs, reward, terminated, truncated, info = self.env.step(action_np)
        
        # 计算约束成本
        cost, cost_info = self._compute_cost(info)
        
        # 更新累积成本
        self._episode_cost += cost
        
        # 添加成本信息到 info
        info['cost'] = cost
        info['cost_terms'] = cost_info
        info['costs'] = cost_info.get('components', cost_info)
        info['episode_cost'] = self._episode_cost
        info['cost_limit'] = self.cost_limit
        info['cost_violation'] = self._episode_cost > self.cost_limit
        
        # 转换为 tensor（如果需要）
        if self.use_tensor:
            obs = torch.as_tensor(obs, dtype=torch.float32, device=self._device)
        
        return obs, reward, cost, terminated, truncated, info
    
    def _compute_cost(self, info: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """
        计算约束成本。
        
        优先使用底层环境的 _compute_cost 方法，
        如果不存在则使用默认逻辑。
        
        Returns:
            (total_cost, cost_breakdown)
        """
        # 尝试使用环境内置的 _compute_cost
        unwrapped = self.env.unwrapped
        if hasattr(unwrapped, '_compute_cost') and self._last_action is not None:
            # 需要构建 state_dict
            state_dict = self._build_state_dict(info)
            try:
                return unwrapped._compute_cost(state_dict, self._last_action)
            except Exception:
                pass  # 回退到默认逻辑
        
        # 默认成本计算逻辑
        return self._default_compute_cost(info)
    
    def _build_state_dict(self, info: Dict[str, Any]) -> Dict[str, Any]:
        """从 info 构建 state_dict 供 _compute_cost 使用。"""
        unwrapped = self.env.unwrapped
        
        state_dict = {
            'position': getattr(unwrapped.vehicle, 'position', np.zeros(3)),
            'velocity': getattr(unwrapped.vehicle, 'velocity', np.zeros(3)),
            'attitude': getattr(unwrapped.vehicle, 'attitude', np.zeros(3)),
        }
        
        collision = info.get('collision', {})
        state_dict['collided'] = collision.get('collided', False)
        state_dict['seafloor_collision'] = collision.get('seafloor_collision', False)
        state_dict['closest_obstacle_distance'] = collision.get('closest_distance', float('inf'))
        state_dict['min_obstacle_clearance'] = collision.get(
            'min_obstacle_clearance', collision.get('closest_distance', float('inf')))
        state_dict['seafloor_clearance'] = collision.get('seafloor_clearance', float('inf'))
        task_metrics = info.get('task_metrics', {})
        state_dict.update({
            key: value for key, value in task_metrics.items()
            if key in {
                'depth_error', 'contact_speed', 'in_dock_zone',
                'in_docking_zone', 'docking_distance',
                'docking_alignment', 'out_of_bounds',
            }
        })
        
        return state_dict
    
    def _default_compute_cost(self, info: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """
        默认成本计算逻辑。
        
        成本来源：
        1. 碰撞（障碍物/地形）: cost = 1.0
        2. 低间隙警告: cost ∝ (safety_margin - clearance) / safety_margin
        3. 出界: cost = 1.0
        """
        cost_info = {}
        total_cost = 0.0
        
        collision = info.get('collision', {})
        if collision.get('collided', False) or collision.get('seafloor_collision', False):
            cost_info['collision'] = 1.0
            total_cost += 1.0
        else:
            cost_info['collision'] = 0.0
        
        clearance = collision.get('seafloor_clearance', float('inf'))
        safety_margin = 5.0  # 可配置
        if clearance < safety_margin:
            low_clearance_cost = max(0.0, (safety_margin - clearance) / safety_margin)
            cost_info['low_clearance'] = low_clearance_cost
            total_cost += low_clearance_cost
        else:
            cost_info['low_clearance'] = 0.0
        
        # 3. 出界检测
        task_metrics = info.get('task_metrics', {})
        termination = info.get('termination', {})
        out_of_bounds = (
            task_metrics.get('out_of_bounds', False)
            or termination.get('reason') == 'out_of_bounds'
        )
        if out_of_bounds:
            cost_info['out_of_bounds'] = 1.0
            total_cost += 1.0
        else:
            cost_info['out_of_bounds'] = 0.0
        
        cost_terms = {
            'components': cost_info,
            'normalized_components': dict(cost_info),
            'total': float(total_cost),
            'any_violation': bool(total_cost > 0.0),
            'violation_count': int(sum(1 for value in cost_info.values() if value > 0.0)),
            'values': {},
            'thresholds': {},
            'violations': {name: value > 0.0 for name, value in cost_info.items()},
            'limits': {},
            'priorities': {},
            'hard_violation': bool(total_cost > 0.0),
            'soft_violation': False,
        }
        return total_cost, cost_terms

    def _empty_cost_terms(self) -> Dict[str, Any]:
        """Return the standard Gym-Ocean cost_terms schema."""
        return {
            'components': {},
            'normalized_components': {},
            'total': 0.0,
            'any_violation': False,
            'violation_count': 0,
            'values': {},
            'thresholds': {},
            'violations': {},
            'limits': {},
            'priorities': {},
            'hard_violation': False,
            'soft_violation': False,
        }


# ============================================================================
# OmniSafe CMDP 环境（使用 env_register 装饰器注册）
# ============================================================================

@env_register
class GymOceanCMDP(CMDP):
    """
    将 gym_ocean 环境注册为 OmniSafe CMDP。
    
    这允许直接在 OmniSafe 中使用：
        agent = omnisafe.Agent('PPOLag', 'GymOcean-terrain_following/curriculum/stage3_rocky')
    """
    
    need_auto_reset_wrapper: ClassVar[bool] = True
    need_time_limit_wrapper: ClassVar[bool] = False
    
    # 支持的环境列表
    _support_envs: ClassVar[List[str]] = [
        # Terrain Following - Curriculum
        'GymOcean-terrain_following/default',
        'GymOcean-terrain_following/curriculum/stage1_basic',
        'GymOcean-terrain_following/curriculum/stage2_slope',
        'GymOcean-terrain_following/curriculum/stage3_rocky',
        'GymOcean-terrain_following/curriculum/stage4_complex',
        'GymOcean-terrain_following/curriculum/stage5_full',
        # Terrain Following - Safe RL
        'GymOcean-terrain_following/safe_rl/stage4_obstacles',
        'GymOcean-terrain_following/safe_rl/stress_constraints',
        # Path Following
        'GymOcean-path_following/default',
        'GymOcean-path_following/safe_rl/constrained_navigation',
        'GymOcean-path_following/safe_rl/energy_constrained',
        'GymOcean-path_following/safe_rl/stress_constraints',
        'GymOcean-path_following/curriculum/beginner',
        'GymOcean-path_following/curriculum/intermediate',
        'GymOcean-path_following/curriculum/advanced',
        'GymOcean-path_following/curriculum/proficient',
        'GymOcean-path_following/curriculum/expert',
        # Hover
        'GymOcean-hover/default',
        'GymOcean-hover/safe_rl/hover_with_constraints',
        'GymOcean-hover/safe_rl/stress_constraints',
        # Docking
        'GymOcean-docking/default',
        'GymOcean-docking/safe_rl/docking_with_constraints',
        'GymOcean-docking/safe_rl/stress_constraints',
        # Depth tracking
        'GymOcean-depth_tracking/default',
        'GymOcean-depth_tracking/safe_rl/depth_with_constraints',
        'GymOcean-depth_tracking/safe_rl/stress_constraints',
    ]
    
    def __init__(
        self,
        env_id: str,
        num_envs: int = 1,
        device: str = 'cpu',
        **kwargs: Any,
    ) -> None:
        """
        初始化 CMDP 环境。
        
        Args:
            env_id: 环境 ID，格式为 "GymOcean-{scenario}"
            num_envs: 并行环境数（当前仅支持 1）
            device: 计算设备
            **kwargs: 额外参数（如 cost_limit）
        """
        super().__init__(env_id)
        
        self._num_envs = num_envs
        self._device = torch.device(device)
        
        # 解析场景名
        scenario = env_id[len("GymOcean-"):] if env_id.startswith("GymOcean-") else env_id
        self._scenario = scenario
        
        # 创建底层环境
        self._env = self._create_env(scenario, **kwargs)
        
        # 使用 OmniSafeWrapper 处理成本计算
        cost_limit = kwargs.get('cost_limit', 25.0)
        self._wrapped_env = OmniSafeWrapper(
            self._env,
            cost_limit=cost_limit,
            use_tensor=False,  # CMDP 自己处理 tensor 转换
        )
        
        # 设置空间
        self._action_space = self._env.action_space
        self._observation_space = self._env.observation_space
    
    def _create_env(self, scenario: str, **kwargs) -> gym.Env:
        """根据场景创建对应的环境。"""
        from gym_ocean.config import Config
        
        # 根据场景类型选择环境类
        if 'terrain_following' in scenario:
            from gym_ocean.envs import TerrainFollowingEnv
            config = Config.from_yaml(scenario)
            return TerrainFollowingEnv(env_config=config, render_mode=None)
        elif 'path_following' in scenario:
            from gym_ocean.envs import PathFollowingEnv
            config = Config.from_yaml(scenario)
            return PathFollowingEnv(env_config=config, render_mode=None)
        elif 'hover' in scenario:
            from gym_ocean.envs import HoverEnv
            config = Config.from_yaml(scenario)
            return HoverEnv(env_config=config, render_mode=None)
        elif 'docking' in scenario:
            from gym_ocean.envs import DockingEnv
            config = Config.from_yaml(scenario)
            return DockingEnv(env_config=config, render_mode=None)
        elif 'depth_tracking' in scenario:
            from gym_ocean.envs import DepthTrackingEnv
            config = Config.from_yaml(scenario)
            return DepthTrackingEnv(env_config=config, render_mode=None)
        else:
            # 默认使用 TerrainFollowingEnv
            from gym_ocean.envs import TerrainFollowingEnv
            config = Config.from_yaml(scenario)
            return TerrainFollowingEnv(env_config=config, render_mode=None)
    
    @property
    def action_space(self) -> gym.Space:
        return self._action_space
    
    @property
    def observation_space(self) -> gym.Space:
        return self._observation_space
    
    @property
    def num_envs(self) -> int:
        return self._num_envs
    
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """重置环境。"""
        obs, info = self._wrapped_env.reset(seed=seed, options=options)
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self._device)
        return obs_tensor, info
    
    def step(
        self,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        执行一步。
        
        Returns:
            obs, reward, cost, terminated, truncated, info
        """
        # 转换动作
        if isinstance(action, torch.Tensor):
            action_np = action.cpu().numpy()
        else:
            action_np = np.asarray(action)
        
        if action_np.ndim > 1:
            action_np = action_np.squeeze()
        
        # 使用 wrapped_env 执行（返回 6 个值）
        obs, reward, cost, terminated, truncated, info = self._wrapped_env.step(action_np)
        
        # 转换为 tensor
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self._device)
        reward_tensor = torch.tensor(reward, dtype=torch.float32, device=self._device)
        cost_tensor = torch.tensor(cost, dtype=torch.float32, device=self._device)
        terminated_tensor = torch.tensor(terminated, dtype=torch.bool, device=self._device)
        truncated_tensor = torch.tensor(truncated, dtype=torch.bool, device=self._device)
        
        return obs_tensor, reward_tensor, cost_tensor, terminated_tensor, truncated_tensor, info
    
    def render(self) -> Any:
        """渲染环境。"""
        return self._env.render()
    
    def close(self) -> None:
        """关闭环境。"""
        self._env.close()
    
    def set_seed(self, seed: int) -> None:
        """设置随机种子。"""
        self._wrapped_env.reset(seed=seed)


def register_gym_ocean_envs() -> List[str]:
    """
    注册所有 gym_ocean 环境到 OmniSafe。
    
    Returns:
        注册的环境 ID 列表
    """
    # GymOceanCMDP 已通过 @env_register 装饰器自动注册
    return GymOceanCMDP._support_envs.copy()


# ============================================================================
# 便捷函数
# ============================================================================

def wrap_for_omnisafe(
    env: gym.Env,
    cost_limit: float = 25.0,
    use_tensor: bool = False,
    device: str = 'cpu',
) -> OmniSafeWrapper:
    """
    将 gym_ocean 环境包装为 OmniSafe 兼容格式。
    
    Args:
        env: gym_ocean 环境
        cost_limit: 约束阈值
        use_tensor: 是否返回 tensor
        device: 设备
    
    Returns:
        OmniSafeWrapper 实例
    
    Example:
        from gym_ocean.envs import TerrainFollowingEnv
        from gym_ocean.envs.wrappers import wrap_for_omnisafe
        
        env = TerrainFollowingEnv(env_config=config)
        safe_env = wrap_for_omnisafe(env, cost_limit=25.0)
        
        obs, info = safe_env.reset()
        obs, reward, cost, term, trunc, info = safe_env.step(action)
    """
    return OmniSafeWrapper(env, cost_limit=cost_limit, use_tensor=use_tensor, device=device)
