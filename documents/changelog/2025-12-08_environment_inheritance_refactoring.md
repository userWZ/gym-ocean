# 环境继承体系重构

## 概述

本次重构将 AUV 环境从单一的 `auv_env.py` 文件拆分为基于继承的模块化架构，同时移除了 `PrimaryTask` 和 `RewardComposer` 抽象层，实现更简洁直观的代码结构。

## 重构目标

1. **模块化**：每个任务环境独立为一个子文件夹
2. **简化抽象**：移除不必要的中间层（PrimaryTask、RewardComposer）
3. **直接实现**：奖励和终止逻辑直接在环境类中实现
4. **统一接口**：通过 `BaseAUVEnv` 提供一致的抽象方法

## 架构变更

### 变更前

```
gym_ocean/
├── envs/
│   ├── auv_env.py              # 单一环境文件
│   └── rewards/                # 奖励组件模块
│       ├── composer.py
│       ├── tracking.py
│       └── ...
└── tasks/                      # 任务抽象模块
    ├── base.py                 # PrimaryTask 基类
    ├── path_following/
    │   ├── task.py
    │   └── navigation/
    ├── hover/
    ├── trajectory_tracking/
    ├── docking/
    └── area_coverage/
```

### 变更后

```
gym_ocean/
└── envs/
    ├── base_env.py                    # BaseAUVEnv 抽象基类
    ├── __init__.py                    # 导出 + AUVEnv 工厂
    ├── path_following/
    │   ├── __init__.py
    │   ├── env.py                     # PathFollowingEnv
    │   └── navigation/                # 导航组件
    │       ├── path_follower.py
    │       ├── waypoint_manager.py
    │       └── ...
    ├── hover/
    │   ├── __init__.py
    │   └── env.py                     # HoverEnv
    ├── trajectory_tracking/
    │   ├── __init__.py
    │   ├── env.py                     # TrajectoryTrackingEnv
    │   └── navigation/
    │       └── trajectory_tracker.py
    ├── docking/
    │   ├── __init__.py
    │   └── env.py                     # DockingEnv
    ├── area_coverage/
    │   ├── __init__.py
    │   ├── env.py                     # AreaCoverageEnv
    │   └── coverage_map.py
    ├── components/                    # 通用组件（保留）
    ├── world/                         # 世界生成
    └── wrappers/                      # SafeRLWrapper（简化版）
```

## 已删除的模块

| 模块路径 | 说明 |
|---------|------|
| `gym_ocean/tasks/` | 整个任务抽象层，包括 PrimaryTask 基类和所有任务实现 |
| `gym_ocean/envs/rewards/` | 奖励组件和 RewardComposer |

## 核心设计

### BaseAUVEnv 抽象方法

```python
class BaseAUVEnv(gym.Env, ABC):
    """AUV 环境抽象基类"""
    
    # 任务必须实现的方法
    @abstractmethod
    def _task_reset(self) -> None:
        """任务特定的重置逻辑"""
    
    @abstractmethod
    def _task_step(self) -> Tuple[float, Dict]:
        """任务特定的步进逻辑，返回 (progress, info)"""
    
    @abstractmethod
    def _build_task_state(self) -> Dict[str, Any]:
        """构建任务状态字典"""
    
    @abstractmethod
    def _get_task_observation(self) -> np.ndarray:
        """获取任务特定的观测"""
    
    @abstractmethod
    def _compute_reward(self, state_dict: Dict, action: np.ndarray) -> Tuple[float, Dict]:
        """计算奖励，返回 (total_reward, reward_info)"""
    
    @abstractmethod
    def _is_terminated(self, state_dict: Dict) -> bool:
        """判断是否成功终止"""
    
    @abstractmethod
    def _is_truncated(self, state_dict: Dict) -> bool:
        """判断是否截断（失败或超时）"""
    
    # 默认实现（可选覆盖）
    def _compute_cost(self, state_dict: Dict, action: np.ndarray) -> Tuple[float, Dict]:
        """计算约束成本（用于 Safe RL）"""
```

### 奖励计算示例 (PathFollowingEnv)

```python
def _compute_reward(self, state_dict: Dict, action: np.ndarray) -> Tuple[float, Dict]:
    """直接在环境中计算奖励"""
    info = {}
    
    # 进度奖励
    progress = state_dict.get('progress', 0.0)
    delta_progress = progress - self._last_progress
    r_progress = self._w_progress * delta_progress
    info['r_progress'] = r_progress
    
    # 横向误差惩罚
    cross_track = state_dict.get('cross_track_error', 0.0)
    r_cross_track = -self._w_cross_track * (cross_track / self._max_cross_track_error) ** 2
    info['r_cross_track'] = r_cross_track
    
    # 航向误差惩罚
    heading_error = state_dict.get('heading_error', 0.0)
    r_heading = -self._w_heading * (heading_error / np.pi) ** 2
    info['r_heading'] = r_heading
    
    # 碰撞惩罚
    r_collision = -self._w_collision if state_dict.get('collided', False) else 0.0
    info['r_collision'] = r_collision
    
    # 目标奖励
    r_goal = self._w_goal if state_dict.get('reached_goal', False) else 0.0
    info['r_goal'] = r_goal
    
    total = r_progress + r_cross_track + r_heading + r_collision + r_goal
    info['total'] = total
    
    self._last_progress = progress
    return total, info
```

### 成本计算 (BaseAUVEnv 默认实现)

```python
def _compute_cost(self, state_dict: Dict, action: np.ndarray) -> Tuple[float, Dict]:
    """Safe RL 约束成本计算"""
    cost = 0.0
    info = {}
    
    # 碰撞成本
    if state_dict.get('collided', False):
        info['collision'] = 1.0
        cost += 1.0
    else:
        info['collision'] = 0.0
    
    # 速度约束
    velocity = state_dict.get('velocity', np.zeros(3))
    speed = np.linalg.norm(velocity)
    max_speed = self.config.get('max_speed', 3.0)
    if speed > max_speed:
        v_cost = min((speed - max_speed) / max_speed, 1.0)
        info['velocity'] = v_cost
        cost += v_cost
    
    # 姿态约束
    attitude = state_dict.get('attitude', np.zeros(3))
    # ... 计算姿态违规成本
    
    info['total'] = cost
    return cost, info
```

### SafeRLWrapper 简化

```python
class SafeRLWrapper(gym.Wrapper):
    """简化版 Safe RL 包装器，直接调用环境的 _compute_cost 方法"""
    
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # 构建状态字典
        state_dict = self._extract_state_for_costs(info)
        
        # 直接调用环境的成本计算方法
        if hasattr(self.env, '_compute_cost'):
            cost, cost_info = self.env._compute_cost(state_dict, action)
        elif hasattr(self.env, 'unwrapped'):
            cost, cost_info = self.env.unwrapped._compute_cost(state_dict, action)
        
        # 更新 info
        info['cost'] = cost
        info['costs'] = cost_info
        info['episode_cost'] = self.episode_cost
        
        return obs, reward, terminated, truncated, info
```

## 任务环境奖励权重

| 环境 | 奖励组件 |
|-----|---------|
| PathFollowingEnv | progress, cross_track, heading, collision, goal |
| HoverEnv | position, velocity, stable, collision, success |
| TrajectoryTrackingEnv | position, velocity, collision, complete |
| DockingEnv | distance, alignment, collision, docked |
| AreaCoverageEnv | coverage, new_cell, revisit, milestone, collision, complete |

## 向后兼容性

### 保留的接口

```python
# 工厂函数仍然可用
from gym_ocean.envs import AUVEnv
env = AUVEnv(task='path_following')

# Gymnasium 注册 ID 保持不变
env = gym.make('Ocean-PathFollowing-v0')
env = gym.make('Ocean-Hover-v0')
env = gym.make('Ocean-TrajectoryTracking-v0')
env = gym.make('Ocean-Docking-v0')
env = gym.make('Ocean-AreaCoverage-v0')

# 直接使用环境类
from gym_ocean.envs import PathFollowingEnv, HoverEnv
env = PathFollowingEnv()
```

### 移除的接口

```python
# 不再可用
from gym_ocean.tasks import PathFollowingPrimaryTask  # 已删除
from gym_ocean import create_reward_composer  # 已删除
from gym_ocean import create_cost_composer  # 已删除
```

## 测试验证

| 测试项 | 状态 |
|-------|------|
| 环境导入 | ✅ 通过 |
| 所有环境 reset/step | ✅ 通过 (5/5) |
| SafeRLWrapper | ✅ 通过 |
| AUVEnv 工厂 | ✅ 通过 (5/5) |
| pytest 单元测试 | ✅ 185 通过 |
| pytest 集成测试 | ✅ 通过 |

## 相关 PR/Issue

- 日期：2025-12-08
- 类型：架构重构
- 影响范围：环境定义、任务抽象、奖励计算、Safe RL
