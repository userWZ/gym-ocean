# 奖励系统统一重构计划

**日期**: 2025-12-10  
**状态**: 待实施

## 背景

当前 `PathFollowingEnv` 采用了更灵活的两级权重奖励结构，其他任务环境（docking, hover, trajectory_tracking, area_coverage, data_collection）仍使用旧的 `REWARD_SCHEMA` 模式。需要统一为 PathFollowing 的模式。

## 目标架构

### 奖励类结构

```python
class TaskReward:
    """任务奖励计算器模板"""
    
    def __init__(self, task_cfg: Dict[str, Any], ...):
        """从 reward_configs.task_name 读取内部参数"""
        self.param1 = task_cfg.get('param1', default)
        ...
    
    def reset(self) -> None:
        """重置内部状态"""
        pass
    
    def compute(self, state_dict: Dict[str, Any], action: np.ndarray) -> Dict[str, float]:
        """计算原始奖励组件值"""
        return {
            'component1': value1,
            'component2': value2,
            ...
        }
```

### 环境类结构

```python
class TaskEnv(BaseAUVEnv):
    def __init__(self, ...):
        cfg = self._env_config
        reward_configs = cfg.reward_configs
        
        self.reward_model = TaskReward(
            task_cfg=reward_configs.get('task_name', {}),
            ...
        )
    
    def _compute_reward(self, state_dict, action) -> Tuple[float, Dict]:
        components = self.reward_model.compute(state_dict, action)
        
        enabled = self._env_config.rewards or list(components.keys())
        weights = self._env_config.reward_weights or {}
        
        reward = 0.0
        info = {}
        for name, raw_val in components.items():
            info[f'raw_{name}'] = raw_val
            if name in enabled:
                w = weights.get(name, 1.0)
                weighted = w * raw_val
                reward += weighted
                info[f'weighted_{name}'] = weighted
        
        info['total'] = reward
        return reward, info
```

### 配置结构

```yaml
# defaults.yaml 或 task/default.yaml
rewards:
  - component1
  - component2
  - ...

reward_weights:
  component1: 1.0
  component2: 0.5
  ...

reward_configs:
  task_name:
    param1: value1
    param2: value2
    ...
```

## 待修改的任务

### 1. Docking

**当前组件** (REWARD_SCHEMA):
- distance: 接近奖励
- alignment: 对准惩罚
- collision: 碰撞惩罚
- docked: 对接成功奖励

**建议的 reward_configs.docking**:
```yaml
reward_configs:
  docking:
    distance_scale: 1.0
    alignment_threshold: 10  # degrees
    docking_distance: 1.0
    max_distance: 50.0
```

### 2. Hover

**当前组件** (REWARD_SCHEMA):
- position: 位置误差惩罚
- velocity: 速度惩罚
- stable: 稳定奖励
- collision: 碰撞惩罚
- success: 成功奖励

**建议的 reward_configs.hover**:
```yaml
reward_configs:
  hover:
    position_tolerance: 1.0
    velocity_scale: 0.5
    stability_bonus: 0.1
```

### 3. Trajectory Tracking

**当前组件** (REWARD_SCHEMA):
- position: 位置误差惩罚
- velocity: 速度误差惩罚
- collision: 碰撞惩罚
- complete: 完成奖励

**建议的 reward_configs.trajectory_tracking**:
```yaml
reward_configs:
  trajectory_tracking:
    position_scale: 1.0
    velocity_scale: 0.5
    completion_bonus: 100.0
```

### 4. Area Coverage

**当前组件** (REWARD_SCHEMA):
- coverage: 覆盖率奖励
- new_cell: 新单元格奖励
- revisit: 重访惩罚
- milestone: 里程碑奖励
- collision: 碰撞惩罚
- complete: 完成奖励

**建议的 reward_configs.area_coverage**:
```yaml
reward_configs:
  area_coverage:
    coverage_scale: 1.0
    new_cell_bonus: 0.1
    revisit_penalty: 0.01
    milestone_bonus: 2.0
```

### 5. Data Collection

**当前组件** (REWARD_SCHEMA):
- collection: 数据收集奖励
- efficiency: 通信效率奖励
- collision: 碰撞惩罚
- boundary: 边界惩罚
- terrain: 地形惩罚
- energy: 能耗惩罚
- overflow: 溢出惩罚

**建议的 reward_configs.data_collection**:
```yaml
reward_configs:
  data_collection:
    collection_bonus: 10.0
    efficiency_scale: 1.0
    overflow_penalty: 5.0
```

## 实施步骤

1. **修改 rewards.py**:
   - 删除 `REWARD_SCHEMA` 类属性
   - 修改 `__init__` 接受 `task_cfg` 参数
   - 确保 `compute()` 返回标准的 `Dict[str, float]`

2. **修改 env.py**:
   - 删除 `_load_reward_weights()` 方法
   - 修改 `__init__` 从 `reward_configs` 读取参数
   - 修改 `_compute_reward()` 使用加权求和模式

3. **添加配置**:
   - 在 `defaults.yaml` 添加通用默认值
   - 在 `task/default.yaml` 添加任务特定配置

4. **测试验证**:
   - 确保所有环境可以正常 reset/step
   - 验证奖励组件正确返回
   - 验证权重配置生效

## PathFollowing 参考实现

### rewards.py

```python
class PathFollowingReward:
    def __init__(
        self,
        tracking_cfg: Dict[str, Any],
        obstacle_cfg: Dict[str, Any],
        accept_rad: float,
    ):
        # 从配置读取参数
        self.k_cross_track = tracking_cfg.get('k_cross_track', 1.0)
        self.k_heading = tracking_cfg.get('k_heading', 2.0)
        ...
    
    def compute(self, state_dict, action, energy_monitor=None) -> Dict[str, float]:
        return {
            'tracking': self._compute_path_tracking_reward(...),
            'completion': self._compute_completion_reward(...),
            'smoothness': ...,
            'energy': ...,
            'roll_stability': ...,
            'obstacle_avoidance': ...,
        }
```

### env.py

```python
class PathFollowingEnv(BaseAUVEnv):
    def __init__(self, ...):
        cfg = self._env_config
        reward_configs = cfg.reward_configs
        
        self.reward_model = PathFollowingReward(
            tracking_cfg=reward_configs.get('tracking', {}),
            obstacle_cfg=reward_configs.get('obstacle_avoidance', {}),
            accept_rad=cfg.navigation.waypoint_acceptance,
        )
    
    def _compute_reward(self, state_dict, action):
        components = self.reward_model.compute(...)
        
        enabled = self._env_config.rewards or list(components.keys())
        weights = self._env_config.reward_weights or {}
        
        # 加权求和
        ...
```

## 优势

1. **统一接口**: 所有任务使用相同的奖励配置模式
2. **灵活性**: 通过配置文件控制组件启用和权重
3. **可维护性**: 奖励逻辑集中在 `*Reward` 类中
4. **实验友好**: 方便进行超参数搜索和对比实验
