# Test Scenarios

基于 gym_auv 的测试场景设计。

这些配置用于评估训练好的模型在特定测试条件下的性能。

---

## 测试场景列表

### 1. test_path.yaml

**对应**: gym_auv `scenario_test_path()`

**用途**: 基础路径跟踪测试（无干扰）

**特点**:
- ✅ 固定路径（5个航点）
- ✅ 无障碍物
- ✅ 无海流
- ✅ 可重复性测试

**使用**:
```python
env = AUVEnv.from_preset('path_following/tests/test_path')
mean_reward = evaluate_policy(model, env, n_eval_episodes=10)
```

---

### 2. test_path_current.yaml

**对应**: gym_auv `scenario_test_path_current()`

**用途**: 海流干扰下的路径跟踪

**特点**:
- ✅ 固定路径
- ✅ 固定海流（0.75 m/s, 45°方向, 30°垂直角）
- ✅ 测试海流补偿能力

**评估指标**:
- 路径跟踪误差
- 海流补偿效果
- 能量消耗

---

### 3. test_with_obstacle.yaml

**对应**: gym_auv `scenario_test()`

**用途**: 单障碍物避障测试

**特点**:
- ✅ 固定路径
- ✅ 路径中点一个大障碍物（半径10m）
- ✅ 无海流

**评估指标**:
- 避障成功率
- 避障轨迹平滑度
- 路径偏离距离

---

### 4. horizontal_wall.yaml

**对应**: gym_auv `scenario_horizontal_test()`

**用途**: 水平方向避障能力测试

**特点**:
- ✅ 直线路径
- ✅ 7个障碍物排成水平墙（垂直于路径）
- ✅ 障碍物间隔10m

**评估指标**:
- 是否能找到缝隙通过
- 水平机动能力
- 决策时机

**挑战**: 需要在有限的缝隙中穿过，测试精确控制能力

---

### 5. vertical_wall.yaml

**对应**: gym_auv `scenario_vertical_test()`

**用途**: 垂直方向避障能力测试

**特点**:
- ✅ 直线路径
- ✅ 7个障碍物排成垂直墙
- ✅ 障碍物间隔10m（z方向）

**评估指标**:
- 俯冲/上浮机动能力
- 深度控制精度
- 垂直避障策略

**挑战**: 需要进行深度调整，测试3D机动能力

---

### 6. deadend_challenge.yaml

**对应**: gym_auv `scenario_deadend_test()`

**用途**: 极限障碍物环境测试

**特点**:
- ✅ 直线路径
- ⚠️ 半球形密集障碍物（~100个）
- ✅ 模拟死胡同场景

**评估指标**:
- 复杂环境导航能力
- 长期规划能力
- 是否能找到出路

**注意**: 
- 此场景难度极高
- 需要高频传感器更新（`frequency: 2.0`）
- 可能需要更长的探索时间

⚠️ **实现状态**: 半球形障碍物布局需要补充实现，可通过脚本预生成。

---

## 使用方法

### 单个测试

```python
from stable_baselines3 import PPO
from gym_ocean import AUVEnv

# 加载训练好的模型
model = PPO.load('path/to/model')

# 测试单个场景
env = AUVEnv.from_preset('path_following/tests/horizontal_wall')
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"Horizontal Wall: {mean_reward:.2f} ± {std_reward:.2f}")
```

### 批量测试

```python
test_scenarios = [
    'test_path',
    'test_path_current',
    'test_with_obstacle',
    'horizontal_wall',
    'vertical_wall',
]

results = {}
for scenario in test_scenarios:
    env = AUVEnv.from_preset(f'path_following/tests/{scenario}')
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
    results[scenario] = (mean_reward, std_reward)
    print(f"{scenario:25s}: {mean_reward:7.2f} ± {std_reward:5.2f}")
```

---

## 评估标准

### 基础通过标准

| 场景 | 平均奖励 | 成功率 | 备注 |
|-----|---------|-------|------|
| test_path | > 0 | > 90% | 基础路径跟踪 |
| test_path_current | > -20 | > 80% | 海流补偿 |
| test_with_obstacle | > -30 | > 80% | 单障碍避障 |
| horizontal_wall | > -50 | > 70% | 水平避障 |
| vertical_wall | > -50 | > 70% | 垂直避障 |
| deadend_challenge | > -100 | > 50% | 极限挑战 |

### 高级评估指标

1. **路径跟踪精度**
   ```python
   cross_track_error = env.unwrapped.navigation.cross_track_error
   mean_cte = np.mean([obs['cross_track_error'] for obs in observations])
   ```

2. **避障安全性**
   ```python
   min_obstacle_distance = env.unwrapped.sensors.min_obstacle_distance
   collision_rate = collisions / total_episodes
   ```

3. **能量效率**
   ```python
   energy_per_meter = total_energy / path_length
   ```

4. **控制平滑度**
   ```python
   action_variance = np.var(actions, axis=0)
   ```

---

## 与gym_auv对比

### 配置灵活性

| 特性 | gym_auv | gym_ocean |
|-----|---------|-----------|
| 场景定义 | Python代码 | YAML配置 |
| 修改难度 | 需要改代码 | 编辑配置即可 |
| 参数化 | 函数参数 | YAML参数 |
| 版本控制 | 代码变更 | 配置文件变更 |

**优势**: gym_ocean更易于实验和复现

### 障碍物生成

| 特性 | gym_auv | gym_ocean |
|-----|---------|-----------|
| 定义方式 | 循环生成 | custom_obstacles |
| 重叠检测 | 手动 | 自动 |
| 可视化 | 需要运行 | 可预览配置 |

**优势**: gym_ocean更直观和可靠

---

## 快速验证

运行验证脚本测试所有配置：

```bash
python baselines/validate_scenario_configs.py
```

这将：
1. ✅ 加载所有配置文件
2. ✅ 创建环境
3. ✅ 运行几步仿真
4. ✅ 检查组件是否正常
5. ✅ 报告结果

---

## 扩展测试

### 添加自定义测试场景

1. 复制现有配置
2. 修改路径/障碍物/海流参数
3. 保存为新文件
4. 使用`from_preset()`加载

示例：
```yaml
# custom_test.yaml
task: path_following

world:
  path:
    type: custom
    custom_waypoints: [[...]]
  
  obstacles:
    custom_obstacles:
      - {position: [10, 0, 0], radius: 5}
      # ...
```

---

## 已知问题

1. ⚠️ **deadend_challenge.yaml**
   - 半球形障碍物布局未完全实现
   - 建议使用Python脚本预生成`custom_obstacles`

2. ⚠️ **传感器频率**
   - 某些测试场景可能需要调整传感器更新频率
   - 在配置中设置`sensors.sonar.frequency`

---

## 总结

✅ **6个测试场景**全部实现（deadend需补充）

✅ **完全对应**gym_auv测试系统

✅ **YAML配置**比Python代码更灵活

✅ **易于扩展**新的测试场景

使用这些测试配置可以全面评估AUV控制策略的性能！
