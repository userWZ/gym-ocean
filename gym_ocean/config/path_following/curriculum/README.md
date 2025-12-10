# Curriculum Learning Configurations

基于 gym_auv 的场景系统设计的渐进式训练配置。

---

## 使用方法

```python
from gym_ocean import AUVEnv

# 从初学者开始
env = AUVEnv.from_preset('path_following/curriculum/beginner')
agent.learn(total_timesteps=100000)

# 逐步提升难度
env = AUVEnv.from_preset('path_following/curriculum/intermediate')
agent.learn(total_timesteps=200000)

# ... 继续到expert
```

---

## 场景详细说明

### Level 1: Beginner (初学者)

**文件**: `beginner.yaml`

**对应**: gym_auv `scenario_beginner()`

**特点**:
- ✅ 只有路径跟踪
- ✅ 无障碍物
- ✅ 无海流
- ✅ 简单随机路径（5个航点）

**训练目标**: 学习基本的路径跟踪控制

**预期训练时长**: 100k-200k steps

**成功标准**: 平均奖励 > -10

---

### Level 2: Intermediate (中级)

**文件**: `intermediate.yaml`

**对应**: gym_auv `scenario_intermediate()`

**特点**:
- ✅ 路径上放置4个障碍物
- ✅ 半径4-10m随机
- ✅ 自动重叠检测
- ✅ 无海流

**训练目标**: 学习基本避障机动

**预期训练时长**: 200k-300k steps

**成功标准**: 
- 平均奖励 > -20
- 避障成功率 > 80%

---

### Level 3: Proficient (熟练)

**文件**: `proficient.yaml`

**对应**: gym_auv `scenario_proficient()`

**特点**:
- ✅ 8个障碍物密集分布
- ✅ 路径1/3到2/3段
- ✅ 更长的路径（7个航点）
- ✅ 添加能量奖励

**训练目标**: 处理密集障碍物环境

**预期训练时长**: 300k-500k steps

**成功标准**:
- 平均奖励 > -30
- 避障成功率 > 70%

---

### Level 4: Advanced (高级)

**文件**: `advanced.yaml`

**对应**: gym_auv `scenario_advanced()`

**特点**:
- ✅ 12个障碍物随机分布
- ✅ 复杂3D路径（8个航点）
- ✅ 路径附近随机偏移
- ✅ 无海流

**训练目标**: 处理复杂3D障碍物分布

**预期训练时长**: 500k-800k steps

**成功标准**:
- 平均奖励 > -50
- 避障成功率 > 60%

---

### Level 5: Expert (专家)

**文件**: `expert.yaml`

**对应**: gym_auv `scenario_expert()`

**特点**:
- ✅ 所有advanced的难度
- ✅ **添加随机海流（0.5-1.0 m/s）**
- ✅ 增加控制惩罚
- ✅ 复杂路径（10个航点）

**训练目标**: 在海流干扰下完成复杂任务

**预期训练时长**: 800k-1.5M steps

**成功标准**:
- 平均奖励 > -80
- 避障成功率 > 50%
- 能量效率 > 基准的80%

---

## Curriculum Learning策略

### 策略1：顺序训练

```python
from stable_baselines3 import PPO

# 从beginner开始
env = AUVEnv.from_preset('path_following/curriculum/beginner')
model = PPO('MlpPolicy', env)

levels = ['beginner', 'intermediate', 'proficient', 'advanced', 'expert']
timesteps = [100000, 200000, 300000, 500000, 500000]

for level, steps in zip(levels, timesteps):
    print(f"Training on {level}...")
    env = AUVEnv.from_preset(f'path_following/curriculum/{level}')
    model.set_env(env)
    model.learn(total_timesteps=steps)
    
    # 评估
    mean_reward = evaluate_policy(model, env, n_eval_episodes=10)
    print(f"  Mean reward: {mean_reward}")
```

### 策略2：自适应切换

```python
def adaptive_curriculum(model, levels, success_threshold=0.7):
    """根据成功率自动切换难度"""
    current_level = 0
    
    while current_level < len(levels):
        level_name = levels[current_level]
        env = AUVEnv.from_preset(f'path_following/curriculum/{level_name}')
        model.set_env(env)
        
        # 训练
        model.learn(total_timesteps=100000)
        
        # 评估
        success_rate = evaluate_success_rate(model, env)
        
        if success_rate > success_threshold:
            print(f"✅ {level_name} passed! Moving to next level.")
            current_level += 1
        else:
            print(f"⚠️ {level_name} not passed, continue training...")
```

---

## 与gym_auv场景的对应关系

| gym_auv场景 | gym_ocean配置 | 障碍物 | 海流 | 奖励组件 | 训练时长 |
|------------|--------------|------|------|---------|--------|
| beginner | beginner.yaml | 0 | 否 | tracking, roll | 100k |
| intermediate | intermediate.yaml | 4 | 否 | + obstacle, smoothness | 200k |
| proficient | proficient.yaml | 8 | 否 | 同上 | 300k |
| advanced | advanced.yaml | 12 | 否 | + energy, cross_track | 500k |
| expert | expert.yaml | 12 | ✅ 是 | 全部启用 | 500k |

---

## 实现状态

### ✅ 已完全实现的功能

1. **路径生成**
   - ✅ 随机路径（generate_random_waypoints）
   - ✅ 自定义路径（custom_waypoints）
   - ✅ 路径插值（QPMI）

2. **障碍物生成**
   - ✅ 路径上放置（placement: on_path）
   - ✅ 随机分布（placement: random）
   - ✅ 自定义障碍物（custom_obstacles）
   - ✅ 重叠检测（_check_obstacle_overlap）

3. **海流生成**
   - ✅ 无海流（preset: calm）
   - ✅ 随机海流（preset: rough）
   - ✅ 自定义海流（current_velocity）

4. **初始状态**
   - ✅ 路径起点附近随机
   - ✅ 对齐路径方向

### ⚠️ 需要补充的功能

1. **半球形障碍物布局** (for deadend_challenge)
   - 需要在WorldGenerator中添加`hemisphere` placement策略
   - 或者提供脚本生成custom_obstacles列表

2. **OceanConfig扩展** (for expert级别)
   - 当前支持: preset, current_velocity
   - 可能需要: magnitude, direction, vertical_angle参数
   - 不过current_velocity=[u,v,w]已经足够

---

## 推荐使用顺序

1. **beginner.yaml** (1-2天)
   - 纯路径跟踪
   - 建立基础

2. **intermediate.yaml** (2-3天)
   - 引入避障
   - 学习基本策略

3. **proficient.yaml** (3-5天)
   - 密集障碍物
   - 优化策略

4. **advanced.yaml** (5-7天)
   - 复杂3D环境
   - 泛化能力

5. **expert.yaml** (7-10天)
   - 海流干扰
   - 最终挑战

总训练时间：**约20-25天**（持续训练）

---

## 快速开始

```bash
# 开始beginner训练
python baselines/train.py --config path_following/curriculum/beginner --name beginner_run

# 进入intermediate
python baselines/train.py --config path_following/curriculum/intermediate --name intermediate_run --load-model beginner_run

# 继续...
```

