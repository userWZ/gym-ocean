# Area Coverage 任务设计文档

> **日期**: 2025-12-05  
> **分类**: 任务设计 / DRL 应用  
> **状态**: 已实现

---

## 1. 概述

### 1.1 任务定义

**Area Coverage (区域覆盖)** 任务要求 AUV 使用机载传感器完整扫描覆盖指定海域。该任务是 AUV 在海底测绘、搜索救援、管道巡检等场景中的核心能力。

### 1.2 研究动机

- **传统方法局限**: 割草机/螺旋等固定模式无法适应动态环境
- **DRL 优势**: 端到端学习自适应覆盖策略
- **研究空白**: DRL 在 AUV 覆盖任务中的应用论文较少，发表潜力大

### 1.3 参考论文

| 论文 | 期刊 | 方法 |
|------|------|------|
| Coverage Path Planning for Multi-AUV Considering Ocean Currents and Sonar Performance | Frontiers in Marine Science, 2024 | PSO + ELKAI |
| Coverage Path Planning Using Actor–Critic DRL | Sensors, 2025 | A2C, PPO |
| An Autonomous Coverage Path Planning Algorithm for Maritime SAR | Ocean Engineering, 2024 | DRL |

---

## 2. 问题建模

### 2.1 覆盖区域

- **区域定义**: 矩形海域 `[x_min, x_max, y_min, y_max]`
- **栅格化**: 将区域离散为 Grid Map，分辨率 `resolution` (m)
- **格子状态**: 
  - `0` = 未覆盖
  - `1` = 已覆盖
  - `-1` = 障碍物/禁区

### 2.2 传感器模型

```
检测范围: r(x, y, θ) 
- 简化模型: 固定半径圆形
- 高级模型: 随深度/地形变化的可变范围
```

### 2.3 终止条件

| 条件类型 | 判定 |
|---------|------|
| **成功** | 覆盖率 ≥ 95% |
| **失败** | 碰撞 / 能量耗尽 / 超出边界 |
| **超时** | 达到最大步数 |

---

## 3. DRL 方案设计

### 3.1 状态空间

| 类别 | 状态变量 | 维度 | 说明 |
|------|---------|------|------|
| **AUV 状态** | 位置 $(x, y, z)$ | 3 | 世界坐标系 |
| | 速度 $(u, v, w)$ | 3 | 体坐标系 |
| | 姿态 $(\phi, \theta, \psi)$ | 3 | 欧拉角 |
| **覆盖信息** | 局部覆盖图 | $N \times N$ | 以 AUV 为中心 |
| | 覆盖率 | 1 | 全局进度 |
| | 未覆盖方向 | 2 | 最近未覆盖区域方向 |
| **环境** | 洋流 $(u_c, v_c)$ | 2 | 当前位置洋流 |
| **能量** | 剩余能量 | 1 | 归一化 (可选) |

### 3.2 动作空间

```python
# 连续动作空间 (与现有任务一致)
action_space = Box(
    low=[-1, -1, -1],   # [推力, 舵角, 升沉]
    high=[1, 1, 1],
    dtype=np.float32
)
```

### 3.3 奖励函数

#### 覆盖奖励 (CoverageReward)

```
R_coverage = w1 * new_cells           # 新覆盖格子
           + w2 * milestone_bonus     # 里程碑奖励 (25%, 50%, 75%, 90%)
           + w3 * completion_bonus    # 完成奖励 (95%)
           - w4 * revisit_penalty     # 重复覆盖惩罚
           + w5 * direction_reward    # 朝向未覆盖区域
```

#### 效率奖励 (CoverageEfficiencyReward)

```
R_efficiency = coverage_gain / distance_traveled  # 距离效率
             + coverage_gain / energy_consumed    # 能量效率
             - overlap_ratio_penalty              # 重叠惩罚
             + speed_bonus                        # 速度奖励
```

### 3.4 推荐算法

| 算法 | 适用场景 | 推荐度 |
|------|---------|--------|
| **PPO** | 通用、稳定 | ⭐⭐⭐ |
| **SAC** | 连续动作、样本效率高 | ⭐⭐⭐ |
| **PPO-Lagrangian** | 带约束 (Safe RL) | ⭐⭐⭐⭐ |

---

## 4. 实现结构

### 4.1 文件结构

```
gym_ocean/tasks/area_coverage/
├── __init__.py                    # 模块导出
├── task.py                        # AreaCoveragePrimaryTask
├── coverage_map.py                # CoverageMap 覆盖地图
└── rewards/
    ├── __init__.py
    ├── coverage.py                # CoverageReward
    └── efficiency.py              # CoverageEfficiencyReward

gym_ocean/config/area_coverage/
└── defaults.yaml                  # 默认配置

examples/
└── area_coverage_demo.py          # 演示 + baseline 对比
```

### 4.2 核心类

#### AreaCoveragePrimaryTask

```python
from gym_ocean.tasks import get_primary_task

task = get_primary_task('area_coverage', {
    'bounds': (0, 100, 0, 100),      # 区域范围
    'resolution': 5.0,               # 栅格分辨率
    'sensor_radius': 10.0,           # 传感器半径
    'target_coverage': 0.95,         # 目标覆盖率
    'max_steps': 2000,               # 最大步数
})
```

#### CoverageMap

```python
from gym_ocean.tasks.area_coverage import CoverageMap, CoverageMapConfig

config = CoverageMapConfig(
    bounds=(0, 100, 0, 100),
    resolution=5.0,
    sensor_radius=10.0,
)
coverage_map = CoverageMap(config)

# 更新覆盖
result = coverage_map.update(position)
# result['new_covered']    # 新覆盖格子数
# result['revisited']      # 重复访问格子数
# result['coverage_rate']  # 当前覆盖率

# 获取观测
local_map = coverage_map.get_local_coverage_map(position, size=11)
direction = coverage_map.get_uncovered_direction(position)
```

---

## 5. Baseline 对比

### 5.1 测试配置

- **区域**: 100m × 100m
- **分辨率**: 5m (20×20 = 400 格子)
- **传感器半径**: 10m

### 5.2 结果

| 模式 | 覆盖率 | 距离 | 步数 | 重访率 | 效率 (coverage/km) |
|------|--------|------|------|--------|-------------------|
| **Lawnmower** | 95.5% | 693m | 49 | 23.0% | **1.38** |
| **Spiral** | 91.5% | 839m | 60 | 33.0% | 1.09 |
| **Random Walk** | 63.0% | 3833m | 801 | 97.1% | 0.16 |

### 5.3 DRL 目标

- **效率目标**: > 1.38 coverage/km (超越 Lawnmower)
- **覆盖目标**: ≥ 95%
- **自适应**: 能处理障碍物、洋流干扰

---

## 6. 实验设计建议

### 6.1 对比实验

```
实验1: 覆盖效率
  - DRL (PPO/SAC) vs Lawnmower vs Spiral vs Random
  - 指标: 覆盖率、距离、时间、能耗

实验2: 洋流鲁棒性
  - 无洋流 / 弱洋流 / 强洋流
  - 指标: 覆盖率下降程度

实验3: 障碍物场景
  - 无障碍 / 稀疏障碍 / 密集障碍
  - 指标: 碰撞率、覆盖率

实验4: 泛化性
  - 训练: 100×100 → 测试: 150×150, 50×50
  - 指标: 零样本覆盖率
```

### 6.2 消融实验

```
- 奖励组件消融: 去除各奖励项的影响
- 观测消融: 有/无局部覆盖图、有/无方向引导
- 能量约束: 有/无能量限制
```

---

## 7. 论文创新点

| 创新点 | 描述 | 对比 baseline |
|--------|------|--------------|
| **端到端 DRL 覆盖** | 直接学习覆盖策略 | vs 传统优化方法 |
| **自适应覆盖** | 适应动态环境 | vs 固定模式 |
| **洋流感知** | 利用/抵抗洋流 | vs 忽略洋流 |
| **Safe RL** | 能量/碰撞约束 | vs 无约束 |
| **局部观测泛化** | 不同区域大小泛化 | vs 固定区域 |

---

## 8. 下一步工作

- [ ] 集成到 Gymnasium 环境 (`OceanAreaCoverageEnv`)
- [ ] 添加声呐性能建模 (参考论文 #4)
- [ ] 实现多 AUV 协作覆盖 (MARL)
- [ ] 训练并评估 DRL agent
- [ ] 撰写实验论文

---

## 9. 相关文件

| 文件 | 描述 |
|------|------|
| `gym_ocean/tasks/area_coverage/task.py` | 任务主类 |
| `gym_ocean/tasks/area_coverage/coverage_map.py` | 覆盖地图 |
| `gym_ocean/config/area_coverage/defaults.yaml` | 默认配置 |
| `examples/area_coverage_demo.py` | 演示脚本 |

---

## 10. 参考资料

1. Galceran & Carreras (2013). "A survey on coverage path planning for robotics" - 经典综述
2. Frontiers in Marine Science (2024). "Coverage path planning for multi-AUV considering ocean currents and sonar performance"
3. Sensors (2025). "Coverage Path Planning Using Actor–Critic Deep Reinforcement Learning"
