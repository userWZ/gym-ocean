<!-- DEPRECATED: Legacy architecture draft (core/simulation/navigation stack); current repo uses gym_ocean/envs + tasks + vehicles. -->
# Gym-Ocean 架构设计文档

## 概述

本文档详细介绍了 Gym-Ocean 的重构架构设计。该架构遵循现代软件工程最佳实践，具有清晰的关注点分离、SOLID 原则应用和成熟的设计模式实现。

Gym-Ocean 从原始的 416 行单一环境文件重构为模块化、可扩展、可测试的专业架构，适合学术研究和工业应用。

---

## 核心架构原则

### 1. **单一职责原则 (Single Responsibility Principle)**
每个类只负责一个明确定义的功能。例如：
- `AUVDynamics` 只负责动力学计算
- `AUVKinematics` 只负责坐标转换
- `PathFollower` 只负责路径跟踪逻辑

**好处**：
- 代码易于理解和维护
- 修改一个功能不会影响其他功能
- 测试更加简单和独立

### 2. **依赖倒置原则 (Dependency Inversion Principle)**
高层模块不依赖于低层模块的具体实现，而是依赖于抽象接口。

**示例**：
- `OceanNavigationEnv` 依赖于 `Task` 抽象接口，而不是具体的 `PathFollowingTask`
- 可以轻松替换不同的任务类型而不修改环境代码

**好处**：
- 松耦合的系统设计
- 易于替换和扩展组件
- 支持依赖注入和模拟测试

### 3. **策略模式 (Strategy Pattern)**
任务系统使用策略模式，允许在运行时切换不同的任务类型。

**实现**：
```python
# 所有任务继承自 Task 基类
class Task(ABC):
    @abstractmethod
    def compute_reward(self, state, action, next_state):
        pass

# 具体策略实现
class PathFollowingTask(Task):
    def compute_reward(self, state, action, next_state):
        # 路径跟踪奖励逻辑
        return reward

class ObstacleAvoidanceTask(Task):
    def compute_reward(self, state, action, next_state):
        # 避障奖励逻辑
        return reward
```

**好处**：
- 添加新任务类型无需修改现有代码
- 任务可以自由组合和切换
- 符合开闭原则（对扩展开放，对修改封闭）

### 4. **工厂模式 (Factory Pattern)**
场景和环境通过工厂方法创建，集中管理对象创建逻辑。

**实现**：
```python
# 场景工厂
def create_scenario(scenario_name, config):
    if scenario_name == "beginner":
        return BeginnerScenario(config)
    elif scenario_name == "expert":
        return ExpertScenario(config)
    # ...
```

**好处**：
- 对象创建逻辑集中管理
- 易于添加新场景类型
- 隐藏复杂的初始化细节

### 5. **接口隔离原则 (Interface Segregation)**
组件之间通过清晰、最小化的接口进行交互。

**示例**：
- `Vehicle` 接口只暴露必要的车辆操作方法
- `PhysicsEngine` 接口只定义物理仿真相关的方法

**好处**：
- 减少组件间的耦合
- 接口清晰易懂
- 便于模拟和测试

### 6. **组合优于继承 (Composition over Inheritance)**
使用组合而非继承来实现代码复用。

**示例**：
```python
class AUV:
    def __init__(self, config):
        # 通过组合其他组件
        self.dynamics = AUVDynamics(config)
        self.kinematics = AUVKinematics()
        self.actuators = AUVActuators(config)
```

**好处**：
- 更灵活的代码结构
- 避免深层继承树
- 组件可以独立复用

---

## 目录结构详解

```
gym_ocean/
├── core/                       # 核心抽象层 - 定义系统的基础接口
│   ├── __init__.py
│   ├── base_env.py            # 环境基类（Gymnasium接口）
│   ├── task.py                # 任务抽象（策略模式）
│   ├── vehicle.py             # 车辆接口（抽象车辆行为）
│   └── physics_engine.py      # 物理引擎接口
│
├── simulation/                 # 仿真基础设施 - 物理仿真核心
│   ├── __init__.py
│   ├── physics_engine.py      # 分析物理引擎实现
│   ├── episode_manager.py     # Episode生命周期管理
│   └── integrators.py         # 数值积分器（RK45, RK4, Euler）
│
├── vehicles/                   # 车辆模型 - 水下航行器实现
│   ├── __init__.py
│   └── auv/                   # AUV模块化实现
│       ├── __init__.py
│       ├── auv_base.py        # AUV主类（协调所有子系统）
│       ├── auv_config.py      # 配置数据类（参数管理）
│       ├── auv_dynamics.py    # 6-DOF动力学方程
│       ├── auv_kinematics.py  # 坐标转换和姿态计算
│       └── auv_actuators.py   # 执行器系统（推进器、控制面）
│
├── navigation/                 # 导航系统 - 路径规划和跟踪
│   ├── __init__.py
│   ├── path_follower.py        # 路径跟踪制导
│   └── waypoint_manager.py    # 航点序列管理
│
├── environment/                # 环境模型 - 海洋环境建模
│   ├── __init__.py
│   ├── ocean/                 # 海洋动力学
│   │   ├── __init__.py
│   │   ├── simple_current.py      # 简单洋流模型（快速）
│   │   └── jonswap_current.py     # JONSWAP洋流模型（物理真实）
│   └── terrain/               # 地形系统
│       ├── __init__.py
│       └── seafloor.py        # 海底地形建模
│
├── envs/                       # 环境实现 - Gymnasium环境
│   ├── __init__.py
│   ├── ocean_navigation_env.py    # 主环境（新架构）
│   ├── tasks/                     # 任务实现（策略模式）
│   │   ├── __init__.py
│   │   ├── path_following.py      # 路径跟踪任务
│   │   ├── obstacle_avoidance.py  # 避障任务
│   │   └── energy_efficiency.py   # 能效优化任务
│   ├── components/                # 环境组件
│   │   ├── __init__.py
│   │   ├── observation_manager.py    # 观测管理
│   │   ├── sensor_system.py          # 传感器系统
│   │   ├── energy_monitor.py         # 能量监控
│   │   ├── reward_calculator.py      # 奖励计算
│   │   └── constraint_evaluator.py   # 约束评估
│   └── scenarios/                 # 场景系统
│       ├── __init__.py
│       ├── base.py               # 场景基类
│       ├── registry.py           # 场景注册表
│       ├── scenario_generator.py # 场景生成器
│       ├── missions/             # 任务场景
│       ├── moving/               # 移动障碍物场景
│       ├── test/                 # 测试场景
│       └── training/             # 训练场景
│
├── objects/                    # 对象模型 - 几何和物理对象
│   ├── __init__.py
│   └── resources/              # 3D模型资源
│       ├── AUV.obj
│       └── USV.obj
│
└── utils/                      # 工具函数 - 辅助功能
    ├── geomutils.py           # 几何工具
    ├── visualization.py       # 可视化工具
    ├── gym_renderer.py        # Gymnasium渲染器
    ├── ocean_visualization.py # 海洋可视化
    └── realtime_visualization.py # 实时可视化
```

### 目录职责说明

#### `core/` - 核心抽象层
**作用**：定义系统的基础架构和接口，所有具体实现都基于这些抽象。

- **不包含具体实现**：只定义接口和抽象基类
- **高层设计**：体现系统的整体架构思想
- **稳定性高**：这层代码很少需要修改

#### `simulation/` - 仿真基础设施
**作用**：提供物理仿真的核心功能。

- **物理引擎**：集成动力学方程、力计算、碰撞检测
- **Episode管理**：跟踪仿真步数、统计数据、历史记录
- **数值积分**：提供多种积分方法以平衡精度和速度

#### `vehicles/auv/` - AUV模块
**作用**：完整的水下航行器实现，高度模块化。

**设计亮点**：
- 从原来的 `auv3d.py` 单文件拆分为 5 个专业模块
- 每个模块职责单一，可独立测试
- 使用组合而非继承

#### `navigation/` - 导航系统
**作用**：处理路径规划和跟踪相关的所有逻辑。

- **路径跟踪**：计算交叉轨迹误差（cross-track error）
- **航点管理**：管理航点序列、切换逻辑、完成检测

#### `environment/` - 环境模型
**作用**：模拟真实的海洋环境。

**双洋流系统**：
- `SimpleCurrent`：简单均匀流场，计算快速，适合快速训练
- `JONSWAPCurrent`：基于 JONSWAP 谱的物理真实洋流，适合高保真仿真

#### `envs/` - 环境实现
**作用**：Gymnasium 环境的具体实现。

**核心组件**：
- `OceanNavigationEnv`：主环境，协调所有子系统
- `tasks/`：不同任务类型的实现（策略模式）
- `scenarios/`：预设场景系统

---

## 组件关系图

### 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    OceanNavigationEnv                           │
│                   (Gymnasium Environment)                        │
│                                                                  │
│  ┌────────────┐  ┌──────────────┐  ┌───────────────────────┐  │
│  │  Vehicle   │  │ PhysicsEngine│  │   Task (Strategy)     │  │
│  │   (AUV)    │  │              │  │  - PathFollowing      │  │
│  └────────────┘  └──────────────┘  │  - ObstacleAvoidance  │  │
│        │               │            │  - EnergyEfficiency   │  │
│        │               │            └───────────────────────┘  │
│        ▼               ▼                                        │
│  ┌────────────────────────────┐   ┌──────────────────────┐   │
│  │     EpisodeManager         │   │    Navigation        │   │
│  │  - Step tracking           │   │  - PathFollower       │   │
│  │  - Statistics              │   │  - WaypointManager   │   │
│  └────────────────────────────┘   └──────────────────────┘   │
│                                                                  │
│  ┌────────────────────────────────────────────────────────┐   │
│  │              Observation System                         │   │
│  │  - ObservationManager  - SensorSystem                   │   │
│  │  - EnergyMonitor       - ConstraintEvaluator            │   │
│  └────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### AUV 内部结构

```
┌─────────────────────────────────────────────────────┐
│                      AUV                             │
│                   (主协调器)                          │
│                                                      │
│  ┌──────────────────┐  ┌──────────────────┐        │
│  │   AUVDynamics    │  │  AUVKinematics   │        │
│  │  - 6-DOF方程     │  │  - 坐标转换      │        │
│  │  - 质量矩阵      │  │  - 欧拉角        │        │
│  │  - 阻尼矩阵      │  │  - 旋转矩阵      │        │
│  │  - 力计算        │  │  - 速度变换      │        │
│  └──────────────────┘  └──────────────────┘        │
│           │                      │                  │
│           └──────────┬───────────┘                  │
│                      ▼                              │
│           ┌──────────────────┐                      │
│           │  AUVActuators    │                      │
│           │  - 推进器        │                      │
│           │  - 控制面        │                      │
│           │  - 功率计算      │                      │
│           └──────────────────┘                      │
│                      │                              │
│                      ▼                              │
│              ┌──────────────┐                       │
│              │  AUVConfig   │                       │
│              │  (参数配置)   │                       │
│              └──────────────┘                       │
└─────────────────────────────────────────────────────┘
```

### 数据流图

```
┌─────────┐
│  Action │  (来自智能体)
└────┬────┘
     │
     ▼
┌─────────────────────────────────────┐
│       AUVActuators                  │
│  验证并转换为力和力矩                │
└──────────┬──────────────────────────┘
           │ forces, moments
           ▼
┌─────────────────────────────────────┐
│       AUVDynamics                   │
│  计算加速度（a = M^-1 * (τ - Dv)）  │
└──────────┬──────────────────────────┘
           │ accelerations
           ▼
┌─────────────────────────────────────┐
│       Integrator (RK45)             │
│  数值积分得到速度和位置               │
└──────────┬──────────────────────────┘
           │ velocities, positions
           ▼
┌─────────────────────────────────────┐
│       AUVKinematics                 │
│  坐标转换和姿态更新                  │
└──────────┬──────────────────────────┘
           │ state
           ▼
┌─────────────────────────────────────┐
│       Task                          │
│  计算奖励和终止条件                  │
└──────────┬──────────────────────────┘
           │ reward, terminated
           ▼
┌─────────────────────────────────────┐
│       ObservationManager            │
│  构建观测向量                        │
└──────────┬──────────────────────────┘
           │ observation
           ▼
┌─────────┐
│ 智能体  │
└─────────┘
```

---

## 核心类详解

### 核心抽象层 (core/)

#### 1. BaseOceanEnv
**文件**：`core/base_env.py`

**职责**：
- 定义所有海洋环境的基础接口
- 实现 Gymnasium 的 `gym.Env` 接口
- 管理环境生命周期

**关键方法**：
```python
class BaseOceanEnv(gym.Env):
    @abstractmethod
    def reset(self, seed=None, options=None):
        """重置环境到初始状态"""
        pass
    
    @abstractmethod
    def step(self, action):
        """执行一步仿真"""
        pass
    
    @abstractmethod
    def render(self):
        """渲染环境"""
        pass
    
    @abstractmethod
    def close(self):
        """清理资源"""
        pass
```

**设计要点**：
- 符合 Gymnasium 标准
- 提供扩展点供子类定制
- 处理通用的环境管理逻辑

#### 2. Task
**文件**：`core/task.py`

**职责**：
- 定义任务的抽象接口（策略模式）
- 封装任务特定的奖励函数和终止条件
- 管理任务状态

**关键方法**：
```python
class Task(ABC):
    @abstractmethod
    def reset(self, **kwargs):
        """重置任务状态"""
        pass
    
    @abstractmethod
    def compute_reward(self, state, action, next_state):
        """计算奖励"""
        pass
    
    @abstractmethod
    def is_terminated(self, state):
        """检查是否成功完成"""
        pass
    
    @abstractmethod
    def is_truncated(self, state):
        """检查是否失败"""
        pass
```

**为什么使用策略模式**：
- ✅ 任务逻辑与环境解耦
- ✅ 可以在运行时切换任务
- ✅ 易于添加新任务类型
- ✅ 符合开闭原则

#### 3. Vehicle
**文件**：`core/vehicle.py`

**职责**：
- 定义水下航行器的通用接口
- 抽象车辆的状态和行为

**关键接口**：
```python
class Vehicle(ABC):
    @abstractmethod
    def step(self, action, dt):
        """更新车辆状态"""
        pass
    
    @abstractmethod
    def reset(self, initial_state=None):
        """重置车辆到初始状态"""
        pass
    
    @property
    @abstractmethod
    def position(self):
        """3D位置 [x, y, z]"""
        pass
    
    @property
    @abstractmethod
    def velocity(self):
        """3D速度 [u, v, w]"""
        pass
    
    @property
    @abstractmethod
    def orientation(self):
        """姿态角 [roll, pitch, yaw]"""
        pass
```

**扩展性**：
- 可以实现不同类型的水下航行器（AUV, ROV, Glider）
- 接口统一，易于替换

#### 4. PhysicsEngine
**文件**：`core/physics_engine.py`

**职责**：
- 定义物理仿真引擎的接口
- 协调动力学计算、环境力和碰撞检测

**关键方法**：
```python
class PhysicsEngine(ABC):
    @abstractmethod
    def step(self, vehicle, environment, dt):
        """执行一步物理仿真"""
        pass
    
    @abstractmethod
    def compute_environmental_forces(self, vehicle, environment):
        """计算环境力（洋流、浮力等）"""
        pass
    
    @abstractmethod
    def check_collisions(self, vehicle, obstacles):
        """检测碰撞"""
        pass
```

---

### 仿真层 (simulation/)

#### 1. AnalyticalPhysicsEngine
**文件**：`simulation/physics_engine.py`

**职责**：
- 基于分析模型的物理引擎实现
- 集成动力学、环境力和碰撞检测

**实现细节**：
```python
class AnalyticalPhysicsEngine(PhysicsEngine):
    def __init__(self, integrator='rk45'):
        self.integrator = self._create_integrator(integrator)
    
    def step(self, vehicle, environment, dt):
        # 1. 计算环境力
        env_forces = self.compute_environmental_forces(vehicle, environment)
        
        # 2. 更新车辆状态
        vehicle.step(env_forces, dt)
        
        # 3. 检测碰撞
        collision = self.check_collisions(vehicle, environment.obstacles)
        
        return collision
```

**特点**：
- 支持多种积分器（RK45、RK4、Euler）
- 高精度仿真
- 计算效率高

#### 2. EpisodeManager
**文件**：`simulation/episode_manager.py`

**职责**：
- 管理 Episode 的生命周期
- 收集和统计数据
- 跟踪仿真历史

**功能**：
```python
class EpisodeManager:
    def __init__(self, max_steps=1000):
        self.max_steps = max_steps
        self.current_step = 0
        self.episode_history = []
        self.statistics = {}
    
    def reset(self):
        """开始新的 Episode"""
        self.current_step = 0
        self.episode_history = []
    
    def step(self, state, action, reward):
        """记录一步仿真数据"""
        self.current_step += 1
        self.episode_history.append({
            'step': self.current_step,
            'state': state,
            'action': action,
            'reward': reward
        })
    
    def is_truncated(self):
        """检查是否超过最大步数"""
        return self.current_step >= self.max_steps
```

**数据收集**：
- 完整的轨迹历史
- Episode 统计（总奖励、成功率等）
- 性能指标（能耗、路径长度等）

#### 3. Integrators
**文件**：`simulation/integrators.py`

**职责**：
- 提供多种数值积分方法
- 平衡精度和计算速度

**实现的积分器**：

**a) Euler 方法**（一阶）：
```python
def euler_step(state, derivative, dt):
    """
    最简单的积分方法
    state_{n+1} = state_n + dt * derivative
    """
    return state + dt * derivative
```
- **优点**：速度最快
- **缺点**：精度较低
- **适用**：快速原型开发

**b) RK4 方法**（四阶龙格-库塔）：
```python
def rk4_step(state, derivative_func, dt):
    """
    经典的四阶龙格-库塔方法
    平衡精度和速度
    """
    k1 = derivative_func(state)
    k2 = derivative_func(state + 0.5*dt*k1)
    k3 = derivative_func(state + 0.5*dt*k2)
    k4 = derivative_func(state + dt*k3)
    return state + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
```
- **优点**：高精度，稳定性好
- **缺点**：计算量适中
- **适用**：大多数仿真场景

**c) RK45 方法**（自适应步长）：
```python
class RK45Integrator:
    """
    基于 Runge-Kutta-Fehlberg 方法
    自适应步长控制
    """
    def step(self, state, derivative_func, dt, tolerance=1e-6):
        # 计算不同阶的估计
        # 根据误差动态调整步长
        # 保证精度的同时提高效率
```
- **优点**：最高精度，自适应步长
- **缺点**：计算量较大
- **适用**：高保真仿真

---

### 车辆层 (vehicles/auv/)

#### 1. AUV (主类)
**文件**：`vehicles/auv/auv_base.py`

**职责**：
- 协调所有 AUV 子系统
- 提供统一的 AUV 接口
- 实现 `Vehicle` 接口

**组合结构**：
```python
class AUV(Vehicle):
    def __init__(self, config: AUVConfig):
        # 组合各个子系统
        self.config = config
        self.dynamics = AUVDynamics(config)
        self.kinematics = AUVKinematics()
        self.actuators = AUVActuators(config)
        
        # 状态变量
        self._state = np.zeros(12)  # [x,y,z, φ,θ,ψ, u,v,w, p,q,r]
    
    def step(self, action, dt):
        # 1. 执行器处理
        forces, moments = self.actuators.compute_forces(action)
        
        # 2. 动力学计算
        acceleration = self.dynamics.compute_acceleration(
            self._state, forces, moments
        )
        
        # 3. 数值积分
        self._state = self.integrate(self._state, acceleration, dt)
        
        # 4. 运动学更新
        self.kinematics.update(self._state)
        
        return self._state
```

**设计优势**：
- 清晰的组件分离
- 每个子系统可独立测试和优化
- 易于理解和维护

#### 2. AUVConfig
**文件**：`vehicles/auv/auv_config.py`

**职责**：
- 集中管理所有 AUV 参数
- 提供参数验证
- 支持配置的序列化和反序列化

**实现**：
```python
@dataclass
class AUVConfig:
    """AUV 配置参数（使用 dataclass）"""
    
    # 物理参数
    mass: float = 30.0              # 质量 (kg)
    length: float = 1.5             # 长度 (m)
    diameter: float = 0.2           # 直径 (m)
    
    # 惯性参数
    Ix: float = 1.0                 # x轴转动惯量
    Iy: float = 10.0                # y轴转动惯量
    Iz: float = 10.0                # z轴转动惯量
    
    # 阻尼系数
    Xu: float = -5.0                # 纵向线性阻尼
    Yv: float = -10.0               # 横向线性阻尼
    Zw: float = -10.0               # 垂向线性阻尼
    
    # 执行器参数
    max_thrust: float = 50.0        # 最大推力 (N)
    max_rudder_angle: float = 30.0  # 最大舵角 (度)
    
    # 仿真参数
    step_size: float = 0.1          # 时间步长 (s)
    integrator: str = 'rk45'        # 积分器类型
    
    def __post_init__(self):
        """参数验证"""
        assert self.mass > 0, "质量必须为正"
        assert self.step_size > 0, "时间步长必须为正"
```

**好处**：
- 类型安全
- 自动生成 `__init__`、`__repr__` 等方法
- 支持默认值
- 易于序列化

#### 3. AUVDynamics
**文件**：`vehicles/auv/auv_dynamics.py`

**职责**：
- 实现 6-DOF（六自由度）动力学方程
- 计算质量矩阵、阻尼矩阵
- 计算加速度

**核心方程**：
```
M * dν/dt + C(ν) * ν + D(ν) * ν + g(η) = τ

其中：
- M: 质量矩阵（包括附加质量）
- C(ν): 科里奥利和向心力矩阵
- D(ν): 阻尼矩阵（线性和二次阻尼）
- g(η): 重力和浮力
- τ: 外力和力矩
- ν = [u,v,w,p,q,r]: 速度向量（体坐标系）
- η = [x,y,z,φ,θ,ψ]: 位置和姿态向量（惯性坐标系）
```

**实现**：
```python
class AUVDynamics:
    def __init__(self, config: AUVConfig):
        self.config = config
        self._build_mass_matrix()
        self._build_damping_matrix()
    
    def _build_mass_matrix(self):
        """构建质量矩阵 M（6x6）"""
        # 对角元素：质量和转动惯量
        # 非对角元素：附加质量（流体动力学效应）
        self.M = np.diag([
            self.config.mass + self.config.Xud,  # X方向
            self.config.mass + self.config.Yvd,  # Y方向
            self.config.mass + self.config.Zwd,  # Z方向
            self.config.Ix,                       # Roll
            self.config.Iy,                       # Pitch
            self.config.Iz                        # Yaw
        ])
    
    def _build_damping_matrix(self):
        """构建阻尼矩阵 D（6x6）"""
        # 线性阻尼 + 二次阻尼
        pass
    
    def compute_acceleration(self, state, forces, moments):
        """
        计算加速度
        
        Args:
            state: [x,y,z, φ,θ,ψ, u,v,w, p,q,r]
            forces: [Fx, Fy, Fz]
            moments: [Mx, My, Mz]
        
        Returns:
            acceleration: [du,dv,dw, dp,dq,dr]
        """
        # 提取速度
        velocity = state[6:12]
        
        # 计算科里奥利力
        C = self._coriolis_matrix(velocity)
        
        # 计算阻尼力
        D = self._damping_forces(velocity)
        
        # 计算重力和浮力
        g = self._gravity_buoyancy(state[3:6])
        
        # 组合所有力
        tau = np.concatenate([forces, moments])
        
        # 求解加速度: a = M^-1 * (τ - C*ν - D*ν - g)
        acceleration = np.linalg.solve(
            self.M,
            tau - C @ velocity - D - g
        )
        
        return acceleration
```

**物理建模亮点**：
- 完整的 6-DOF 模型
- 包含附加质量效应
- 非线性阻尼
- 重力和浮力

#### 4. AUVKinematics
**文件**：`vehicles/auv/auv_kinematics.py`

**职责**：
- 坐标系转换（体坐标系 ↔ 惯性坐标系）
- 欧拉角计算
- 旋转矩阵

**核心公式**：
```
dη/dt = J(η) * ν

其中：
J(η): 雅可比矩阵（坐标转换矩阵）
```

**实现**：
```python
class AUVKinematics:
    @staticmethod
    def rotation_matrix(roll, pitch, yaw):
        """
        计算旋转矩阵 R (3x3)
        从体坐标系到惯性坐标系
        
        R = Rz(ψ) * Ry(θ) * Rx(φ)
        """
        cr, sr = np.cos(roll), np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw), np.sin(yaw)
        
        R = np.array([
            [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
            [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
            [-sp,   cp*sr,            cp*cr]
        ])
        
        return R
    
    @staticmethod
    def jacobian_matrix(roll, pitch, yaw):
        """
        计算雅可比矩阵 J (6x6)
        用于速度坐标转换
        """
        R = AUVKinematics.rotation_matrix(roll, pitch, yaw)
        
        T = np.array([
            [1, np.sin(roll)*np.tan(pitch), np.cos(roll)*np.tan(pitch)],
            [0, np.cos(roll),               -np.sin(roll)],
            [0, np.sin(roll)/np.cos(pitch), np.cos(roll)/np.cos(pitch)]
        ])
        
        J = np.block([
            [R,           np.zeros((3,3))],
            [np.zeros((3,3)), T]
        ])
        
        return J
    
    @staticmethod
    def body_to_inertial(velocity_body, roll, pitch, yaw):
        """体坐标系速度 → 惯性坐标系速度"""
        R = AUVKinematics.rotation_matrix(roll, pitch, yaw)
        return R @ velocity_body
```

**重要性**：
- 传感器测量通常在体坐标系
- 路径规划在惯性坐标系
- 需要频繁的坐标转换

#### 5. AUVActuators
**文件**：`vehicles/auv/auv_actuators.py`

**职责**：
- 执行器建模（推进器、控制面）
- 命令验证和饱和限制
- 力和力矩计算
- 功率消耗估算

**实现**：
```python
class AUVActuators:
    def __init__(self, config: AUVConfig):
        self.config = config
    
    def compute_forces(self, action):
        """
        将控制命令转换为力和力矩
        
        Args:
            action: [u_c, δ_e, δ_r]
                u_c: 推进器命令 [-1, 1]
                δ_e: 升降舵角度 [-1, 1]
                δ_r: 方向舵角度 [-1, 1]
        
        Returns:
            forces: [Fx, Fy, Fz]
            moments: [Mx, My, Mz]
        """
        # 1. 验证和饱和
        u_c = np.clip(action[0], -1, 1)
        delta_e = np.clip(action[1], -1, 1)
        delta_r = np.clip(action[2], -1, 1)
        
        # 2. 推进器力
        thrust = u_c * self.config.max_thrust
        forces = np.array([thrust, 0, 0])
        
        # 3. 控制面力矩
        # 升降舵 → Pitch力矩
        pitch_moment = delta_e * self.config.control_surface_effectiveness
        # 方向舵 → Yaw力矩
        yaw_moment = delta_r * self.config.control_surface_effectiveness
        
        moments = np.array([0, pitch_moment, yaw_moment])
        
        # 4. 计算功率
        self.power = self._compute_power(u_c)
        
        return forces, moments
    
    def _compute_power(self, thrust_command):
        """
        功率消耗模型
        P = P_0 + k * T^2
        
        - P_0: 基础功率（电子设备）
        - k: 推进效率系数
        - T: 推力
        """
        thrust = thrust_command * self.config.max_thrust
        power = self.config.base_power + \
                self.config.thrust_power_coeff * thrust**2
        return power
```

**建模考虑**：
- 执行器饱和（物理限制）
- 推进器效率曲线
- 控制面效能（依赖速度）
- 功率消耗（用于能效优化）

---

### 导航层 (navigation/)

#### 1. PathFollower
**文件**：`navigation/path_follower.py`

**职责**：
- 计算路径跟踪误差
- 提供制导命令
- 支持多种跟踪算法

**核心概念 - Cross-Track Error**：
```
交叉轨迹误差（CTE）：车辆到路径的最短距离

      路径
        |
        |
        * ← 最近点
       /|
      / |
     /  | ← CTE
    /   |
   *    |
  车辆
```

**实现**：
```python
class PathFollower:
    def __init__(self, path, lookahead_distance=5.0):
        self.path = path  # Path3D 对象
        self.lookahead_distance = lookahead_distance
        self.current_segment = 0
    
    def compute_errors(self, position):
        """
        计算路径跟踪误差
        
        Returns:
            cross_track_error: 交叉轨迹误差（横向）
            along_track_error: 沿轨误差（纵向）
            altitude_error: 高度误差
        """
        # 1. 找到路径上最近的点
        closest_point, closest_index = self._find_closest_point(position)
        
        # 2. 计算交叉轨迹误差
        error_vector = position - closest_point
        cross_track_error = np.linalg.norm(error_vector[:2])  # 水平面
        altitude_error = error_vector[2]  # 深度
        
        # 3. 计算沿轨误差
        along_track_error = self._compute_along_track_error(
            position, closest_index
        )
        
        return cross_track_error, along_track_error, altitude_error
    
    def get_guidance_command(self, position, heading):
        """
        基于 Pure Pursuit 算法的制导命令
        
        Returns:
            desired_heading: 期望航向
            desired_depth: 期望深度
        """
        # 1. 找到前视点（lookahead point）
        lookahead_point = self._get_lookahead_point(position)
        
        # 2. 计算期望航向
        dx = lookahead_point[0] - position[0]
        dy = lookahead_point[1] - position[1]
        desired_heading = np.arctan2(dy, dx)
        
        # 3. 期望深度
        desired_depth = lookahead_point[2]
        
        return desired_heading, desired_depth
```

**支持的算法**：
- **Pure Pursuit**: 简单有效的跟踪算法
- **Line-of-Sight (LOS)**: 适合海洋环境
- **Model Predictive Control (MPC)**: 高级优化方法（计划中）

#### 2. WaypointManager
**文件**：`navigation/waypoint_manager.py`

**职责**：
- 管理航点序列
- 检测航点到达
- 自动切换到下一个航点

**实现**：
```python
class WaypointManager:
    def __init__(self, waypoints, arrival_radius=5.0):
        """
        Args:
            waypoints: List[[x,y,z], ...] 航点列表
            arrival_radius: 到达判定半径 (m)
        """
        self.waypoints = np.array(waypoints)
        self.arrival_radius = arrival_radius
        self.current_index = 0
        self.completed = False
    
    def update(self, position):
        """
        更新当前航点
        
        Returns:
            current_waypoint: 当前目标航点
            is_completed: 是否完成所有航点
        """
        if self.completed:
            return self.waypoints[-1], True
        
        # 检查是否到达当前航点
        current_waypoint = self.waypoints[self.current_index]
        distance = np.linalg.norm(position - current_waypoint)
        
        if distance < self.arrival_radius:
            # 到达，切换到下一个
            self.current_index += 1
            
            if self.current_index >= len(self.waypoints):
                # 完成所有航点
                self.completed = True
                return self.waypoints[-1], True
        
        return self.waypoints[self.current_index], False
    
    def get_progress(self):
        """获取完成进度 [0, 1]"""
        return self.current_index / len(self.waypoints)
```

---

### 环境层 (environment/)

#### 1. SimpleCurrent
**文件**：`environment/ocean/simple_current.py`

**职责**：
- 简单均匀洋流模型
- 快速计算
- 适合训练

**模型**：
```python
class SimpleCurrent:
    def __init__(self, velocity=[0.5, 0.0, 0.0]):
        """
        均匀洋流
        
        Args:
            velocity: [vx, vy, vz] 洋流速度 (m/s)
        """
        self.velocity = np.array(velocity)
    
    def get_current(self, position, time):
        """
        获取指定位置的洋流速度
        
        Returns:
            current_velocity: [vx, vy, vz]
        """
        return self.velocity  # 均匀分布，与位置无关
    
    def compute_force(self, vehicle_velocity, vehicle_area=1.0):
        """
        计算洋流对车辆的作用力
        
        F = 0.5 * ρ * Cd * A * (v_current - v_vehicle)^2
        """
        relative_velocity = self.velocity - vehicle_velocity
        drag_coeff = 0.5
        water_density = 1025.0  # kg/m^3
        
        force = 0.5 * water_density * drag_coeff * vehicle_area * \
                relative_velocity * np.abs(relative_velocity)
        
        return force
```

#### 2. JONSWAPCurrent
**文件**：`environment/ocean/jonswap_current.py`

**职责**：
- 基于 JONSWAP 谱的真实洋流模型
- 考虑波浪效应
- 高保真仿真

**JONSWAP 谱**：
```
JONSWAP 谱是描述海浪能量分布的经典模型：

S(ω) = αg² / ω⁵ * exp[-1.25(ωp/ω)⁴] * γ^exp[-(ω-ωp)²/(2σ²ωp²)]

其中：
- α: 谱参数
- g: 重力加速度
- ω: 波浪频率
- ωp: 峰值频率
- γ: 峰值增强因子
- σ: 谱宽参数
```

**实现**：
```python
class JONSWAPCurrent:
    def __init__(self, significant_wave_height=2.0, peak_period=8.0):
        """
        Args:
            significant_wave_height: 有效波高 Hs (m)
            peak_period: 峰值周期 Tp (s)
        """
        self.Hs = significant_wave_height
        self.Tp = peak_period
        self.wp = 2 * np.pi / peak_period  # 峰值频率
        
        # 生成频率成分
        self.frequencies = np.linspace(0.05, 2.0, 100)
        self.amplitudes = self._compute_amplitudes()
        self.phases = np.random.uniform(0, 2*np.pi, 100)
    
    def _jonswap_spectrum(self, omega):
        """JONSWAP 谱密度函数"""
        alpha = 0.0081  # 谱参数
        gamma = 3.3     # 峰值增强因子
        
        # 标准 JONSWAP 公式
        sigma = 0.07 if omega <= self.wp else 0.09
        
        A = alpha * (9.81**2) / (omega**5)
        B = np.exp(-1.25 * (self.wp / omega)**4)
        C = gamma ** np.exp(-(omega - self.wp)**2 / (2 * sigma**2 * self.wp**2))
        
        return A * B * C
    
    def get_current(self, position, time):
        """
        计算时变洋流速度
        
        使用多个正弦波叠加模拟随机海浪
        """
        velocity = np.zeros(3)
        
        for i, omega in enumerate(self.frequencies):
            k = omega**2 / 9.81  # 波数
            
            # 波浪的水平和垂直速度分量
            phase = k * position[0] - omega * time + self.phases[i]
            amplitude = self.amplitudes[i]
            
            # 深水波速度场
            velocity[0] += amplitude * omega * np.cos(phase)  # 水平
            velocity[2] += amplitude * omega * np.sin(phase)  # 垂直
        
        return velocity
```

**物理真实性**：
- 基于实际海洋观测数据
- 考虑波浪-波浪相互作用
- 时变和空间变化

#### 3. Seafloor
**文件**：`environment/terrain/seafloor.py`

**职责**：
- 海底地形建模
- 碰撞检测
- 地形可视化

**实现**：
```python
class Seafloor:
    def __init__(self, bounds, resolution=1.0, noise_scale=10.0):
        """
        Args:
            bounds: [[xmin,xmax], [ymin,ymax]]
            resolution: 网格分辨率 (m)
            noise_scale: 地形起伏尺度 (m)
        """
        self.bounds = bounds
        self.resolution = resolution
        
        # 生成地形网格
        self._generate_terrain(noise_scale)
    
    def _generate_terrain(self, noise_scale):
        """使用 Perlin 噪声生成地形"""
        x = np.arange(self.bounds[0][0], self.bounds[0][1], self.resolution)
        y = np.arange(self.bounds[1][0], self.bounds[1][1], self.resolution)
        
        self.X, self.Y = np.meshgrid(x, y)
        
        # Perlin 噪声生成起伏
        self.Z = self._perlin_noise(self.X, self.Y) * noise_scale
    
    def get_depth(self, x, y):
        """获取指定位置的海底深度"""
        # 双线性插值
        i = int((x - self.bounds[0][0]) / self.resolution)
        j = int((y - self.bounds[1][0]) / self.resolution)
        
        if 0 <= i < self.Z.shape[0] and 0 <= j < self.Z.shape[1]:
            return self.Z[i, j]
        return 0.0
    
    def check_collision(self, position, vehicle_radius=1.0):
        """检查车辆是否碰撞海底"""
        seafloor_depth = self.get_depth(position[0], position[1])
        vehicle_bottom = position[2] + vehicle_radius
        
        return vehicle_bottom >= seafloor_depth
```

---

### 任务层 (envs/tasks/)

#### 1. PathFollowingTask
**文件**：`envs/tasks/path_following.py`

**职责**：
- 路径跟踪任务逻辑
- 基于 CTE 的奖励函数
- 到达目标检测

**奖励函数设计**：
```python
class PathFollowingTask(Task):
    def compute_reward(self, state, action, next_state):
        """
        多目标奖励函数
        
        R = w1*R_progress + w2*R_tracking + w3*R_smoothness + w4*R_goal
        """
        # 1. 进度奖励（鼓励前进）
        progress = self._compute_progress(next_state)
        R_progress = progress * 1.0
        
        # 2. 跟踪精度奖励（惩罚偏离路径）
        cte = self._compute_cross_track_error(next_state)
        R_tracking = -cte**2 * 0.1
        
        # 3. 平滑性奖励（惩罚大幅度动作）
        action_change = np.linalg.norm(action - self.last_action)
        R_smoothness = -action_change * 0.01
        
        # 4. 目标奖励（到达终点）
        if self._reached_goal(next_state):
            R_goal = 100.0
        else:
            R_goal = 0.0
        
        total_reward = R_progress + R_tracking + R_smoothness + R_goal
        
        return total_reward
    
    def is_terminated(self, state):
        """成功完成条件"""
        return self._reached_goal(state)
    
    def is_truncated(self, state):
        """失败条件"""
        # 偏离路径太远
        cte = self._compute_cross_track_error(state)
        if cte > self.max_cross_track_error:
            return True
        
        # 碰撞障碍物或海底
        if self._check_collision(state):
            return True
        
        return False
```

**奖励函数权重调优**：
- 使用实验和超参数搜索
- 平衡不同目标的重要性
- 避免奖励函数过于复杂

#### 2. ObstacleAvoidanceTask
**文件**：`envs/tasks/obstacle_avoidance.py`

**职责**：
- 避障任务逻辑
- 碰撞惩罚
- 安全距离奖励

**奖励函数**：
```python
class ObstacleAvoidanceTask(Task):
    def compute_reward(self, state, action, next_state):
        """
        避障奖励函数
        
        R = R_progress + R_safety + R_collision
        """
        # 1. 进度奖励
        R_progress = self._compute_progress(next_state) * 1.0
        
        # 2. 安全距离奖励
        min_obstacle_distance = self._min_obstacle_distance(next_state)
        
        if min_obstacle_distance < self.danger_zone:
            # 危险区域：强惩罚
            R_safety = -(self.danger_zone - min_obstacle_distance)**2
        else:
            # 安全区域：小奖励
            R_safety = 0.1
        
        # 3. 碰撞惩罚
        if self._check_collision(next_state):
            R_collision = -100.0  # 大惩罚
        else:
            R_collision = 0.0
        
        return R_progress + R_safety + R_collision
```

**避障策略**：
- 惩罚接近障碍物
- 碰撞立即终止 Episode
- 鼓励保持安全距离

#### 3. EnergyEfficiencyTask
**文件**：`envs/tasks/energy_efficiency.py`

**职责**：
- 能效优化任务
- 惩罚高能耗
- 奖励高效完成

**奖励函数**：
```python
class EnergyEfficiencyTask(Task):
    def compute_reward(self, state, action, next_state):
        """
        能效奖励函数
        
        R = R_progress + R_energy + R_goal
        """
        # 1. 进度奖励
        R_progress = self._compute_progress(next_state) * 1.0
        
        # 2. 能耗惩罚
        power = self.vehicle.power_consumption
        R_energy = -power * 0.01  # 惩罚高功率
        
        # 3. 目标奖励（考虑能效）
        if self._reached_goal(next_state):
            # 奖励 = 基础奖励 / (总能耗 + 1)
            total_energy = self.episode_energy
            R_goal = 100.0 / (total_energy / 1000.0 + 1)
        else:
            R_goal = 0.0
        
        return R_progress + R_energy + R_goal
```

**能效优化考虑**：
- 平滑的控制减少能耗
- 最优速度（不是越快越好）
- 路径长度vs能耗的权衡

---

## 使用指南

### 1. 基本使用

```python
import gymnasium as gym
import gym_ocean

# 创建环境
env = gym.make('gym_ocean/OceanNavigation-v0', scenario='beginner')

# 重置环境
obs, info = env.reset()

# 运行 Episode
for step in range(1000):
    # 智能体选择动作
    action = env.action_space.sample()  # 随机策略
    
    # 执行动作
    obs, reward, terminated, truncated, info = env.step(action)
    
    # 检查是否结束
    if terminated or truncated:
        print(f"Episode 结束于步骤 {step}")
        break

env.close()
```

### 2. 自定义任务

```python
from gym_ocean.core.task import Task

class MyCustomTask(Task):
    """自定义任务示例"""
    
    def reset(self, **kwargs):
        """初始化任务状态"""
        self.total_reward = 0.0
        return {}
    
    def compute_reward(self, state, action, next_state):
        """自定义奖励逻辑"""
        # 示例：简单的目标到达任务
        goal = np.array([100, 100, -50])
        distance_to_goal = np.linalg.norm(next_state[:3] - goal)
        
        reward = -distance_to_goal * 0.1  # 惩罚距离
        
        if distance_to_goal < 5.0:
            reward += 100.0  # 到达奖励
        
        return reward
    
    def is_terminated(self, state):
        """成功条件"""
        goal = np.array([100, 100, -50])
        distance = np.linalg.norm(state[:3] - goal)
        return distance < 5.0
    
    def is_truncated(self, state):
        """失败条件"""
        # 超出边界
        if np.any(np.abs(state[:3]) > 200):
            return True
        return False

# 使用自定义任务
from gym_ocean.envs import OceanNavigationEnv
from gym_ocean.config import get_default_config

config = get_default_config()
env = OceanNavigationEnv(config, task=MyCustomTask())
```

### 3. 自定义车辆

```python
from gym_ocean.core.vehicle import Vehicle

class MyROV(Vehicle):
    """自定义 ROV 实现"""
    
    def __init__(self, config):
        self.config = config
        self._state = np.zeros(12)
        # 初始化 ROV 特定的组件
    
    def step(self, action, dt):
        """更新 ROV 状态"""
        # ROV 特定的动力学
        # ...
        return self._state
    
    def reset(self, initial_state=None):
        """重置 ROV"""
        if initial_state is not None:
            self._state = initial_state
        else:
            self._state = np.zeros(12)
        return self._state
    
    @property
    def position(self):
        return self._state[:3]
    
    @property
    def velocity(self):
        return self._state[6:9]
    
    @property
    def orientation(self):
        return self._state[3:6]

# 使用自定义车辆
env = OceanNavigationEnv(config, vehicle=MyROV(config))
```

### 4. 配置和场景

```python
from gym_ocean.config import get_default_config
from gym_ocean.envs.scenarios import create_scenario

# 获取默认配置
config = get_default_config()

# 修改配置
config.max_steps = 2000
config.time_step = 0.05

# 使用预设场景
env = gym.make(
    'gym_ocean/OceanNavigation-v0',
    scenario='expert',  # 使用专家级场景
    config=config
)

# 或创建自定义场景
scenario = create_scenario('custom', config)
env = OceanNavigationEnv(config, scenario=scenario)
```

---

## 扩展指南

### 添加新的积分器

```python
from gym_ocean.simulation.integrators import Integrator

class MyIntegrator(Integrator):
    def step(self, state, derivative_func, dt):
        """实现自定义积分方法"""
        # 示例：修改的 Euler 方法
        k1 = derivative_func(state)
        k2 = derivative_func(state + 0.5*dt*k1)
        return state + dt * k2

# 注册积分器
from gym_ocean.simulation import physics_engine
physics_engine.register_integrator('my_integrator', MyIntegrator)
```

### 添加新的传感器

```python
from gym_ocean.envs.components.sensor_system import Sensor

class DVLSensor(Sensor):
    """多普勒测速仪（DVL）传感器"""
    
    def __init__(self, noise_std=0.01):
        self.noise_std = noise_std
    
    def measure(self, vehicle):
        """
        测量底向速度
        
        Returns:
            velocity_bottom: [vx, vy, vz] 相对海底的速度
        """
        # 真实速度
        true_velocity = vehicle.velocity
        
        # 添加噪声
        noise = np.random.normal(0, self.noise_std, 3)
        measured_velocity = true_velocity + noise
        
        return measured_velocity

# 在环境中使用
env.sensor_system.add_sensor('dvl', DVLSensor())
```

---

## 测试策略

### 单元测试示例

```python
import pytest
from gym_ocean.vehicles.auv import AUV, AUVConfig

def test_auv_initialization():
    """测试 AUV 初始化"""
    config = AUVConfig()
    auv = AUV(config)
    
    assert auv.position.shape == (3,)
    assert auv.velocity.shape == (3,)
    assert auv.orientation.shape == (3,)

def test_auv_step():
    """测试 AUV 步进"""
    config = AUVConfig(step_size=0.1)
    auv = AUV(config)
    
    initial_position = auv.position.copy()
    action = np.array([0.5, 0.0, 0.0])
    
    auv.step(action, dt=0.1)
    
    # 验证位置改变
    assert not np.allclose(auv.position, initial_position)

def test_auv_actuator_saturation():
    """测试执行器饱和限制"""
    config = AUVConfig()
    auv = AUV(config)
    
    # 超出范围的命令
    action = np.array([2.0, 5.0, -3.0])
    forces, moments = auv.actuators.compute_forces(action)
    
    # 验证饱和
    assert np.all(np.abs(forces) <= config.max_thrust)
```

### 集成测试示例

```python
def test_complete_episode():
    """测试完整的 Episode"""
    env = gym.make('gym_ocean/OceanNavigation-v0', scenario='beginner')
    
    obs, info = env.reset()
    total_reward = 0
    steps = 0
    
    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        total_reward += reward
        steps += 1
        
        if terminated or truncated:
            break
    
    env.close()
    
    # 验证 Episode 完成
    assert steps > 0
    assert isinstance(total_reward, float)
```

---

## 性能优化建议

### 1. 选择合适的积分器
- **快速训练**: 使用 `euler`
- **平衡**: 使用 `rk4`（推荐）
- **高精度**: 使用 `rk45`

### 2. 调整时间步长
```python
# 较大的时间步长 → 更快但精度降低
config.time_step = 0.2  # 快速训练

# 较小的时间步长 → 更精确但更慢
config.time_step = 0.01  # 高保真仿真
```

### 3. 使用简化的环境模型
```python
# 训练阶段：使用 SimpleCurrent
env = gym.make(
    'gym_ocean/OceanNavigation-v0',
    current_model='simple'
)

# 评估阶段：使用 JONSWAPCurrent
env = gym.make(
    'gym_ocean/OceanNavigation-v0',
    current_model='jonswap'
)
```

### 4. 批量仿真（计划中）
```python
# 未来功能：并行运行多个环境
from gym_ocean.utils import VectorizedEnv

envs = VectorizedEnv(num_envs=8, env_id='gym_ocean/OceanNavigation-v0')
```

---

## 未来增强计划

### Phase 2: 代码质量
- [ ] 完整的类型注解（Type Hints）
- [ ] 详细的 Docstrings（Google风格）
- [ ] Pylint/Flake8 代码检查
- [ ] 日志系统（使用 `logging`）

### Phase 3-4: 性能和测试
- [ ] 性能分析和优化
- [ ] GPU 加速（使用 JAX）
- [ ] 批量仿真支持
- [ ] 扩展测试覆盖（>90%）
- [ ] 基准测试框架

### Phase 5-6: 功能扩展
- [ ] 多车辆协同任务
- [ ] 更多传感器（DVL, IMU, Camera）
- [ ] Curriculum Learning
- [ ] HoloOcean 集成
- [ ] 真实数据回放

### Phase 7-8: 文档和社区
- [ ] Sphinx API 文档
- [ ] 教程和示例
- [ ] PyPI 发布
- [ ] CI/CD 设置
- [ ] 社区建设

---

## 贡献指南

### 代码风格
- 遵循 PEP 8
- 使用有意义的变量名
- 添加必要的注释
- 每个函数都应有 docstring

### 提交代码
1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交更改 (`git commit -m 'Add amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 开启 Pull Request

### 添加测试
- 所有新功能都应有单元测试
- 集成测试覆盖关键路径
- 确保所有测试通过才提交

### 更新文档
- 更新相关的 Markdown 文档
- 添加代码示例
- 更新 CHANGELOG

---

## 常见问题 (FAQ)

### Q1: 如何选择合适的场景？
**A**: 根据训练阶段选择：
- 初学习：`beginner` 或 `horizontal`
- 中级：`intermediate` 或 `proficient`
- 高级：`advanced` 或 `expert`
- 特定任务：`energy_efficient` 或 `moving_linear`

### Q2: 如何调试环境？
**A**: 使用渲染和日志：
```python
env = gym.make('gym_ocean/OceanNavigation-v0', render_mode='human')
env.reset()

for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()
    
    print(f"Position: {info['position']}")
    print(f"Reward: {reward}")
```

### Q3: 如何提高训练速度？
**A**: 
- 使用更大的时间步长
- 选择 `euler` 积分器
- 减少最大步数
- 使用 `SimpleCurrent` 而非 `JONSWAPCurrent`

### Q4: 如何保存和加载环境配置？
**A**:
```python
import pickle

# 保存配置
config = get_default_config()
with open('config.pkl', 'wb') as f:
    pickle.dump(config, f)

# 加载配置
with open('config.pkl', 'rb') as f:
    loaded_config = pickle.load(f)
    
env = gym.make('gym_ocean/OceanNavigation-v0', config=loaded_config)
```

---

## 参考文献

1. **AUV 动力学**:
   - Fossen, T.I. (2011). *Handbook of Marine Craft Hydrodynamics and Motion Control*
   
2. **强化学习**:
   - Sutton & Barto (2018). *Reinforcement Learning: An Introduction*
   
3. **JONSWAP 谱**:
   - Hasselmann et al. (1973). *Measurements of wind-wave growth and swell decay during the Joint North Sea Wave Project (JONSWAP)*

4. **路径跟踪**:
   - Breivik & Fossen (2009). *Guidance Laws for Autonomous Underwater Vehicles*

---

## 版本历史

- **v0.1.0** (2024-10): 初始发布
  - 完整的架构重构
  - 71个测试用例
  - 10个核心文档
  - 生产就绪

---

**最后更新**: 2024年10月  
**作者**: Wang Zihao  
**许可证**: MIT
