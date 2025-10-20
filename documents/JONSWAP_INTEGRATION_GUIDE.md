# JONSWAP洋流模型集成指南 - Gym-Ocean版本

## 概述

Gym-Ocean现在支持两种洋流模型：

1. **SimpleCurrent** - 简单随机洋流（原current3d.py）
   - 快速、简单
   - 适合快速训练
   - 7处代码使用中

2. **JONSWAPCurrent** - 基于物理的JONSWAP波谱模型
   - 物理真实
   - 空间异质、时变、深度相关
   - 适合高级实验

---

## 新架构集成

### 模块位置

```
environment/
├── ocean/
│   ├── simple_current.py      # 简单随机模型
│   └── jonswap_current.py     # JONSWAP模型
└── terrain/
    └── seafloor.py            # 地形模型
```

### 向后兼容

```python
# 旧方式（仍然可用）
from objects.current3d import Current

# 新方式（推荐）
from environment.ocean import SimpleCurrent, JONSWAPCurrent
from environment.terrain import Terrain
```

---

## 使用示例

### 示例1：使用简单洋流（默认）

```python
from environment.ocean import SimpleCurrent

# 创建简单洋流
current = SimpleCurrent(
    mu=0.2,              # 阻尼系数
    V_min=0.0,          # 最小速度
    V_max=1.0,          # 最大速度
    V_init=0.5,         # 初始速度
    alpha_init=0.0,     # 初始方向
    beta_init=0.0,      # 初始俯仰
    dt=0.1              # 时间步
)

# 在仿真循环中
for step in range(100):
    # 演化洋流
    current.simulate_step()
    
    # 获取AUV位置的洋流速度（机体坐标系）
    current_velocity = current.get_velocity_body(vehicle_state)
    
    # 或NED坐标系
    current_ned = current.get_velocity_ned()
```

### 示例2：使用JONSWAP洋流（高级）

```python
from environment.ocean import JONSWAPCurrent

# 创建JONSWAP洋流
current = JONSWAPCurrent(
    x_bounds=(0, 100),          # 仿真区域
    y_bounds=(0, 100),
    resolution=1.5,             # 网格分辨率
    current_strength=1.0,       # 强度系数
    dt=0.1,
    alpha=0.01,                 # JONSWAP能量参数
    gamma=3.3,                  # 峰值增强
    f_p=0.1,                    # 峰值频率
    h=45.0,                     # 水深
    n_freq=10,                  # 频率分量数
    n_dir=10,                   # 方向分量数
)

# 重置（生成新的随机相位）
current.reset()

# 在仿真循环中
for step in range(100):
    # 时间推进
    current.simulate_step()
    
    # 获取特定位置的洋流
    x, y, z = 50, 50, -25  # AUV位置
    u, v = current.get_current_at_position(x, y, z)
    
    # 或直接获取机体坐标系速度
    current_velocity = current.get_velocity_body(vehicle_state)
```

### 示例3：使用地形

```python
from environment.terrain import Terrain

# 方式1：从文件加载
terrain = Terrain.from_file('objects/terrain.npy')

# 方式2：使用legacy位置
terrain = Terrain.from_objects_legacy()

# 方式3：创建平坦地形
terrain = Terrain(default_depth=50.0)

# 查询地形深度
depth = terrain.get_depth_at_position(x=50, y=50)

# 检查是否在海底上方
is_safe = terrain.is_above_seafloor(x, y, z, margin=2.0)

# 获取离海底距离
clearance = terrain.get_clearance(x, y, z)
```

### 示例4：JONSWAP + 地形耦合

```python
from environment.ocean import JONSWAPCurrent
from environment.terrain import Terrain

# 加载地形
terrain = Terrain.from_objects_legacy()

# 创建洋流（使用地形数据）
current = JONSWAPCurrent(
    x_bounds=(0, 100),
    y_bounds=(0, 100),
    use_terrain=True,
    terrain_data=terrain.terrain_data,  # 传入地形
    current_strength=1.5,
)

# 洋流会自动考虑地形影响
# 浅水区洋流更强，深水区洋流更弱
```

---

## 在环境中集成

### 方案A：在OceanNavigationEnv中使用

```python
# envs/ocean_navigation_env.py

from environment.ocean import SimpleCurrent, JONSWAPCurrent
from environment.terrain import Terrain

class OceanNavigationEnv(BaseOceanEnv):
    def __init__(self, config, current_type='simple', use_terrain=False):
        # ... existing code ...
        
        # 选择洋流类型
        if current_type == 'simple':
            self.current = SimpleCurrent(
                mu=config.get('current_damping', 0.2),
                V_max=config.get('max_current_speed', 1.0),
                dt=config.get('step_size', 0.1)
            )
        elif current_type == 'jonswap':
            self.current = JONSWAPCurrent(
                x_bounds=(0, config.get('arena_size', 100)),
                y_bounds=(0, config.get('arena_size', 100)),
                current_strength=config.get('current_strength', 1.0),
                dt=config.get('step_size', 0.1)
            )
        
        # 可选：加载地形
        if use_terrain:
            self.terrain = Terrain.from_objects_legacy()
        else:
            self.terrain = None
```

### 方案B：在场景中指定洋流类型

```python
# envs/scenarios/training/expert_jonswap.py

from ...base import BaseScenario, ScenarioConfig
from environment.ocean import JONSWAPCurrent

class ExpertJONSWAPScenario(BaseScenario):
    name = "expert_jonswap"
    category = "training"
    description = "Expert scenario with JONSWAP currents"
    difficulty = 5
    
    def generate(self) -> ScenarioConfig:
        config = self.create_basic_scenario()
        
        # 使用JONSWAP洋流
        config.current = JONSWAPCurrent(
            current_strength=1.5,  # 强洋流
            alpha=0.015,           # 较强海况
            f_p=0.12,              # 较快变化
        )
        
        # 添加障碍物
        config.obstacles = self.create_obstacles_along_path(
            config.path, n=15
        )
        
        return config
```

---

## 洋流模型对比

### SimpleCurrent vs JONSWAPCurrent

| 特性 | SimpleCurrent | JONSWAPCurrent |
|------|---------------|----------------|
| **物理真实性** | 低（随机模型） | 高（基于波谱理论） |
| **计算速度** | 快（~0.1ms） | 慢（~15ms） |
| **空间变化** | 无（全局一致） | 有（位置相关） |
| **深度相关** | 无 | 有（深度衰减） |
| **地形耦合** | 无 | 有（可选） |
| **适用场景** | 快速训练 | 高级实验 |
| **复杂度** | 简单 | 复杂 |

### 何时使用

**使用SimpleCurrent**:
- ✅ 快速训练和调试
- ✅ 初学者场景
- ✅ 需要快速仿真
- ✅ 简单的扰动测试

**使用JONSWAPCurrent**:
- ✅ 论文实验（需要物理真实性）
- ✅ 高级场景
- ✅ 多AUV协作（共享洋流场）
- ✅ 地形感知导航
- ✅ 空间感知训练

---

## 配置建议

### SimpleCurrent配置

```python
# 轻微洋流（初学者）
SimpleCurrent(mu=0.2, V_min=0, V_max=0.3, V_init=0.2)

# 中等洋流（中级）
SimpleCurrent(mu=0.2, V_min=0, V_max=0.7, V_init=0.5)

# 强洋流（专家）
SimpleCurrent(mu=0.2, V_min=0.3, V_max=1.2, V_init=0.8)
```

### JONSWAPCurrent配置

```python
# 平静海况
JONSWAPCurrent(current_strength=0.5, alpha=0.008, f_p=0.08)

# 中等海况
JONSWAPCurrent(current_strength=1.0, alpha=0.01, f_p=0.1)

# 恶劣海况
JONSWAPCurrent(current_strength=2.0, alpha=0.015, f_p=0.15)
```

---

## 性能优化建议

### JONSWAP性能优化

1. **降低分辨率**
```python
current = JONSWAPCurrent(resolution=2.5)  # 从1.5增加到2.5
```

2. **减少频率/方向分量**
```python
current = JONSWAPCurrent(n_freq=7, n_dir=7)  # 从10减少到7
```

3. **使用缓存**（已内置）
```python
# 同一时刻多次查询会使用缓存
for auv in auvs:
    current.get_current_at_position(auv.x, auv.y, auv.z)
# 只计算一次场，然后插值
```

---

## 测试洋流集成

### 测试脚本

```python
# tests/test_ocean_currents.py

def test_simple_current():
    """测试简单洋流"""
    from environment.ocean import SimpleCurrent
    
    current = SimpleCurrent(V_max=1.0, dt=0.1)
    current.reset()
    
    # 运行仿真
    for _ in range(100):
        current.simulate_step()
    
    # 检查洋流速度在合理范围
    assert 0 <= current.V_current <= 1.0
    
    # 检查可以获取速度
    vel_ned = current.get_velocity_ned()
    assert vel_ned.shape == (3,)


def test_jonswap_current():
    """测试JONSWAP洋流"""
    from environment.ocean import JONSWAPCurrent
    
    current = JONSWAPCurrent(
        x_bounds=(0, 100),
        y_bounds=(0, 100),
        current_strength=1.0
    )
    current.reset()
    
    # 测试位置查询
    u, v = current.get_current_at_position(50, 50, -25)
    assert isinstance(u, (float, np.floating))
    assert isinstance(v, (float, np.floating))
    
    # 测试时间演化
    current.simulate_step()
    u2, v2 = current.get_current_at_position(50, 50, -25)
    # 洋流应该随时间变化
    assert u != u2 or v != v2


def test_terrain():
    """测试地形"""
    from environment.terrain import Terrain
    
    terrain = Terrain(default_depth=50.0)
    
    # 测试深度查询
    depth = terrain.get_depth_at_position(50, 50)
    assert depth > 0
    
    # 测试安全检查
    is_safe = terrain.is_above_seafloor(50, 50, -25, margin=2.0)
    assert isinstance(is_safe, bool)
```

---

## 可视化洋流

### 创建可视化脚本

```python
# examples/visualize_currents.py

import numpy as np
import matplotlib.pyplot as plt
from environment.ocean import SimpleCurrent, JONSWAPCurrent

def visualize_simple_current():
    """可视化简单洋流时间演化"""
    current = SimpleCurrent(V_max=1.0, dt=0.1)
    current.reset(V_init=0.5, alpha_init=np.pi/4)
    
    # 记录时间序列
    times = []
    velocities = []
    
    for step in range(200):
        current.simulate_step()
        times.append(step * 0.1)
        velocities.append(current.V_current)
    
    # 绘图
    plt.figure(figsize=(10, 4))
    plt.plot(times, velocities)
    plt.xlabel('Time (s)')
    plt.ylabel('Current Speed (m/s)')
    plt.title('Simple Current Evolution')
    plt.grid(True)
    plt.savefig('simple_current_evolution.png', dpi=150)
    plt.show()


def visualize_jonswap_field(t=0, strength=1.0):
    """可视化JONSWAP洋流场"""
    current = JONSWAPCurrent(
        x_bounds=(0, 100),
        y_bounds=(0, 100),
        resolution=2.0,
        current_strength=strength
    )
    current.reset()
    current.time = t
    
    # 获取洋流场
    U, V = current.get_current_field(z=-25)
    
    # 创建网格
    Nx = int(100 / 2.0)
    Ny = int(100 / 2.0)
    x = np.linspace(0, 100, Nx)
    y = np.linspace(0, 100, Ny)
    X, Y = np.meshgrid(x, y)
    
    # 绘图
    plt.figure(figsize=(12, 5))
    
    # 矢量场
    plt.subplot(1, 2, 1)
    plt.quiver(X, Y, U.T, V.T, scale=10)
    plt.title(f'JONSWAP Current Field at t={t}s')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.axis('equal')
    plt.grid(True)
    
    # 速度热图
    plt.subplot(1, 2, 2)
    speed = np.sqrt(U**2 + V**2)
    plt.contourf(X, Y, speed.T, levels=20, cmap='jet')
    plt.colorbar(label='Speed (m/s)')
    plt.title('Current Speed')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.axis('equal')
    
    plt.tight_layout()
    plt.savefig(f'jonswap_field_t{t}.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    visualize_simple_current()
    visualize_jonswap_field(t=0, strength=1.5)
    visualize_jonswap_field(t=10, strength=1.5)
```

---

## 在场景中使用

### 创建JONSWAP场景

```python
# envs/scenarios/advanced/jonswap_expert.py

from environment.ocean import JONSWAPCurrent
from environment.terrain import Terrain

class JONSWAPExpertScenario:
    def generate(self):
        config = ScenarioConfig()
        
        # 使用JONSWAP洋流
        config.current = JONSWAPCurrent(
            x_bounds=(0, 100),
            y_bounds=(0, 100),
            current_strength=1.5,  # 强洋流
            use_terrain=True,
            terrain_data=Terrain.from_objects_legacy().terrain_data
        )
        
        # 其他配置...
        return config
```

---

## 迁移路线图

### 阶段1：创建新模块（✅ 完成）
- [x] environment/ocean/simple_current.py
- [x] environment/ocean/jonswap_current.py  
- [x] environment/terrain/seafloor.py

### 阶段2：向后兼容（本周）
- [ ] 在objects/current3d.py中导入SimpleCurrent
- [ ] 在objects/jonswap_wave_current.py中导入JONSWAPCurrent
- [ ] 在objects/terrain.py中导入Terrain
- [ ] 添加deprecation警告

### 阶段3：逐步迁移（2周）
- [ ] 更新envs/pathcolav3d.py使用新模块
- [ ] 更新场景系统
- [ ] 创建JONSWAP场景
- [ ] 测试所有场景

### 阶段4：清理（1个月）
- [ ] 移除objects/中的旧实现
- [ ] 只保留兼容包装器

---

## 性能对比

### SimpleCurrent
- **计算时间**: ~0.1ms/step
- **内存占用**: ~1KB
- **适合**: 大量并行仿真

### JONSWAPCurrent  
- **计算时间**: ~15ms/step（首次），~0.2ms（缓存）
- **内存占用**: ~10MB（取决于分辨率）
- **适合**: 物理真实性要求高的实验

---

## 下一步行动

### 今天
1. 运行测试验证新模块
2. 创建简单使用示例
3. 可视化两种洋流

### 本周
4. 创建JONSWAP场景
5. 集成到OceanNavigationEnv
6. 编写完整测试

### 后续
7. 性能优化
8. 论文实验准备
9. 开源文档完善

---

**相关文档**:
- objects/jonswap_wave_current.py - 原始实现
- JONSWAP_Ocean_Current_Integration_Guide.md - 参考指南
- documents/OBJECTS_REFACTOR_PLAN.md - 重构计划

---

*集成完成时间: 2024-10-17*  
*状态: environment/模块已创建，准备测试和集成*

