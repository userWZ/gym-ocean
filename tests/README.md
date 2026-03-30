# Gym-Ocean Test Suite

基于新架构的完整测试系统。

## 📁 目录结构

```
tests/
├── conftest.py              # Pytest配置和共享fixtures
├── unit/                    # 单元测试
│   ├── components/          # 提供各类基础计算组件的测试 (PathFollower, Controller等)
│   ├── config/              # 配置模块解析与覆盖相关测试
│   ├── environment/         # 底层环境生成测试 (洋流、海底地形等)
│   ├── envs/                # Gymnasium 任务环境接口及奖励函数封装测试
│   ├── system/              # 仿真引擎级别与外壳封装测试
│   ├── utils/               # 各类通用工具测试
│   ├── vehicles/            # AUV 各类型载具动力学与运动学模型测试
│   └── visualization/       # 可视化渲染逻辑测试
└── integration/             # 集成测试
    ├── test_auv_integration.py
    ├── test_complete_simulation.py
    └── test_remus100_env.py
```

## 🚀 运行测试

### 运行所有测试
```bash
cd /Users/wangzihao/Projects/gym_ocean
pytest tests/
```

### 运行单元测试
```bash
pytest tests/unit/
```

### 运行集成测试
```bash
pytest tests/integration/
```

### 运行特定文件
```bash
pytest tests/unit/vehicles/test_auv.py
pytest tests/unit/components/test_navigation.py
```

### 运行特定测试类
```bash
pytest tests/unit/vehicles/test_auv.py::TestAUVConfig
pytest tests/unit/vehicles/test_auv.py::TestAUVIntegration
```

### 运行特定测试
```bash
pytest tests/unit/vehicles/test_auv.py::TestAUVConfig::test_default_config
```

### 使用标记过滤
```bash
# 只运行单元测试
pytest -m unit

# 只运行集成测试
pytest -m integration

# 跳过慢速测试
pytest -m "not slow"
```

### 显示详细输出
```bash
pytest -v tests/
pytest -vv tests/  # 更详细
pytest -s tests/   # 显示print输出
```

## 📊 测试覆盖

### 当前测试覆盖

#### 单元测试
- ✅ AUV配置（AUVConfig）
- ✅ AUV运动学（AUVKinematics）
- ✅ AUV动力学（AUVDynamics）
- ✅ AUV执行器（AUVActuators）
- ✅ AUV集成（完整AUV）
- ✅ 路径跟踪器（PathFollower）
- ✅ 航点管理器（WaypointManager）
- ✅ 数值积分器（Integrators）
- ✅ Episode管理器（EpisodeManager）
- ✅ 物理引擎（PhysicsEngine）
- ✅ 所有三种任务类型（Tasks）

#### 集成测试
- ✅ AUV与物理引擎集成
- ✅ AUV与Episode管理器集成
- ✅ 导航组件集成
- ✅ 任务与AUV集成
- ✅ 完整仿真循环

### 测试统计
- **单元测试**: ~40个测试用例
- **集成测试**: ~10个测试用例
- **总计**: ~50个测试用例

## 🔧 Fixtures说明

### 配置Fixtures
- `basic_config` - 基本环境配置
- `auv_config` - AUV配置
- `task_config` - 任务配置

### 组件Fixtures
- `auv_instance` - 已初始化的AUV实例
- `path_follower` - 路径跟踪器
- `waypoint_manager` - 航点管理器（5个航点）
- `episode_manager` - Episode管理器
- `physics_engine` - 物理引擎

### 任务Fixtures
- `path_following_task` - 路径跟踪任务
- `obstacle_avoidance_task` - 避障任务
- `energy_efficiency_task` - 能效任务

### 测试数据Fixtures
- `sample_state` - 示例状态向量
- `sample_action` - 示例动作向量
- `sample_waypoints` - 示例航点

## ✅ 测试覆盖的功能

### AUV组件
- [x] 配置创建和验证
- [x] 运动学转换
- [x] 动力学计算
- [x] 执行器控制
- [x] 能量追踪
- [x] 完整AUV步进

### 导航组件
- [x] 路径跟踪误差计算
- [x] 航点到达检测
- [x] 目标距离计算
- [x] 进度追踪

### 仿真组件
- [x] 数值积分器精度
- [x] Episode生命周期
- [x] 历史记录管理
- [x] 截断条件
- [x] 碰撞检测

### 任务系统
- [x] 任务初始化和重置
- [x] 奖励计算逻辑
- [x] 终止条件
- [x] 截断条件
- [x] 任务信息收集

### 集成
- [x] 组件间协作
- [x] 完整仿真循环
- [x] 多任务兼容性

## 📋 待添加的测试

### 高优先级
- [ ] 环境类测试（OceanNavigationEnv）
- [ ] 场景系统测试
- [ ] 传感器系统测试
- [ ] 约束评估器测试

### 中优先级
- [ ] 性能基准测试
- [ ] 边界条件测试
- [ ] 错误处理测试
- [ ] 配置验证测试

### 低优先级
- [ ] 可视化测试
- [ ] 序列化测试
- [ ] 并行测试

## 🐛 测试最佳实践

### 1. 使用Fixtures
```python
def test_something(auv_instance):
    # auv_instance自动创建和清理
    assert auv_instance is not None
```

### 2. 使用标记
```python
@pytest.mark.unit
def test_unit():
    pass

@pytest.mark.integration
@pytest.mark.slow
def test_integration():
    pass
```

### 3. 参数化测试
```python
@pytest.mark.parametrize("value,expected", [
    (0.5, True),
    (1.5, False),
])
def test_with_params(value, expected):
    result = check(value)
    assert result == expected
```

### 4. 测试异常
```python
def test_invalid_input():
    with pytest.raises(ValueError):
        invalid_function()
```

## 📊 运行测试报告

### 基本报告
```bash
pytest tests/ -v
```

### 生成HTML覆盖率报告
```bash
pytest tests/ --cov=. --cov-report=html
# 报告生成在 htmlcov/index.html
```

### 生成JUnit XML报告
```bash
pytest tests/ --junitxml=test-results.xml
```

## 🔍 调试测试

### 进入调试器
```bash
pytest tests/ --pdb  # 失败时进入pdb
pytest tests/ -x --pdb  # 第一个失败时停止并调试
```

### 显示print输出
```bash
pytest tests/ -s
```

### 只运行失败的测试
```bash
pytest tests/ --lf  # last failed
pytest tests/ --ff  # failed first
```

## 💡 添加新测试

### 模板

```python
import pytest
import numpy as np


class TestYourComponent:
    """Test your component."""
    
    def test_initialization(self):
        """Test initialization."""
        from your_module import YourClass
        
        obj = YourClass()
        assert obj is not None
    
    def test_functionality(self):
        """Test main functionality."""
        # Your test code
        pass


@pytest.mark.integration
class TestYourIntegration:
    """Test integration."""
    
    def test_with_other_component(self, some_fixture):
        """Test interaction with other components."""
        # Your integration test
        pass
```

## 🎯 测试目标

### Phase 1目标（当前）
- [x] 核心组件单元测试（50+ 用例）
- [x] 基本集成测试（10+ 用例）
- [ ] 测试覆盖率 > 70%

### Phase 2目标（下周）
- [ ] 环境完整测试
- [ ] 场景系统测试
- [ ] 测试覆盖率 > 80%

### Phase 3目标（2-3周）
- [ ] 性能回归测试
- [ ] 边界条件测试
- [ ] 测试覆盖率 > 85%

## 🚀 快速开始

```bash
# 安装pytest
pip install pytest pytest-cov

# 运行所有测试
cd /Users/wangzihao/Projects/gym_ocean
pytest tests/ -v

# 运行并查看覆盖率
pytest tests/ --cov=. --cov-report=term-missing

# 运行特定类别
pytest -m unit  # 只单元测试
pytest -m integration  # 只集成测试
```

## 📞 获取帮助

- **Pytest文档**: https://docs.pytest.org/
- **本项目测试高级指南**: 见 `documents/guides/testing_guide.md`
- **Fixtures说明**: 见 `tests/conftest.py`
- **示例**: 见 `tests/unit/` 目录下的各个分块模块

---

**状态**: 新测试系统创建完成  
**覆盖**: ~50个测试用例  
**下一步**: 运行测试并扩展覆盖

