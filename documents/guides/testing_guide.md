---
title: 测试规范与指南
version: 1.0.0
created: 2026-03-07
updated: 2026-03-07
status: published
---

# Gym-Ocean 测试规范与指南

本指南定义了 `gym_ocean` 项目的自动化测试结构、编写规范和运行指引，确保核心环境的长期稳定性和质量。

## 1. 测试目录结构

为了维护良好的代码组织，原本存放在 `tests/unit/` 下的零散测试文件已被按照功能模块和目录结构重新梳理。所有的测试应该严格对应其测试的业务领域进行分类：

```text
tests/
├── conftest.py                # 跨整个测试模块共享的 pytest fixtures (如 AUV 实例等)
├── integration/               # 端到端和功能联调级别的测试
│   ├── test_auv_integration.py
│   ├── test_complete_simulation.py
│   ├── test_remus100_env.py
│   ├── test_residual_rl.py    # 强化学习算法包装的集成测试
│   ├── test_rendering.py      # 可视化和渲染测试
│   └── ...
└── unit/                      # 单个模块的最小功能单元测试
    ├── components/            # 测试环境内子组件 (导航, 生成器)
    │   ├── test_navigation.py
    │   ├── test_generators.py
    │   └── test_trajectory_tracker.py
    ├── config/                # 测试配置解析与覆写逻辑
    │   └── test_config.py
    ├── environment/           # 测试地形、洋流与障碍物物理场仿真
    │   ├── test_ocean.py
    │   ├── test_ocean_environment.py
    │   └── test_gaussian_ou.py
    ├── envs/                  # 测试 Gymnasium 接口封装与任务实现
    │   ├── test_task_envs.py
    │   ├── test_task_envs_extended.py
    │   ├── test_rewards.py
    │   └── test_ocean_current_coupling.py
    ├── system/                # 测试系统级的模拟推进器
    │   └── test_simulation.py
    ├── utils/                 # 测试工具类 (控制器, 分析器)
    │   └── test_utils.py
    ├── vehicles/              # 测试 AUV 物理动理学载具模型
    │   ├── test_remus100.py
    │   ├── test_ntnu_vehicle.py
    │   └── test_vehicle_factory.py
    └── visualization/         # 独立的可视化单元测试
```

---

## 2. 编写测试指引

### 2.1 命名规范
- **文件命名**: 单元测试需以 `test_` 开头 (如 `test_rewards.py`)，应当与被测试的原文件名或功能紧密相关。
- **类和函数命名**:
  - 测试类: 以 `Test` 开头，如 `TestOceanEnvironment`。
  - 测试函数: 以 `test_` 开头，并清晰表述目的，如 `test_calm_preset_has_no_currents`。

### 2.2 Fixtures 共享
如果存在多个文件依赖相同的构建逻辑（例如初始化一个带随机种子的海洋环境或 AUV 对象），强烈建议把逻辑抽象为 `fixture` 并放入 `tests/conftest.py`。
避免在每个文件中手动调用 `setUp` 等过程。

### 2.3 验证随机性与确定性
在对涉及随机洋流或者高斯噪声生成的测试时，**必须**显式传入 `seed` 固定随机种子，通过验证特定种子的预测输出来确保可复现性：
```python
def test_random_eddy_generation():
    eddy_field = EddyField(seed=42)
    # 断言应该始终可复现
    assert eddy_field._eddies is not None
```

---

## 3. 测试分类与标记

本仓库使用 `pytest.mark` 特性来分类和隔离不同的测试。推荐使用以下标记：
- `@pytest.mark.unit`: 纯逻辑测试，运行速度极快。
- `@pytest.mark.integration`: 多模块联调，时间较长。
- `@pytest.mark.slow`: 明确消耗时间和资源的测试。

**在编写测试时，尽量带上对应的标记器。**

## 4. 运行与验证

在开发和提交 PR 前，开发者需要确保所有模块均能通过健康检查。

- **运行全部测试**: 
  ```bash
  pytest
  ```
- **运行指定模块的单元测试**:
  ```bash
  pytest tests/unit/vehicles/
  ```
- **运行并展示覆盖率**:
  ```bash
  pytest --cov=gym_ocean --cov-report=term-missing
  ```
- **跳过慢速测试**:
  ```bash
  pytest -m "not slow"
  ```

> 请注意，本项目的测试完全不再考虑废弃组建（legacy代码和向后兼容层）。所有新发现的 `Component API` 测试必须符合 v0.4.0 及之后的架构标准。
