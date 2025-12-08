<!-- DEPRECATED: Based on legacy gym_auv-style registration structure; current environment registration lives under gym_ocean/envs. -->
# Gymnasium环境注册完整指南

## 概述

本文档详细说明如何将gym-auv改造为标准的可注册Gymnasium环境库，确保用户可以通过 `gym.make('AUV-PathColav3D-v0')` 的方式创建环境。

## 1. 核心原理：Gymnasium环境注册机制

### 1.1 环境注册流程

```python
import gymnasium as gym

# 1. 导入包时自动注册环境
import gym_auv

# 2. 通过标准接口创建环境
env = gym.make('AUV-PathColav3D-v0')
```

### 1.2 注册机制的关键组件

1. **环境ID (env_id)**: 唯一标识符，格式为 `EnvName-v0`
2. **Entry Point**: 环境类的导入路径
3. **自动注册**: 包导入时触发注册
4. **标准接口**: 继承 `gymnasium.Env`

## 2. 标准包结构设计

### 2.1 目标包结构

```
gym_auv/
├── __init__.py                 # 主包初始化 + 环境注册
├── envs/
│   ├── __init__.py            # 环境模块导出
│   ├── pathcolav3d.py         # 主环境类
│   ├── scenarios.py           # 场景管理
│   └── registration.py        # 环境注册逻辑
├── objects/                   # 仿真对象
├── utils/                     # 工具模块
└── config/                    # 配置管理
```

## 3. 核心实现文件

### 3.1 主包初始化文件

**gym_auv/__init__.py**:
```python
"""
Gym-AUV: Autonomous Underwater Vehicle Environment for Gymnasium

This package provides AUV simulation environments that can be created using:
    import gym_auv
    env = gym.make('AUV-PathColav3D-v0')
"""

# 版本信息
__version__ = "1.0.0"
__author__ = "Your Name"

# 导入核心组件
from gym_auv.envs import PathColav3d

# 自动注册所有环境（关键步骤！）
from gym_auv.envs.registration import register_all_envs
register_all_envs()

# 提供便捷的环境列表查询
from gym_auv.envs.registration import list_auv_envs

__all__ = [
    'PathColav3d',
    'list_auv_envs',
    '__version__'
]
```

### 3.2 环境注册核心模块

**gym_auv/envs/registration.py**:
```python
"""
Gymnasium环境注册模块
处理所有AUV环境的注册逻辑
"""

from gymnasium.envs.registration import register
from typing import List
import warnings

def register_all_envs():
    """
    注册所有AUV环境到Gymnasium
    这个函数在包导入时自动调用
    """

    # 基础3D路径规划环境
    try:
        register(
            id='AUV-PathColav3D-v0',
            entry_point='gym_auv.envs:PathColav3d',
            kwargs={
                'env_config': _get_default_config(),
                'scenario': 'default'
            },
            max_episode_steps=4000,
            reward_threshold=1000.0,
            nondeterministic=True,
        )
    except Exception as e:
        warnings.warn(f"Failed to register AUV-PathColav3D-v0: {e}")

    # 不同难度级别的环境
    scenarios = {
        'Beginner': 'beginner',
        'Intermediate': 'intermediate',
        'Expert': 'expert',
        'DynamicCurrent': 'dynamic_current'
    }

    for env_name, scenario_name in scenarios.items():
        try:
            register(
                id=f'AUV-{env_name}-v0',
                entry_point='gym_auv.envs:PathColav3d',
                kwargs={
                    'env_config': _get_scenario_config(scenario_name),
                    'scenario': scenario_name
                },
                max_episode_steps=4000,
                nondeterministic=True,
            )
        except Exception as e:
            warnings.warn(f"Failed to register AUV-{env_name}-v0: {e}")

    # 专门的训练和测试环境
    register(
        id='AUV-Training-v0',
        entry_point='gym_auv.envs:PathColav3d',
        kwargs={
            'env_config': _get_training_config(),
            'scenario': 'beginner'
        },
        max_episode_steps=2000,  # 较短的episode用于快速训练
    )

    register(
        id='AUV-Testing-v0',
        entry_point='gym_auv.envs:PathColav3d',
        kwargs={
            'env_config': _get_testing_config(),
            'scenario': 'expert'
        },
        max_episode_steps=6000,  # 较长的episode用于完整测试
    )

def list_auv_envs() -> List[str]:
    """
    返回所有注册的AUV环境ID列表

    Returns:
        List[str]: 环境ID列表
    """
    import gymnasium as gym
    all_envs = list(gym.envs.registry.env_specs.keys())
    auv_envs = [env_id for env_id in all_envs if env_id.startswith('AUV-')]
    return sorted(auv_envs)

def check_env_registration():
    """
    检查环境注册状态
    用于调试和验证
    """
    auv_envs = list_auv_envs()
    print(f"已注册的AUV环境数量: {len(auv_envs)}")
    for env_id in auv_envs:
        print(f"  - {env_id}")
    return auv_envs

def _get_default_config():
    """获取默认环境配置"""
    from gym_auv.config import get_default_config
    return get_default_config()

def _get_scenario_config(scenario: str):
    """获取特定场景配置"""
    from gym_auv.config import get_scenario_config
    return get_scenario_config(scenario)

def _get_training_config():
    """获取训练专用配置"""
    from gym_auv.config import get_training_config
    return get_training_config()

def _get_testing_config():
    """获取测试专用配置"""
    from gym_auv.config import get_testing_config
    return get_testing_config()
```

### 3.3 环境模块导出

**gym_auv/envs/__init__.py**:
```python
"""
Gym-AUV 环境模块

导出所有可用的环境类
"""

from gym_auv.envs.pathcolav3d import PathColav3d

# 确保环境类符合Gymnasium标准
__all__ = ['PathColav3d']

# 可选：提供环境创建的便捷函数
def make_auv_env(env_id: str, **kwargs):
    """
    创建AUV环境的便捷函数

    Args:
        env_id: 环境ID (例如: 'AUV-PathColav3D-v0')
        **kwargs: 传递给gym.make的额外参数

    Returns:
        gym.Env: 创建的环境实例
    """
    import gymnasium as gym
    return gym.make(env_id, **kwargs)
```

### 3.4 标准化环境类

**gym_auv/envs/pathcolav3d.py** (关键修改):
```python
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional

class PathColav3d(gym.Env):
    """
    3D AUV路径跟踪与避障环境

    符合Gymnasium标准的环境实现
    """

    # Gymnasium环境元数据（必需）
    metadata = {
        'render_modes': ['human', 'rgb_array', 'ansi'],
        'render_fps': 30,
    }

    def __init__(self, env_config: Dict[str, Any], scenario: str = "default"):
        """
        初始化环境

        Args:
            env_config: 环境配置字典
            scenario: 场景名称
        """
        super().__init__()

        # 存储配置
        self.env_config = env_config
        self.scenario = scenario

        # 从配置设置属性
        for key, value in env_config.items():
            setattr(self, key, value)

        # 定义动作空间（必须在__init__中定义）
        self.action_space = spaces.Box(
            low=np.array([0, -1, -1], dtype=np.float32),
            high=np.array([1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        # 定义观测空间（必须在__init__中定义）
        obs_dim = self._calculate_obs_dimension()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32
        )

        # 初始化仿真组件
        self._initialize_simulation()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """
        重置环境（符合Gymnasium新标准）

        Args:
            seed: 随机种子
            options: 重置选项

        Returns:
            observation: 初始观测
            info: 信息字典
        """
        # 设置随机种子（Gymnasium标准要求）
        super().reset(seed=seed)

        # 重置仿真状态
        self._reset_simulation(options)

        # 获取初始观测
        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        执行一步仿真（符合Gymnasium新标准）

        Args:
            action: 动作向量

        Returns:
            observation: 新观测
            reward: 奖励值
            terminated: 是否正常结束
            truncated: 是否被截断
            info: 信息字典
        """
        # 执行动作
        self._apply_action(action)

        # 更新仿真状态
        self._update_simulation()

        # 计算奖励
        reward = self._calculate_reward(action)

        # 检查结束条件
        terminated = self._check_terminated()
        truncated = self._check_truncated()

        # 获取观测和信息
        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def render(self, mode: str = 'human'):
        """
        渲染环境

        Args:
            mode: 渲染模式 ('human', 'rgb_array', 'ansi')
        """
        if mode == 'human':
            # 实时可视化
            return self._render_human()
        elif mode == 'rgb_array':
            # 返回RGB数组
            return self._render_rgb_array()
        elif mode == 'ansi':
            # 返回文本描述
            return self._render_ansi()
        else:
            raise ValueError(f"Unsupported render mode: {mode}")

    def close(self):
        """关闭环境并清理资源"""
        if hasattr(self, 'visualizer') and self.visualizer is not None:
            self.visualizer.close()
        super().close()

    # 其他方法保持不变...
```

## 4. 配置管理标准化

### 4.1 配置模块

**gym_auv/config/__init__.py**:
```python
"""
AUV环境配置管理
提供标准化的配置接口
"""

from typing import Dict, Any

def get_default_config() -> Dict[str, Any]:
    """获取默认环境配置"""
    return {
        "step_size": 0.10,
        "max_t_steps": 4000,
        "cruise_speed": 1.5,
        "n_obs_states": 12,
        "n_obs_errors": 2,
        "n_obs_inputs": 0,
        "n_actuators": 3,
        "sensor_span": (140, 140),
        "sensor_suite": (15, 15),
        "sensor_input_size": (15, 15),
        "sensor_frequency": 1,
        "sonar_range": 25,
        "lambda_reward": 0.6,
        "reward_collision": -1000,
        "la_dist": 3,
        "accept_rad": 1,
        "n_waypoints": 7,
        "n_int_obstacles": 1,
        "n_pro_obstacles": 3,
        "n_adv_obstacles": 8,
    }

def get_scenario_config(scenario: str) -> Dict[str, Any]:
    """获取特定场景的配置"""
    base_config = get_default_config()

    if scenario == 'beginner':
        base_config.update({
            "n_int_obstacles": 0,
            "n_pro_obstacles": 1,
            "n_adv_obstacles": 2,
        })
    elif scenario == 'expert':
        base_config.update({
            "n_int_obstacles": 2,
            "n_pro_obstacles": 5,
            "n_adv_obstacles": 10,
        })

    return base_config

def get_training_config() -> Dict[str, Any]:
    """获取训练专用配置"""
    config = get_default_config()
    config.update({
        "max_t_steps": 2000,
        "sensor_input_size": (8, 8),  # 降低计算复杂度
    })
    return config

def get_testing_config() -> Dict[str, Any]:
    """获取测试专用配置"""
    config = get_default_config()
    config.update({
        "max_t_steps": 6000,
        "step_size": 0.05,  # 更高精度
        "sensor_input_size": (20, 20),  # 更高分辨率
    })
    return config
```

## 5. setup.py 专门优化

```python
from setuptools import setup, find_packages

setup(
    name='gym-auv',
    version='1.0.0',
    description='Autonomous Underwater Vehicle Environment for Gymnasium',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',

    author='Your Name',
    author_email='your.email@example.com',
    url='https://github.com/yourusername/gym-auv',

    packages=find_packages(),
    include_package_data=True,

    install_requires=[
        'gymnasium>=0.28.0',
        'numpy>=1.20.0',
        'scipy>=1.7.0',
        'matplotlib>=3.3.0',
    ],

    python_requires='>=3.8',

    # 关键：声明这是一个Gymnasium环境
    entry_points={
        'gymnasium.envs': [
            # 这里不需要显式声明，因为我们在__init__.py中自动注册
        ]
    },

    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Framework :: Gymnasium',  # 重要：标识为Gymnasium环境
    ],

    keywords='reinforcement-learning gymnasium auv robotics simulation',
)
```

## 6. 验证和测试

### 6.1 环境注册验证脚本

**tests/test_environment_registration.py**:
```python
"""
测试环境注册功能
"""

import pytest
import gymnasium as gym
import gym_auv

def test_package_import():
    """测试包能正确导入"""
    assert hasattr(gym_auv, '__version__')

def test_environment_registration():
    """测试环境是否正确注册"""
    # 检查环境是否已注册
    auv_envs = gym_auv.list_auv_envs()
    assert len(auv_envs) > 0
    assert 'AUV-PathColav3D-v0' in auv_envs

def test_environment_creation():
    """测试环境能否正确创建"""
    env = gym.make('AUV-PathColav3D-v0')
    assert env is not None
    assert hasattr(env, 'action_space')
    assert hasattr(env, 'observation_space')

def test_environment_basic_usage():
    """测试环境基本使用流程"""
    env = gym.make('AUV-PathColav3D-v0')

    # 测试reset
    obs, info = env.reset()
    assert obs is not None
    assert isinstance(info, dict)

    # 测试step
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs is not None
    assert isinstance(reward, (int, float))
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

    env.close()

def test_all_registered_environments():
    """测试所有注册的环境都能正常创建"""
    auv_envs = gym_auv.list_auv_envs()

    for env_id in auv_envs:
        env = gym.make(env_id)
        obs, info = env.reset()
        assert obs is not None
        env.close()

if __name__ == "__main__":
    # 手动运行测试
    test_package_import()
    test_environment_registration()
    test_environment_creation()
    test_environment_basic_usage()
    test_all_registered_environments()
    print("✅ 所有环境注册测试通过！")
```

## 7. 使用示例

### 7.1 基本使用

```python
# 安装包
# pip install gym-auv

import gymnasium as gym
import gym_auv

# 查看可用环境
print("可用的AUV环境:")
for env_id in gym_auv.list_auv_envs():
    print(f"  - {env_id}")

# 创建环境
env = gym.make('AUV-PathColav3D-v0')

# 重置环境
observation, info = env.reset()

# 运行仿真
for _ in range(1000):
    action = env.action_space.sample()  # 随机动作
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info = env.reset()

env.close()
```

### 7.2 高级使用

```python
# 使用特定场景
expert_env = gym.make('AUV-Expert-v0')

# 使用训练专用环境
training_env = gym.make('AUV-Training-v0')

# 使用自定义配置
from gym_auv.config import get_default_config
config = get_default_config()
config['max_t_steps'] = 1000
env = gym.make('AUV-PathColav3D-v0', env_config=config)
```

## 8. 发布清单

### 8.1 必需文件
- [x] `gym_auv/__init__.py` - 自动注册环境
- [x] `gym_auv/envs/registration.py` - 注册逻辑
- [x] `gym_auv/envs/pathcolav3d.py` - 标准环境类
- [x] `setup.py` - 包安装配置
- [x] `tests/test_environment_registration.py` - 注册测试

### 8.2 验证步骤
1. 本地安装: `pip install -e .`
2. 测试导入: `import gym_auv`
3. 测试创建: `gym.make('AUV-PathColav3D-v0')`
4. 运行测试: `pytest tests/`
5. 构建包: `python -m build`
6. 发布测试: `twine upload --repository testpypi dist/*`

这样改造后，你的gym-auv就成为了一个标准的、可注册的Gymnasium环境库！

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "Design package structure for pip installation", "status": "completed", "activeForm": "Designing package structure"}, {"content": "Create setup.py and packaging files", "status": "completed", "activeForm": "Creating packaging files"}, {"content": "Document gym environment registration process", "status": "completed", "activeForm": "Documenting gym registration"}, {"content": "Create comprehensive installation guide", "status": "completed", "activeForm": "Creating installation guide"}]
