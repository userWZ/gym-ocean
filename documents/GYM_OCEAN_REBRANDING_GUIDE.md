# Gym-Ocean 项目重命名完整指南

## 概述

将 gym-auv 项目重命名为 gym-ocean，打造更具通用性的海洋环境库。新名称不仅包含AUV环境，还可扩展到各种海洋机器人、海洋探索、海洋生物等相关环境。

## 1. 重命名策略

### 1.1 命名优势
- **通用性强**: ocean 比 auv 覆盖范围更广
- **扩展性好**: 可包含多种海洋相关环境
- **易于理解**: ocean 更直观易懂
- **品牌价值**: 统一的海洋主题品牌

### 1.2 环境命名体系

**新的环境ID规范**:
```
Ocean-{VehicleType}-{TaskType}-v{Version}

示例:
- Ocean-AUV-PathColav3D-v0      # AUV路径规划与避障
- Ocean-ASV-Navigation-v0        # 水面无人艇导航
- Ocean-Glider-Patrol-v0         # 海洋滑翔机巡逻
- Ocean-ROV-Manipulation-v0      # 遥控潜水器操作
```

## 2. 完整的包结构重设计

### 2.1 新包结构

```
gym_ocean/                       # 主包 (gym_auv → gym_ocean)
├── __init__.py                 # 包初始化 + 环境注册
├── envs/                       # 环境模块
│   ├── __init__.py
│   ├── auv/                    # AUV专用环境
│   │   ├── __init__.py
│   │   ├── pathcolav3d.py      # 3D路径规划与避障
│   │   ├── scenarios.py        # AUV场景管理
│   │   └── registration.py     # AUV环境注册
│   ├── asv/                    # 水面无人艇环境 (未来扩展)
│   ├── rov/                    # ROV环境 (未来扩展)
│   ├── glider/                 # 海洋滑翔机环境 (未来扩展)
│   └── common/                 # 通用环境基类
│       ├── __init__.py
│       ├── ocean_base.py       # 海洋环境基类
│       └── registration.py     # 通用注册工具
├── objects/                    # 仿真对象
│   ├── __init__.py
│   ├── vehicles/               # 载具对象
│   │   ├── __init__.py
│   │   ├── auv3d.py           # AUV动力学模型
│   │   └── base_vehicle.py     # 载具基类
│   ├── environment/            # 环境对象
│   │   ├── __init__.py
│   │   ├── current3d.py        # 洋流模型
│   │   ├── obstacle3d.py       # 障碍物模型
│   │   └── seafloor.py         # 海底地形
│   └── navigation/             # 导航对象
│       ├── __init__.py
│       ├── path3d.py          # 路径规划
│       └── waypoints.py        # 航点管理
├── utils/                      # 工具模块
│   ├── __init__.py
│   ├── geomutils.py           # 几何工具
│   ├── controllers.py         # 控制器
│   ├── visualization/         # 可视化工具
│   │   ├── __init__.py
│   │   ├── ocean_viz.py       # 海洋环境可视化
│   │   └── interactive.py     # 交互式可视化
│   └── physics/               # 物理仿真
│       ├── __init__.py
│       ├── hydrodynamics.py   # 流体力学
│       └── sensors.py         # 传感器模型
├── config/                     # 配置管理
│   ├── __init__.py
│   ├── defaults.py            # 默认配置
│   ├── auv_configs.py         # AUV专用配置
│   └── scenarios.py           # 场景配置
└── data/                       # 数据文件
    ├── __init__.py
    ├── bathymetry/            # 海底地形数据
    └── oceanographic/         # 海洋学数据
```

## 3. 核心文件重写

### 3.1 主包初始化

**gym_ocean/__init__.py**:
```python
"""
Gym-Ocean: Comprehensive Ocean Environment Library for Gymnasium

A versatile library providing various ocean-related environments for
reinforcement learning research, including AUVs, ASVs, ROVs, and more.
"""

__version__ = "1.0.0"
__author__ = "Ocean Robotics Research Team"
__description__ = "Ocean Environment Library for Gymnasium"

# 导入核心环境类
from gym_ocean.envs.auv import AUVPathColav3D
from gym_ocean.envs.common import OceanBaseEnv

# 自动注册所有环境
from gym_ocean.envs.common.registration import register_all_ocean_envs
register_all_ocean_envs()

# 便捷函数
from gym_ocean.envs.common.registration import list_ocean_envs, get_env_info

__all__ = [
    '__version__',
    'AUVPathColav3D',
    'OceanBaseEnv',
    'list_ocean_envs',
    'get_env_info',
]

# 包信息
__package_info__ = {
    'name': 'gym-ocean',
    'description': 'Ocean Environment Library for Gymnasium',
    'environments': list_ocean_envs(),
    'categories': ['AUV', 'ASV', 'ROV', 'Glider', 'Submarine'],
    'features': ['3D Navigation', 'Ocean Current', 'Obstacle Avoidance', 'Path Planning'],
}
```

### 3.2 统一环境注册系统

**gym_ocean/envs/common/registration.py**:
```python
"""
Gym-Ocean 统一环境注册系统
"""

from gymnasium.envs.registration import register
from typing import List, Dict, Any
import warnings

# 全局环境注册表
OCEAN_ENVIRONMENTS = {}

def register_all_ocean_envs():
    """注册所有海洋环境"""

    # AUV 环境系列
    _register_auv_environments()

    # 未来可扩展其他载具环境
    # _register_asv_environments()
    # _register_rov_environments()
    # _register_glider_environments()

def _register_auv_environments():
    """注册AUV相关环境"""

    # 基础AUV环境
    auv_envs = {
        'Ocean-AUV-PathColav3D-v0': {
            'entry_point': 'gym_ocean.envs.auv:AUVPathColav3D',
            'kwargs': {
                'config': _get_default_auv_config(),
                'scenario': 'default'
            },
            'max_episode_steps': 4000,
            'reward_threshold': 1000.0,
            'description': 'AUV 3D path following with collision avoidance',
            'category': 'AUV',
            'difficulty': 'Medium',
        },

        'Ocean-AUV-Beginner-v0': {
            'entry_point': 'gym_ocean.envs.auv:AUVPathColav3D',
            'kwargs': {
                'config': _get_beginner_auv_config(),
                'scenario': 'beginner'
            },
            'max_episode_steps': 3000,
            'description': 'Beginner-friendly AUV navigation',
            'category': 'AUV',
            'difficulty': 'Easy',
        },

        'Ocean-AUV-Expert-v0': {
            'entry_point': 'gym_ocean.envs.auv:AUVPathColav3D',
            'kwargs': {
                'config': _get_expert_auv_config(),
                'scenario': 'expert'
            },
            'max_episode_steps': 6000,
            'description': 'Expert-level AUV navigation with complex obstacles',
            'category': 'AUV',
            'difficulty': 'Hard',
        },

        'Ocean-AUV-DynamicCurrent-v0': {
            'entry_point': 'gym_ocean.envs.auv:AUVPathColav3D',
            'kwargs': {
                'config': _get_dynamic_current_config(),
                'scenario': 'dynamic_current'
            },
            'max_episode_steps': 5000,
            'description': 'AUV navigation with dynamic ocean currents',
            'category': 'AUV',
            'difficulty': 'Hard',
        },

        'Ocean-AUV-Training-v0': {
            'entry_point': 'gym_ocean.envs.auv:AUVPathColav3D',
            'kwargs': {
                'config': _get_training_auv_config(),
                'scenario': 'training'
            },
            'max_episode_steps': 2000,
            'description': 'Optimized for training with shorter episodes',
            'category': 'AUV',
            'difficulty': 'Medium',
        }
    }

    # 注册所有AUV环境
    for env_id, env_spec in auv_envs.items():
        try:
            register(
                id=env_id,
                entry_point=env_spec['entry_point'],
                kwargs=env_spec['kwargs'],
                max_episode_steps=env_spec['max_episode_steps'],
                reward_threshold=env_spec.get('reward_threshold'),
                nondeterministic=True,
            )

            # 保存环境信息
            OCEAN_ENVIRONMENTS[env_id] = env_spec

        except Exception as e:
            warnings.warn(f"Failed to register {env_id}: {e}")

def list_ocean_envs() -> List[str]:
    """返回所有已注册的海洋环境"""
    import gymnasium as gym
    all_envs = list(gym.envs.registry.env_specs.keys())
    ocean_envs = [env_id for env_id in all_envs if env_id.startswith('Ocean-')]
    return sorted(ocean_envs)

def get_env_info(env_id: str = None) -> Dict[str, Any]:
    """获取环境信息"""
    if env_id:
        return OCEAN_ENVIRONMENTS.get(env_id, {})
    else:
        return OCEAN_ENVIRONMENTS

def list_envs_by_category(category: str) -> List[str]:
    """按类别列出环境"""
    return [
        env_id for env_id, info in OCEAN_ENVIRONMENTS.items()
        if info.get('category') == category
    ]

def list_envs_by_difficulty(difficulty: str) -> List[str]:
    """按难度列出环境"""
    return [
        env_id for env_id, info in OCEAN_ENVIRONMENTS.items()
        if info.get('difficulty') == difficulty
    ]

# 配置获取函数
def _get_default_auv_config():
    from gym_ocean.config import get_default_auv_config
    return get_default_auv_config()

def _get_beginner_auv_config():
    from gym_ocean.config import get_beginner_auv_config
    return get_beginner_auv_config()

def _get_expert_auv_config():
    from gym_ocean.config import get_expert_auv_config
    return get_expert_auv_config()

def _get_dynamic_current_config():
    from gym_ocean.config import get_dynamic_current_config
    return get_dynamic_current_config()

def _get_training_auv_config():
    from gym_ocean.config import get_training_auv_config
    return get_training_auv_config()
```

### 3.3 海洋环境基类

**gym_ocean/envs/common/ocean_base.py**:
```python
"""
海洋环境基类
为所有海洋载具环境提供通用功能
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Dict, Any, Tuple, Optional
from abc import ABC, abstractmethod

class OceanBaseEnv(gym.Env, ABC):
    """
    海洋环境基类

    提供所有海洋载具环境的通用功能:
    - 海洋环境设置
    - 洋流模拟
    - 通用传感器
    - 标准化接口
    """

    metadata = {
        'render_modes': ['human', 'rgb_array', 'ansi'],
        'render_fps': 30,
    }

    def __init__(self, config: Dict[str, Any], scenario: str = "default"):
        """
        初始化海洋环境基类

        Args:
            config: 环境配置
            scenario: 场景名称
        """
        super().__init__()

        self.config = config
        self.scenario = scenario

        # 海洋环境通用设置
        self.ocean_depth = config.get('ocean_depth', 100)
        self.sea_level = config.get('sea_level', 0)
        self.ocean_bounds = config.get('ocean_bounds', [-200, 200, -200, 200])

        # 时间设置
        self.dt = config.get('step_size', 0.1)
        self.max_episode_steps = config.get('max_t_steps', 4000)
        self.current_step = 0

        # 初始化洋流
        self._initialize_ocean_current()

        # 子类需要实现的属性
        self.action_space = None
        self.observation_space = None

    def _initialize_ocean_current(self):
        """初始化洋流模型"""
        from gym_ocean.objects.environment import Current3D

        current_config = self.config.get('current', {})
        self.ocean_current = Current3D(
            mu=current_config.get('mu', 0.1),
            Vmin=current_config.get('Vmin', 0.1),
            Vmax=current_config.get('Vmax', 0.5),
            Vc_init=current_config.get('Vc_init', 0.3),
            alpha_init=current_config.get('alpha_init', 0),
            beta_init=current_config.get('beta_init', 0),
            t_step=self.dt
        )

    @abstractmethod
    def _get_observation(self) -> np.ndarray:
        """获取观测 - 子类必须实现"""
        pass

    @abstractmethod
    def _apply_action(self, action: np.ndarray):
        """应用动作 - 子类必须实现"""
        pass

    @abstractmethod
    def _calculate_reward(self, action: np.ndarray) -> float:
        """计算奖励 - 子类必须实现"""
        pass

    @abstractmethod
    def _check_terminated(self) -> bool:
        """检查是否结束 - 子类必须实现"""
        pass

    def _check_truncated(self) -> bool:
        """检查是否截断"""
        return self.current_step >= self.max_episode_steps

    def _get_info(self) -> Dict[str, Any]:
        """获取环境信息"""
        return {
            'step': self.current_step,
            'scenario': self.scenario,
            'ocean_current_speed': self.ocean_current.Vc if hasattr(self, 'ocean_current') else 0,
            'ocean_bounds': self.ocean_bounds,
            'ocean_depth': self.ocean_depth,
        }

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """重置环境"""
        super().reset(seed=seed)
        self.current_step = 0

        # 重置洋流
        if hasattr(self, 'ocean_current'):
            self.ocean_current.__init__(
                mu=self.config.get('current', {}).get('mu', 0.1),
                Vmin=self.config.get('current', {}).get('Vmin', 0.1),
                Vmax=self.config.get('current', {}).get('Vmax', 0.5),
                Vc_init=self.config.get('current', {}).get('Vc_init', 0.3),
                alpha_init=self.config.get('current', {}).get('alpha_init', 0),
                beta_init=self.config.get('current', {}).get('beta_init', 0),
                t_step=self.dt
            )

        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """执行一步"""
        self.current_step += 1

        # 更新洋流
        if hasattr(self, 'ocean_current'):
            self.ocean_current.sim()

        # 应用动作
        self._apply_action(action)

        # 计算奖励
        reward = self._calculate_reward(action)

        # 检查结束条件
        terminated = self._check_terminated()
        truncated = self._check_truncated()

        # 获取观测和信息
        observation = self._get_observation()
        info = self._get_info()

        return observation, reward, terminated, truncated, info
```

### 3.4 AUV环境重命名

**gym_ocean/envs/auv/__init__.py**:
```python
"""
AUV (Autonomous Underwater Vehicle) 环境模块
"""

from .pathcolav3d import AUVPathColav3D

__all__ = ['AUVPathColav3D']
```

### 3.5 更新setup.py

```python
from setuptools import setup, find_packages

setup(
    name='gym-ocean',
    version='1.0.0',
    description='Comprehensive Ocean Environment Library for Gymnasium',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',

    author='Ocean Robotics Research Team',
    author_email='your.email@example.com',
    url='https://github.com/yourusername/gym-ocean',

    packages=find_packages(),
    include_package_data=True,

    install_requires=[
        'gymnasium>=0.28.0',
        'numpy>=1.20.0',
        'scipy>=1.7.0',
        'matplotlib>=3.3.0',
        'pyyaml>=5.4.0',
    ],

    extras_require={
        'auv': ['stable-baselines3>=2.0.0'],
        'visualization': ['plotly>=5.0.0', 'seaborn>=0.11.0'],
        'all': ['stable-baselines3>=2.0.0', 'plotly>=5.0.0', 'seaborn>=0.11.0'],
        'dev': ['pytest>=6.0.0', 'black>=22.0.0', 'flake8>=4.0.0'],
    },

    python_requires='>=3.8',

    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'Framework :: Gymnasium',
        'Topic :: Scientific/Engineering :: Oceanography',
    ],

    keywords='reinforcement-learning gymnasium ocean robotics auv asv rov simulation',

    project_urls={
        'Documentation': 'https://gym-ocean.readthedocs.io/',
        'Source': 'https://github.com/yourusername/gym-ocean',
        'Bug Reports': 'https://github.com/yourusername/gym-ocean/issues',
    },
)
```

## 4. 使用示例

### 4.1 基本使用

```python
import gymnasium as gym
import gym_ocean

# 查看所有海洋环境
print("可用的海洋环境:")
for env_id in gym_ocean.list_ocean_envs():
    print(f"  - {env_id}")

# 按类别查看
from gym_ocean.envs.common.registration import list_envs_by_category
auv_envs = list_envs_by_category('AUV')
print(f"AUV环境: {auv_envs}")

# 创建环境
env = gym.make('Ocean-AUV-PathColav3D-v0')
observation, info = env.reset()

# 运行仿真
for _ in range(1000):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        observation, info = env.reset()

env.close()
```

### 4.2 高级使用

```python
# 使用不同难度的环境
beginner_env = gym.make('Ocean-AUV-Beginner-v0')
expert_env = gym.make('Ocean-AUV-Expert-v0')

# 查看环境信息
from gym_ocean.envs.common.registration import get_env_info
info = get_env_info('Ocean-AUV-Expert-v0')
print(f"环境描述: {info['description']}")
print(f"难度等级: {info['difficulty']}")
```

## 5. 迁移步骤

### 5.1 文件重命名计划

```bash
# 1. 重命名主目录
mv gym_auv gym_ocean

# 2. 批量替换文件内容
find . -name "*.py" -exec sed -i 's/gym_auv/gym_ocean/g' {} \;
find . -name "*.py" -exec sed -i 's/AUV-/Ocean-AUV-/g' {} \;
find . -name "*.md" -exec sed -i 's/gym-auv/gym-ocean/g' {} \;

# 3. 更新配置文件
sed -i 's/gym-auv/gym-ocean/g' setup.py
sed -i 's/gym-auv/gym-ocean/g' README.md
```

### 5.2 Git 迁移

```bash
# 创建新分支
git checkout -b feature/rename-to-gym-ocean

# 执行重命名
# ... 文件操作 ...

# 提交更改
git add .
git commit -m "Rename project from gym-auv to gym-ocean

- Rename main package from gym_auv to gym_ocean
- Update environment IDs from AUV- to Ocean-AUV-
- Add extensible structure for other ocean vehicles
- Maintain backward compatibility where possible"
```

## 6. 未来扩展计划

### 6.1 其他载具环境
- **ASV (Autonomous Surface Vehicle)**: 水面无人艇
- **ROV (Remotely Operated Vehicle)**: 遥控潜水器
- **Glider**: 海洋滑翔机
- **Submarine**: 载人/无人潜艇

### 6.2 专门任务环境
- **Ocean-Exploration-v0**: 海洋探索任务
- **Ocean-Patrol-v0**: 海洋巡逻任务
- **Ocean-Rescue-v0**: 海上救援任务
- **Ocean-Research-v0**: 海洋科研任务

这样 gym-ocean 就成为了一个真正通用的海洋环境库！

<function_calls>
<invoke name="TodoWrite">
<parameter name="todos">[{"content": "Update project naming from gym-auv to gym-ocean", "status": "completed", "activeForm": "Updating project naming"}, {"content": "Revise package structure with new naming", "status": "completed", "activeForm": "Revising package structure"}, {"content": "Update environment registration with ocean theme", "status": "completed", "activeForm": "Updating environment registration"}, {"content": "Create gym-ocean branding documentation", "status": "completed", "activeForm": "Creating gym-ocean branding"}]