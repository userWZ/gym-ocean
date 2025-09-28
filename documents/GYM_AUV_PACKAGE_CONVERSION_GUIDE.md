# Gym-AUV 包化改造指南

## 概述

本文档详细说明如何将当前的gym-auv项目改造为一个标准的、可通过pip安装的Python包，使其成为一个独立的Gymnasium环境库。

## 目标

- 创建标准的Python包结构
- 支持 `pip install gym-auv` 安装
- 自动注册Gymnasium环境
- 发布到PyPI仓库
- 提供完整的文档和示例

## 1. 项目重构方案

### 1.1 当前项目结构分析

**现有结构**:
```
gym-auv/
├── gym_auv/           # 核心环境库
├── algorithms/        # 算法实现
├── config/            # 配置模块
├── tests/             # 测试模块
├── scripts/           # 脚本和示例
├── documents/         # 文档
└── setup.py          # 基础安装配置
```

**问题识别**:
1. 包结构需要优化，明确核心库与扩展的边界
2. 依赖管理需要完善
3. 缺少标准的包发布文件
4. 环境注册机制需要改进

### 1.2 目标包结构设计

**建议的新结构**:
```
gym-auv/
├── gym_auv/                    # 核心包
│   ├── __init__.py            # 包初始化和环境注册
│   ├── envs/                  # 环境定义
│   │   ├── __init__.py
│   │   ├── pathcolav3d.py
│   │   └── scenarios.py
│   ├── objects/               # 仿真对象
│   │   ├── __init__.py
│   │   ├── auv3d.py
│   │   ├── current3d.py
│   │   ├── obstacle3d.py
│   │   └── path3d.py
│   ├── utils/                 # 工具模块
│   │   ├── __init__.py
│   │   ├── geomutils.py
│   │   ├── controllers.py
│   │   └── visualization.py
│   └── config/                # 默认配置
│       ├── __init__.py
│       └── defaults.py
├── gym_auv_extensions/         # 扩展包（可选安装）
│   ├── algorithms/            # 算法库
│   ├── benchmarks/            # 基准测试
│   └── advanced_scenarios/    # 高级场景
├── tests/                     # 测试模块
├── examples/                  # 使用示例
├── docs/                      # 文档
├── requirements/              # 分层依赖
│   ├── base.txt              # 核心依赖
│   ├── extras.txt            # 可选依赖
│   └── dev.txt               # 开发依赖
├── setup.py                   # 安装配置
├── setup.cfg                  # 配置文件
├── pyproject.toml            # 现代包配置
├── MANIFEST.in               # 包含文件清单
├── README.md                 # 项目说明
├── LICENSE                   # 许可证
└── CHANGELOG.md              # 变更日志
```

## 2. 核心文件创建

### 2.1 setup.py 升级

```python
#!/usr/bin/env python3
"""
Gym-AUV: Autonomous Underwater Vehicle Reinforcement Learning Environment
"""

import os
from setuptools import setup, find_packages

# 读取README作为长描述
here = os.path.abspath(os.path.dirname(__file__))
with open(os.path.join(here, 'README.md'), encoding='utf-8') as f:
    long_description = f.read()

# 读取版本信息
def get_version():
    version_file = os.path.join(here, 'gym_auv', '_version.py')
    with open(version_file) as f:
        exec(f.read())
    return locals()['__version__']

# 读取requirements
def parse_requirements(filename):
    with open(os.path.join(here, 'requirements', filename)) as f:
        return [line.strip() for line in f if line.strip() and not line.startswith('#')]

setup(
    name='gym-auv',
    version=get_version(),
    description='Autonomous Underwater Vehicle Reinforcement Learning Environment for Gymnasium',
    long_description=long_description,
    long_description_content_type='text/markdown',

    # 项目信息
    author='Your Name',
    author_email='your.email@example.com',
    url='https://github.com/yourusername/gym-auv',
    project_urls={
        'Bug Reports': 'https://github.com/yourusername/gym-auv/issues',
        'Source': 'https://github.com/yourusername/gym-auv',
        'Documentation': 'https://gym-auv.readthedocs.io/',
    },

    # 包信息
    packages=find_packages(include=['gym_auv', 'gym_auv.*']),
    package_data={
        'gym_auv': ['config/*.yaml', 'config/*.json'],
    },
    include_package_data=True,

    # Python版本要求
    python_requires='>=3.8',

    # 依赖管理
    install_requires=parse_requirements('base.txt'),
    extras_require={
        'algorithms': parse_requirements('algorithms.txt'),
        'visualization': parse_requirements('visualization.txt'),
        'dev': parse_requirements('dev.txt'),
        'all': (
            parse_requirements('algorithms.txt') +
            parse_requirements('visualization.txt')
        ),
    },

    # 分类信息
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Science/Research',
        'Topic :: Scientific/Engineering :: Artificial Intelligence',
        'License :: OSI Approved :: MIT License',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
    ],

    # 关键词
    keywords='reinforcement-learning, autonomous-underwater-vehicle, gymnasium, robotics',

    # 入口点
    entry_points={
        'console_scripts': [
            'gym-auv-demo=gym_auv.examples.demo:main',
            'gym-auv-benchmark=gym_auv.benchmarks.run:main',
        ],
    },

    # Gymnasium环境注册
    entry_points={
        'gymnasium.envs': [
            '__root__ = gym_auv:register_envs',
        ]
    },

    # 测试配置
    test_suite='tests',
    tests_require=parse_requirements('dev.txt'),

    # ZIP安全
    zip_safe=False,
)
```

### 2.2 pyproject.toml (现代包配置)

```toml
[build-system]
requires = ["setuptools>=45", "wheel", "setuptools_scm[toml]>=6.2"]
build-backend = "setuptools.build_meta"

[project]
name = "gym-auv"
description = "Autonomous Underwater Vehicle Reinforcement Learning Environment"
readme = "README.md"
requires-python = ">=3.8"
license = {text = "MIT"}
authors = [
    {name = "Your Name", email = "your.email@example.com"},
]
maintainers = [
    {name = "Your Name", email = "your.email@example.com"},
]
keywords = ["reinforcement-learning", "robotics", "gymnasium", "auv"]
classifiers = [
    "Development Status :: 4 - Beta",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
]
dependencies = [
    "gymnasium>=0.28.0",
    "numpy>=1.20.0",
    "scipy>=1.7.0",
    "matplotlib>=3.3.0",
]
dynamic = ["version"]

[project.optional-dependencies]
algorithms = [
    "stable-baselines3>=2.0.0",
    "torch>=1.11.0",
    "tensorboard>=2.8.0",
]
visualization = [
    "plotly>=5.0.0",
    "seaborn>=0.11.0",
    "opencv-python>=4.5.0",
]
dev = [
    "pytest>=6.0.0",
    "pytest-cov>=2.12.0",
    "black>=22.0.0",
    "isort>=5.10.0",
    "flake8>=4.0.0",
    "mypy>=0.950",
    "sphinx>=4.0.0",
    "sphinx-rtd-theme>=1.0.0",
]

[project.urls]
Homepage = "https://github.com/yourusername/gym-auv"
Repository = "https://github.com/yourusername/gym-auv"
Documentation = "https://gym-auv.readthedocs.io"
"Bug Tracker" = "https://github.com/yourusername/gym-auv/issues"

[project.scripts]
gym-auv-demo = "gym_auv.examples.demo:main"

[project.entry-points."gymnasium.envs"]
"__root__" = "gym_auv:register_envs"

[tool.setuptools.packages.find]
include = ["gym_auv*"]
exclude = ["tests*"]

[tool.setuptools.package-data]
gym_auv = ["config/*.yaml", "config/*.json", "assets/*"]

[tool.setuptools_scm]
write_to = "gym_auv/_version.py"
```

### 2.3 requirements 分层管理

**requirements/base.txt**:
```
gymnasium>=0.28.0
numpy>=1.20.0,<2.0.0
scipy>=1.7.0
matplotlib>=3.3.0
pyyaml>=5.4.0
```

**requirements/algorithms.txt**:
```
stable-baselines3>=2.0.0
torch>=1.11.0
tensorboard>=2.8.0
wandb>=0.12.0
```

**requirements/visualization.txt**:
```
plotly>=5.0.0
seaborn>=0.11.0
opencv-python>=4.5.0
pillow>=8.0.0
```

**requirements/dev.txt**:
```
pytest>=6.0.0
pytest-cov>=2.12.0
pytest-mock>=3.6.0
black>=22.0.0
isort>=5.10.0
flake8>=4.0.0
mypy>=0.950
pre-commit>=2.15.0
sphinx>=4.0.0
sphinx-rtd-theme>=1.0.0
nbsphinx>=0.8.0
```

### 2.4 优化的 __init__.py

```python
"""
Gym-AUV: Autonomous Underwater Vehicle Reinforcement Learning Environment

A comprehensive environment library for training and evaluating reinforcement
learning algorithms on autonomous underwater vehicle tasks.
"""

from gym_auv._version import __version__
from gym_auv.envs.registration import register_envs, list_envs

# 自动注册所有环境
register_envs()

# 导出主要组件
from gym_auv.envs import PathColav3d
from gym_auv.config import get_config, list_configs

__all__ = [
    '__version__',
    'PathColav3d',
    'register_envs',
    'list_envs',
    'get_config',
    'list_configs',
]

# 包信息
__author__ = 'Your Name'
__email__ = 'your.email@example.com'
__description__ = 'Autonomous Underwater Vehicle Reinforcement Learning Environment'
```

### 2.5 环境注册模块

**gym_auv/envs/registration.py**:
```python
"""
Environment registration for Gym-AUV
"""

from gymnasium.envs.registration import register
from gym_auv.config import get_config

def register_envs():
    """Register all Gym-AUV environments with Gymnasium"""

    # 基础环境
    register(
        id='AUV-PathColav3D-v0',
        entry_point='gym_auv.envs:PathColav3d',
        kwargs={'config': get_config('default')},
        max_episode_steps=4000,
    )

    # 训练专用环境
    register(
        id='AUV-PathColav3D-Training-v0',
        entry_point='gym_auv.envs:PathColav3d',
        kwargs={'config': get_config('training')},
        max_episode_steps=2000,
    )

    # 测试环境
    register(
        id='AUV-PathColav3D-Testing-v0',
        entry_point='gym_auv.envs:PathColav3d',
        kwargs={'config': get_config('testing')},
        max_episode_steps=6000,
    )

    # 高性能环境
    register(
        id='AUV-PathColav3D-HighPerf-v0',
        entry_point='gym_auv.envs:PathColav3d',
        kwargs={'config': get_config('high_performance')},
        max_episode_steps=8000,
    )

    # 场景专用环境
    scenarios = ['beginner', 'intermediate', 'expert', 'dynamic_current']
    for scenario in scenarios:
        register(
            id=f'AUV-{scenario.title()}-v0',
            entry_point='gym_auv.envs:PathColav3d',
            kwargs={
                'config': get_config('default'),
                'scenario': scenario
            },
            max_episode_steps=4000,
        )

def list_envs():
    """List all registered Gym-AUV environments"""
    import gymnasium as gym
    all_envs = gym.envs.registry.env_specs.keys()
    auv_envs = [env for env in all_envs if env.startswith('AUV-')]
    return sorted(auv_envs)
```

## 3. 配置系统重构

### 3.1 统一配置接口

**gym_auv/config/__init__.py**:
```python
"""
Configuration management for Gym-AUV
"""

from .defaults import DEFAULT_CONFIGS
from .loader import ConfigLoader
from typing import Dict, Any

_config_loader = ConfigLoader(DEFAULT_CONFIGS)

def get_config(name: str = 'default') -> Dict[str, Any]:
    """Get configuration by name"""
    return _config_loader.get(name)

def list_configs() -> List[str]:
    """List available configuration names"""
    return _config_loader.list_configs()

def register_config(name: str, config: Dict[str, Any]):
    """Register a new configuration"""
    _config_loader.register(name, config)

__all__ = ['get_config', 'list_configs', 'register_config']
```

## 4. 包发布流程

### 4.1 版本管理

**gym_auv/_version.py** (由setuptools_scm自动生成):
```python
# This file is auto-generated by setuptools_scm
__version__ = "1.0.0"
```

### 4.2 MANIFEST.in

```
include README.md
include LICENSE
include CHANGELOG.md
include requirements/*.txt
recursive-include gym_auv/config *.yaml *.json
recursive-include gym_auv/assets *
recursive-exclude * __pycache__
recursive-exclude * *.py[co]
```

### 4.3 发布脚本

**scripts/build_and_publish.py**:
```python
#!/usr/bin/env python3
"""
Build and publish script for Gym-AUV
"""

import subprocess
import sys
import os

def run_command(cmd):
    """Run a command and check for errors"""
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        sys.exit(1)
    return result.stdout

def main():
    # 清理构建目录
    run_command("rm -rf build/ dist/ *.egg-info/")

    # 运行测试
    print("Running tests...")
    run_command("python -m pytest tests/ -v")

    # 构建包
    print("Building package...")
    run_command("python -m build")

    # 检查包
    print("Checking package...")
    run_command("twine check dist/*")

    # 上传到TestPyPI（测试）
    print("Uploading to TestPyPI...")
    run_command("twine upload --repository testpypi dist/*")

    # 确认后上传到PyPI
    response = input("Upload to PyPI? (y/N): ")
    if response.lower() == 'y':
        print("Uploading to PyPI...")
        run_command("twine upload dist/*")
        print("✅ Package published successfully!")

if __name__ == "__main__":
    main()
```

## 5. 使用文档

### 5.1 安装方式

```bash
# 基础安装
pip install gym-auv

# 包含算法库
pip install gym-auv[algorithms]

# 包含可视化工具
pip install gym-auv[visualization]

# 完整安装
pip install gym-auv[all]

# 开发安装
pip install -e .[dev]
```

### 5.2 使用示例

```python
import gymnasium as gym
import gym_auv

# 创建环境
env = gym.make('AUV-PathColav3D-v0')

# 或者使用场景专用环境
env = gym.make('AUV-Expert-v0')

# 使用自定义配置
from gym_auv import get_config
config = get_config('training')
config['max_t_steps'] = 1000
env = gym.make('AUV-PathColav3D-v0', config=config)
```

## 6. 实施步骤

### 6.1 阶段1：重构准备
1. 备份当前项目
2. 创建新的分支 `feature/package-conversion`
3. 分析依赖关系
4. 设计新的包结构

### 6.2 阶段2：核心重构
1. 重组包结构
2. 更新import路径
3. 创建统一配置系统
4. 实现环境注册机制

### 6.3 阶段3：包化配置
1. 创建所有包配置文件
2. 设置版本管理
3. 配置依赖管理
4. 编写安装脚本

### 6.4 阶段4：测试验证
1. 本地安装测试
2. 多Python版本测试
3. 集成测试
4. 文档测试

### 6.5 阶段5：发布准备
1. 完善文档
2. 准备示例代码
3. 设置CI/CD
4. 发布到TestPyPI

### 6.6 阶段6：正式发布
1. 发布到PyPI
2. 创建GitHub Release
3. 更新文档网站
4. 社区推广

## 7. 最佳实践

### 7.1 版本控制策略
- 使用语义化版本 (SemVer)
- 维护CHANGELOG.md
- 标记稳定版本

### 7.2 向后兼容性
- 保持API稳定性
- 提供迁移指南
- 弃用警告机制

### 7.3 质量保证
- 单元测试覆盖率 >90%
- 集成测试
- 性能基准测试
- 代码质量检查

### 7.4 文档完善
- API文档自动生成
- 教程和示例
- 常见问题解答
- 贡献指南

## 8. 预期收益

1. **易用性提升**：`pip install gym-auv` 一键安装
2. **标准化**：符合Python包发布标准
3. **可维护性**：清晰的包结构和依赖管理
4. **社区友好**：便于其他研究者使用和贡献
5. **可扩展性**：模块化设计支持功能扩展

---

**文档版本**: 1.0
**创建日期**: 2025-09-22
**状态**: 草案
**适用于**: Gym-AUV v1.0+