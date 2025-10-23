# 项目结构问题和解决方案

## 🔍 发现的问题

### 当前项目结构（平面结构）

```
gym_ocean/                    # 项目根目录 = Git 仓库名
├── __init__.py              # ❌ 问题：这个文件的位置
├── config.py
├── core/
│   ├── __init__.py
│   └── ...
├── envs/
│   ├── __init__.py
│   └── ...
├── vehicles/
├── setup.py
└── ...
```

### 问题所在

当运行 `pip install -e .` 时：

```python
# setup.py 中
packages=find_packages(exclude=["test*", "examples*", "documents*", "build*"])
```

`find_packages()` 找到的包是：
```python
['core', 'navigation', 'simulation', 'objects', 'environment', 'vehicles', 'envs', ...]
```

**注意**：没有找到 `gym_ocean` 这个包名！

所以当用户尝试 `import gym_ocean` 时会失败，因为没有 `gym_ocean` 包被安装！

## ✅ 解决方案

### 方案 1：修改 setup.py（推荐，最小改动）

将当前目录作为 `gym_ocean` 包：

```python
# setup.py
from setuptools import setup, find_packages
import os

# 获取所有子包
def get_packages():
    """获取所有包，包括根目录作为 gym_ocean"""
    base_packages = find_packages(exclude=["test*", "examples*", "documents*", "build*"])
    
    # 将子包重命名为 gym_ocean.xxx
    gym_ocean_packages = ['gym_ocean'] + [f'gym_ocean.{pkg}' for pkg in base_packages]
    
    return gym_ocean_packages

setup(
    name="gym-ocean",
    # ...
    packages=get_packages(),
    package_dir={'gym_ocean': '.'},  # 关键：将当前目录映射为 gym_ocean 包
    # ...
)
```

### 方案 2：重组项目结构（标准但工作量大）

创建标准的包结构：

```bash
# 1. 创建 gym_ocean 子目录
mkdir gym_ocean_new

# 2. 移动所有模块到新目录
mv __init__.py gym_ocean_new/
mv config.py gym_ocean_new/
mv core/ gym_ocean_new/
mv envs/ gym_ocean_new/
mv vehicles/ gym_ocean_new/
# ... 移动其他模块目录

# 3. 重命名
mv gym_ocean_new gym_ocean

# 4. 更新 setup.py（恢复默认）
packages=find_packages(exclude=["test*", "examples*", "documents*", "build*"])
```

结果结构：
```
project_root/                # Git 仓库根目录
├── gym_ocean/              # Python 包目录
│   ├── __init__.py
│   ├── config.py
│   ├── core/
│   ├── envs/
│   └── ...
├── tests/                  # 测试（在包外）
├── examples/               # 示例（在包外）
├── documents/              # 文档（在包外）
├── setup.py
├── README.md
└── ...
```

### 方案 3：使用 namespace 包（不推荐）

创建一个 `gym_ocean` 包目录，但保持现有结构。

## 🎯 推荐方案

**使用方案 1**，因为：
- ✅ 最小改动
- ✅ 不需要移动文件
- ✅ 保持 Git 历史
- ✅ 快速解决问题

## 📝 实施步骤（方案 1）

### 步骤 1：更新 setup.py

```python
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

# 获取子包
subpackages = find_packages(exclude=["test*", "examples*", "documents*", "build*"])

# 创建完整包列表
packages = ['gym_ocean'] + [f'gym_ocean.{pkg}' for pkg in subpackages]

setup(
    name="gym-ocean",
    version="0.1.0",
    author="Wang Zihao",
    author_email="your.email@example.com",
    description="A Gymnasium environment for underwater vehicle navigation and control",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/gym-ocean",
    packages=packages,
    package_dir={'gym_ocean': '.'},  # 关键配置
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=[
        "gymnasium>=0.29.0",
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
        "scipy>=1.7.0",
        "scikit-image>=0.19.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov>=3.0",
            "black>=22.0",
            "flake8>=4.0",
        ],
        "training": [
            "stable-baselines3>=2.0.0",
            "torch>=1.12.0",
            "tensorboard>=2.10.0",
        ],
    },
    entry_points={
        "gymnasium.envs": [
            "gym_ocean = gym_ocean",
        ],
    },
)
```

### 步骤 2：重新安装

```bash
pip3 uninstall gym-ocean -y
pip3 install -e .
```

### 步骤 3：验证

```bash
python3 -c "import gym_ocean; print(f'✅ 成功: {gym_ocean.__version__}')"
```

## 🔍 理解 package_dir

```python
package_dir={'gym_ocean': '.'}
```

这告诉 setuptools：
- **包名** `gym_ocean` 对应 **目录** `.`（当前目录）
- 所以 `gym_ocean/__init__.py` → `./__init__.py`
- `gym_ocean/core` → `./core`
- `gym_ocean/envs` → `./envs`

## 📊 两种结构对比

### 平面结构（当前）+ package_dir 修复

```
gym_ocean/                  # Git 仓库名 = 项目名
├── __init__.py            # gym_ocean 包的入口
├── core/                  # gym_ocean.core
├── envs/                  # gym_ocean.envs
├── setup.py
└── tests/                 # 测试（独立）
```

**优点**：
- ✅ 简单直接
- ✅ 开发时路径短
- ✅ 适合单一包项目

**缺点**：
- ⚠️ 需要特殊的 package_dir 配置
- ⚠️ 不符合常规标准

### 嵌套结构（标准）

```
gym-ocean/                 # Git 仓库名（可以用连字符）
├── gym_ocean/            # Python 包名（必须用下划线）
│   ├── __init__.py
│   ├── core/
│   └── envs/
├── tests/                # 测试（在包外）
└── setup.py
```

**优点**：
- ✅ 标准结构
- ✅ 清晰分离
- ✅ 易于理解
- ✅ 符合 Python 社区惯例

**缺点**：
- ⚠️ 需要重组文件
- ⚠️ 导入路径变化

## 💡 长期建议

如果这个项目要长期维护和发布到 PyPI，建议：

1. **现在**：使用方案 1 快速修复
2. **未来**（v0.2.0 或 v1.0.0）：重组为标准结构

这样可以：
- 立即解决安装问题
- 有时间计划和测试结构变更
- 在合适的版本号时做重大变更

## 🎯 总结

**立即行动**：
1. 更新 `setup.py` 添加 `package_dir={'gym_ocean': '.'}`
2. 更新 `packages` 列表包含 `gym_ocean` 前缀
3. 重新安装：`pip3 install -e .`
4. 测试导入：`import gym_ocean`

**成功标志**：
```bash
$ python3 -c "import gym_ocean; print(gym_ocean.__version__)"
0.1.0.dev0
```

