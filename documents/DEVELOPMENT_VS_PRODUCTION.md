# 开发版本 vs 最终发布版本

## 📋 概述

在 Python 包开发过程中，**开发期间**和**最终发布版本**有明显的区别。理解这些区别可以帮助您更高效地开发和发布高质量的包。

---

## 🔄 两种安装模式对比

### 1. 开发模式（Development Mode）

**安装命令**：
```bash
pip install -e .
# 或
pip install --editable .
```

**特点**：
- ✅ **实时更新**：代码修改立即生效，无需重新安装
- ✅ **快速迭代**：适合频繁修改和测试
- ✅ **调试友好**：可以直接修改源代码
- ✅ **依赖安装**：自动安装 `install_requires` 中的依赖
- ⚠️ **符号链接**：创建指向源码目录的链接，而非复制文件
- ⚠️ **仅本地**：只适合开发环境，不能分发

**原理**：
```
site-packages/
├── gym_ocean.egg-link  → 指向 /path/to/gym_ocean/
└── easy-install.pth    → 包含项目路径
```

### 2. 正式安装模式（Production Mode）

**安装命令**：
```bash
# 从本地安装
pip install .

# 从 PyPI 安装
pip install gym-ocean

# 从 wheel 文件安装
pip install dist/gym_ocean-0.1.0-py3-none-any.whl
```

**特点**：
- ✅ **独立复制**：将包复制到 site-packages
- ✅ **稳定版本**：固定的代码版本
- ✅ **可分发**：可以通过 PyPI 分享给其他人
- ✅ **版本管理**：支持多版本共存
- ⚠️ **代码修改需重装**：每次修改后需要重新安装
- ⚠️ **构建过程**：需要经过打包构建

**原理**：
```
site-packages/
├── gym_ocean/          # 复制的包文件
│   ├── __init__.py
│   ├── core/
│   └── ...
└── gym_ocean-0.1.0.dist-info/  # 元数据
    ├── METADATA
    ├── RECORD
    └── ...
```

---

## 📊 详细对比表

| 特性 | 开发模式 (`-e`) | 正式安装 | 说明 |
|-----|----------------|---------|------|
| **安装位置** | 符号链接 | 完整复制 | 开发模式指向源码，正式安装复制文件 |
| **代码修改** | 立即生效 | 需重装 | 这是最大区别 |
| **卸载** | `pip uninstall gym-ocean` | `pip uninstall gym-ocean` | 两者都可以卸载 |
| **依赖安装** | ✅ 自动 | ✅ 自动 | 都会安装依赖 |
| **版本显示** | 显示开发版 | 显示固定版本 | `pip list` 中可见 |
| **适用场景** | 开发调试 | 生产使用 | 明确的使用场景 |
| **性能** | 相同 | 相同 | 运行时性能无差异 |
| **分发** | ❌ 不可 | ✅ 可以 | 正式版可通过 PyPI 分发 |

---

## 🛠️ 开发期间的最佳实践

### 项目结构

开发期间的完整项目结构：

```
gym_ocean/                          # 项目根目录（Git 仓库）
├── .git/                          # Git 版本控制
├── .github/                       # CI/CD 配置
│   └── workflows/
│       ├── tests.yml             # 自动测试
│       └── publish.yml           # 自动发布
├── .gitignore                     # Git 忽略文件
│
├── gym_ocean/                     # 源代码包（实际的包）
│   ├── __init__.py               # 包入口
│   ├── core/
│   ├── vehicles/
│   ├── envs/
│   └── ...
│
├── tests/                         # 测试代码
│   ├── unit/
│   ├── integration/
│   └── conftest.py
│
├── examples/                      # 示例代码
├── docs/                          # 文档源码
├── documents/                     # 项目文档
│
├── setup.py                       # 安装配置
├── pyproject.toml                 # 现代配置
├── requirements.txt               # 开发依赖（固定版本）
├── requirements-dev.txt           # 额外开发工具
├── README.md
├── LICENSE
├── CHANGELOG.md
└── MANIFEST.in
```

### 开发环境设置

```bash
# 1. 克隆项目
git clone https://github.com/yourusername/gym-ocean.git
cd gym-ocean

# 2. 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 3. 安装开发模式
pip install -e .

# 4. 安装开发工具
pip install -e ".[dev]"
# 或
pip install -r requirements-dev.txt

# 5. 验证安装
python -c "import gym_ocean; print(gym_ocean.__version__)"
pytest tests/
```

### 开发工作流

```bash
# 修改代码
vim gym_ocean/vehicles/auv/auv_base.py

# 立即测试（无需重装！）
python examples/basic_usage.py
pytest tests/unit/test_auv.py

# 继续修改...
# 继续测试...

# 所有修改都是实时生效的！
```

### 版本号管理（开发期间）

开发期间使用**开发版本号**：

```python
# gym_ocean/__init__.py

# 方式 1: 固定开发版本
__version__ = "0.1.0.dev0"

# 方式 2: 动态开发版本（基于 Git）
try:
    from setuptools_scm import get_version
    __version__ = get_version(root='..', relative_to=__file__)
except (ImportError, LookupError):
    __version__ = "0.1.0.dev0"
```

### 依赖管理（开发期间）

**requirements.txt** (开发用，固定版本):
```text
numpy==1.24.3
matplotlib==3.7.1
scipy==1.10.1
gymnasium==0.29.1
```

**requirements-dev.txt** (开发工具):
```text
# 测试
pytest==7.4.0
pytest-cov==4.1.0
pytest-mock==3.11.1

# 代码质量
black==23.7.0
flake8==6.0.0
mypy==1.4.1
isort==5.12.0

# 文档
sphinx==7.0.1
sphinx-rtd-theme==1.2.2

# 构建
build==0.10.0
twine==4.0.2
```

**setup.py / pyproject.toml** (发布用，宽松版本):
```python
install_requires=[
    "numpy>=1.21.0",        # 允许更新版本
    "matplotlib>=3.5.0",
    "scipy>=1.7.0",
    "gymnasium>=0.29.0",
]
```

---

## 📦 发布版本的准备流程

### 1. 开发完成检查清单

```bash
# ✅ 代码质量
black gym_ocean/                    # 格式化
flake8 gym_ocean/                   # 代码检查
mypy gym_ocean/                     # 类型检查

# ✅ 测试
pytest tests/ -v                    # 所有测试通过
pytest tests/ --cov=gym_ocean       # 测试覆盖率

# ✅ 文档
# - README.md 完整
# - CHANGELOG.md 更新
# - 示例代码可运行
```

### 2. 版本号更新

发布前统一更新版本号：

```python
# gym_ocean/__init__.py
__version__ = "0.1.0"  # 移除 .dev0
```

```python
# setup.py
setup(
    name="gym-ocean",
    version="0.1.0",  # 与 __init__.py 一致
    # ...
)
```

```toml
# pyproject.toml
[project]
version = "0.1.0"  # 与其他文件一致
```

**版本管理技巧**：使用单一来源（推荐）

```python
# setup.py
from pathlib import Path

# 从 __init__.py 读取版本
def get_version():
    init_file = Path(__file__).parent / "gym_ocean" / "__init__.py"
    for line in init_file.read_text().splitlines():
        if line.startswith("__version__"):
            return line.split('"')[1]
    raise RuntimeError("Unable to find version string.")

setup(
    name="gym-ocean",
    version=get_version(),  # 自动同步
    # ...
)
```

### 3. 清理开发文件

```bash
# 清理 Python 缓存
find . -type d -name __pycache__ -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
find . -type f -name "*.pyo" -delete

# 清理构建产物
rm -rf build/ dist/ *.egg-info/

# 清理测试缓存
rm -rf .pytest_cache/ .coverage htmlcov/
```

### 4. 构建分发包

```bash
# 安装构建工具
pip install build

# 构建
python -m build

# 生成的文件：
# dist/
# ├── gym_ocean-0.1.0.tar.gz           # 源码分发
# └── gym_ocean-0.1.0-py3-none-any.whl # wheel 分发
```

### 5. 检查构建结果

```bash
# 检查包完整性
twine check dist/*

# 检查包内容
tar -tzf dist/gym_ocean-0.1.0.tar.gz | head -20
unzip -l dist/gym_ocean-0.1.0-py3-none-any.whl | head -20
```

### 6. 测试安装（重要！）

```bash
# 创建干净的测试环境
python -m venv test_env
source test_env/bin/activate

# 从构建的包安装（而非源码）
pip install dist/gym_ocean-0.1.0-py3-none-any.whl

# 测试导入
python -c "import gym_ocean; print(gym_ocean.__version__)"

# 测试功能
python examples/basic_usage.py

# 清理测试环境
deactivate
rm -rf test_env
```

---

## 🚀 发布流程

### TestPyPI 测试发布（强烈推荐）

```bash
# 1. 上传到测试仓库
twine upload --repository testpypi dist/*

# 2. 从 TestPyPI 安装测试
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    gym-ocean

# 3. 验证功能
python -c "import gym_ocean; print('Success!')"
```

### 正式发布到 PyPI

```bash
# 1. 上传
twine upload dist/*

# 2. 验证
pip install gym-ocean

# 3. 创建 Git 标签
git tag -a v0.1.0 -m "Release version 0.1.0"
git push origin v0.1.0

# 4. GitHub Release（可选）
# 在 GitHub 上创建 Release，附上 CHANGELOG
```

---

## 📂 最终发布版本 vs 开发版本的文件差异

### 开发版本（Git 仓库）

```
gym_ocean/                    # 完整项目
├── .git/                    # ✅ 版本控制
├── .github/                 # ✅ CI/CD
├── tests/                   # ✅ 完整测试
├── examples/                # ✅ 示例代码
├── documents/               # ✅ 项目文档
├── docs/                    # ✅ API 文档源码
├── .gitignore              # ✅ Git 配置
├── requirements-dev.txt     # ✅ 开发依赖
├── pytest.ini              # ✅ 测试配置
├── .flake8                 # ✅ Linting 配置
├── mypy.ini                # ✅ 类型检查配置
└── ...
```

### 发布版本（PyPI / wheel 文件）

```
gym_ocean/                    # 精简包
├── gym_ocean/               # ✅ 源代码（核心）
│   ├── __init__.py
│   ├── core/
│   ├── vehicles/
│   ├── envs/
│   └── ...
├── gym_ocean-0.1.0.dist-info/  # ✅ 元数据
│   ├── METADATA
│   ├── WHEEL
│   ├── RECORD
│   └── LICENSE             # ✅ 许可证
└── README.md (in METADATA)  # ✅ 说明文档

# ❌ 不包含：
# - tests/ (测试代码)
# - examples/ (示例)
# - documents/ (文档)
# - .git/ (版本控制)
# - 开发配置文件
```

**控制包含文件**（通过 `setup.py`）：

```python
setup(
    # ...
    packages=find_packages(exclude=[
        "tests*",
        "examples*", 
        "documents*",
        "docs*",
        "*.tests",
        "*.tests.*",
    ]),
    include_package_data=True,  # 包含 MANIFEST.in 指定的文件
)
```

**MANIFEST.in** (控制额外文件):
```text
# 包含
include README.md
include LICENSE
include CHANGELOG.md

# 排除
recursive-exclude tests *
recursive-exclude examples *
recursive-exclude documents *
recursive-exclude * __pycache__
recursive-exclude * *.py[co]
```

---

## 🔍 如何检查当前安装模式

### 方法 1: pip list

```bash
$ pip list
Package    Version   Location
---------- --------- ---------------------------
gym-ocean  0.1.0.dev0 /Users/xxx/gym_ocean  # ← 开发模式（有Location）
gym-ocean  0.1.0                             # ← 正式安装（无Location）
```

### 方法 2: pip show

```bash
$ pip show gym-ocean

# 开发模式：
Name: gym-ocean
Version: 0.1.0.dev0
Location: /Users/xxx/gym_ocean  # ← 指向源码目录
Editable project location: /Users/xxx/gym_ocean  # ← 关键标识

# 正式安装：
Name: gym-ocean
Version: 0.1.0
Location: /Users/xxx/venv/lib/python3.10/site-packages  # ← site-packages
```

### 方法 3: 代码检查

```python
import gym_ocean
import inspect
import os

# 获取包的实际位置
package_path = os.path.dirname(inspect.getfile(gym_ocean))
print(f"Package location: {package_path}")

# 开发模式：/Users/xxx/Projects/gym_ocean/gym_ocean
# 正式安装：/Users/xxx/venv/lib/python3.10/site-packages/gym_ocean

# 检查是否在 site-packages
if 'site-packages' in package_path:
    print("✅ 正式安装")
else:
    print("🔧 开发模式")
```

---

## 💡 实用技巧

### 1. 同时维护多个版本

```bash
# 开发环境（主分支）
cd ~/Projects/gym_ocean
source venv_dev/bin/activate
pip install -e .  # 开发模式

# 测试环境（稳定版本）
source venv_test/bin/activate
pip install gym-ocean==0.1.0  # 正式版本

# 生产环境（PyPI 版本）
source venv_prod/bin/activate
pip install gym-ocean  # 最新发布版本
```

### 2. 快速切换模式

```bash
# 从开发模式切换到正式安装
pip uninstall gym-ocean  # 卸载开发模式
pip install .            # 正式安装

# 切换回开发模式
pip uninstall gym-ocean
pip install -e .
```

### 3. 版本号自动化

使用 `setuptools_scm` 自动从 Git 生成版本号：

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=61", "setuptools_scm[toml]>=6.2"]

[tool.setuptools_scm]
write_to = "gym_ocean/_version.py"
```

```python
# gym_ocean/__init__.py
try:
    from ._version import version as __version__
except ImportError:
    __version__ = "0.0.0.dev0"
```

### 4. CI/CD 自动测试两种模式

```yaml
# .github/workflows/test.yml
name: Test

on: [push, pull_request]

jobs:
  test-editable:
    name: Test Editable Install
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
      - run: pip install -e ".[dev]"
      - run: pytest tests/
  
  test-wheel:
    name: Test Wheel Install
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
      - run: python -m build
      - run: pip install dist/*.whl
      - run: python -c "import gym_ocean; print(gym_ocean.__version__)"
```

---

## 📋 您的 gym-ocean 项目建议

### 当前状态分析

查看您的项目，您已经有：
- ✅ `setup.py` 和 `pyproject.toml`
- ✅ 完整的包结构
- ✅ 测试系统
- ✅ 示例代码

### 建议的开发流程

```bash
# 1. 开发期间（现在）
cd /Users/wangzihao/Projects/gym_ocean
pip install -e .  # 已安装开发模式

# 修改代码 → 立即测试（无需重装）
vim gym_ocean/envs/ocean_navigation_env.py
python examples/basic_usage.py  # 直接运行

# 2. 准备发布时
# 更新版本号
# 运行完整测试
pytest tests/ -v

# 构建
python -m build

# 测试构建的包
pip install dist/gym_ocean-0.1.0-py3-none-any.whl

# 3. 发布
twine upload --repository testpypi dist/*  # 先测试
twine upload dist/*                         # 正式发布
```

### 版本号建议

```python
# gym_ocean/__init__.py
# 开发期间
__version__ = "0.1.0.dev0"

# 准备发布时
__version__ = "0.1.0"

# 发布后继续开发
__version__ = "0.2.0.dev0"
```

---

## 🎯 总结

| 方面 | 开发期间 | 发布版本 |
|-----|---------|---------|
| **安装** | `pip install -e .` | `pip install gym-ocean` |
| **代码修改** | 实时生效 | 需要重新发布 |
| **版本号** | `0.1.0.dev0` | `0.1.0` |
| **包含文件** | 完整项目（含测试、文档） | 仅核心代码 |
| **使用场景** | 本地开发调试 | 用户安装使用 |
| **分发方式** | Git 仓库 | PyPI / wheel |
| **依赖管理** | 固定版本（requirements.txt） | 宽松版本（setup.py） |
| **测试** | 频繁测试 | 完整测试 + 质量检查 |

**关键原则**：
- 🔧 **开发用开发模式** - 快速迭代
- 📦 **发布用正式构建** - 稳定可靠
- ✅ **发布前充分测试** - 两种安装模式都要测试！

祝开发顺利！🚀

