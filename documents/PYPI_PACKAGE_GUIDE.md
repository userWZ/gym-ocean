# PyPI 包发布完整指南

## 📦 标准 PyPI 包结构

一个可以通过 `pip install` 安装的标准 Python 包应该包含以下结构：

```
your-package/
├── your_package/           # 主包目录（使用下划线）
│   ├── __init__.py        # 包初始化文件（必需）
│   ├── module1.py         # 模块文件
│   ├── module2.py
│   └── subpackage/        # 子包
│       ├── __init__.py
│       └── module3.py
│
├── tests/                 # 测试目录
│   ├── __init__.py
│   ├── test_module1.py
│   └── test_module2.py
│
├── docs/                  # 文档目录
│   └── ...
│
├── examples/              # 示例代码
│   └── example.py
│
├── pyproject.toml         # 现代构建配置（推荐）
├── setup.py               # 传统安装脚本（可选）
├── setup.cfg              # 设置配置（可选）
├── README.md              # 项目说明（必需）
├── LICENSE                # 许可证文件（必需）
├── MANIFEST.in            # 额外文件清单（可选）
├── requirements.txt       # 依赖列表（开发用）
├── .gitignore             # Git 忽略文件
└── CHANGELOG.md           # 变更日志（推荐）
```

---

## 🔑 核心文件详解

### 1. `pyproject.toml` (现代标准，强烈推荐)

这是 **PEP 518** 引入的现代 Python 包配置文件：

```toml
[build-system]
requires = ["setuptools>=61.0", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "your-package"              # PyPI 上的包名（使用连字符）
version = "0.1.0"                  # 版本号（语义版本）
description = "简短描述"
readme = "README.md"               # 长描述来源
authors = [
    { name = "Your Name", email = "your.email@example.com" },
]
license = { text = "MIT" }
requires-python = ">=3.8"          # Python 版本要求
classifiers = [                    # PyPI 分类器
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "License :: OSI Approved :: MIT License",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
]
keywords = ["keyword1", "keyword2"]  # 搜索关键词
dependencies = [                     # 运行时依赖
    "numpy>=1.21.0",
    "requests>=2.28.0",
]

[project.optional-dependencies]      # 可选依赖
dev = [
    "pytest>=7.0",
    "black>=22.0",
    "mypy>=0.990",
]
docs = [
    "sphinx>=5.0",
]

[project.urls]                       # 项目链接
"Homepage" = "https://github.com/username/your-package"
"Bug Tracker" = "https://github.com/username/your-package/issues"
"Documentation" = "https://your-package.readthedocs.io"

[project.scripts]                    # 命令行工具（可选）
your-command = "your_package.cli:main"

[tool.setuptools.packages.find]      # 包发现配置
where = ["."]
include = ["your_package*"]
exclude = ["tests*", "docs*"]

[tool.setuptools.package-data]       # 包含额外文件
your_package = ["*.txt", "*.json", "data/*.csv"]
```

### 2. `setup.py` (传统方式，仍然常用)

```python
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="your-package",                    # PyPI 包名
    version="0.1.0",                        # 版本号
    author="Your Name",
    author_email="your.email@example.com",
    description="简短描述",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/username/your-package",
    project_urls={
        "Bug Tracker": "https://github.com/username/your-package/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    packages=find_packages(exclude=["tests*", "docs*"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "requests>=2.28.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "black>=22.0"],
    },
    entry_points={                          # 命令行入口
        "console_scripts": [
            "your-command=your_package.cli:main",
        ],
    },
    include_package_data=True,              # 包含 MANIFEST.in 中的文件
)
```

### 3. `__init__.py` (包初始化)

主包的 `__init__.py` 应该定义包的公共 API：

```python
"""Your Package - A brief description."""

__version__ = "0.1.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# 导出主要类和函数
from .module1 import MainClass, main_function
from .module2 import AnotherClass

# 定义公共 API
__all__ = [
    "MainClass",
    "main_function", 
    "AnotherClass",
]
```

### 4. `README.md` (项目说明)

包含：
- 项目描述
- 安装方法
- 快速开始示例
- 主要功能
- 文档链接
- 贡献指南
- 许可证信息

### 5. `LICENSE` (许可证)

常见开源许可证：
- **MIT License** - 最宽松
- **Apache 2.0** - 包含专利授权
- **GPL v3** - Copyleft，衍生作品必须开源
- **BSD 3-Clause** - 类似 MIT

### 6. `MANIFEST.in` (额外文件清单)

用于包含非 Python 文件：

```text
include README.md
include LICENSE
include requirements.txt
recursive-include your_package/data *
recursive-include docs *.rst *.md
recursive-exclude * __pycache__
recursive-exclude * *.py[co]
```

---

## 📋 您当前项目的结构分析

### ✅ 已有的（做得很好！）

```
gym_ocean/
├── setup.py              ✅ 有
├── pyproject.toml        ✅ 有（现代标准）
├── README.md             ✅ 有（内容详细）
├── requirements.txt      ✅ 有
├── pytest.ini            ✅ 有
├── tests/                ✅ 有（完整测试）
├── examples/             ✅ 有
└── __init__.py           ✅ 有（在根目录）
```

### ⚠️ 缺少的（建议添加）

```
gym_ocean/
├── LICENSE               ❌ 缺少（重要！）
├── MANIFEST.in           ❌ 可能需要（如果有数据文件）
├── CHANGELOG.md          ❌ 建议添加
└── .github/              ❌ CI/CD 配置
    └── workflows/
        └── publish.yml   # 自动发布到 PyPI
```

### 🔧 需要改进的地方

1. **包名一致性**：
   - PyPI 包名: `gym-ocean` (连字符) ✅
   - Python 导入名: `gym_ocean` (下划线) ✅
   - 当前是正确的！

2. **版本管理**：
   - `setup.py`: 0.1.0 ✅
   - `pyproject.toml`: 0.1.0 ✅
   - `__init__.py`: 建议添加 `__version__`

3. **作者信息**：
   - 更新真实邮箱（当前是 `your.email@example.com`）
   - 更新 GitHub URL（当前是 `yourusername`）

---

## 🚀 发布到 PyPI 的步骤

### 准备阶段

1. **安装构建工具**：
```bash
pip install build twine
```

2. **添加 LICENSE 文件**：
```bash
# 使用 MIT License 模板
cat > LICENSE << 'EOF'
MIT License

Copyright (c) 2024 Your Name

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF
```

3. **清理旧构建**：
```bash
rm -rf build/ dist/ *.egg-info/
```

### 构建阶段

4. **构建分发包**：
```bash
python -m build
```

这会生成：
- `dist/your-package-0.1.0.tar.gz` (源代码分发)
- `dist/your_package-0.1.0-py3-none-any.whl` (wheel 分发)

5. **检查构建结果**：
```bash
twine check dist/*
```

### 测试阶段（重要！）

6. **上传到 TestPyPI**（测试环境）：
```bash
# 注册 TestPyPI 账号: https://test.pypi.org/account/register/
twine upload --repository testpypi dist/*
```

7. **从 TestPyPI 安装测试**：
```bash
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    your-package
```

### 正式发布

8. **上传到 PyPI**：
```bash
# 注册 PyPI 账号: https://pypi.org/account/register/
twine upload dist/*
```

9. **验证安装**：
```bash
pip install your-package
```

---

## 🔐 配置 PyPI 凭证

### 方法 1: 交互式输入（简单）
上传时会提示输入用户名和密码

### 方法 2: `.pypirc` 配置文件（推荐）
```bash
# 创建 ~/.pypirc
cat > ~/.pypirc << 'EOF'
[distutils]
index-servers =
    pypi
    testpypi

[pypi]
username = __token__
password = pypi-YOUR_API_TOKEN_HERE

[testpypi]
username = __token__
password = pypi-YOUR_TESTPYPI_TOKEN_HERE
EOF

chmod 600 ~/.pypirc
```

**获取 API Token**:
- PyPI: https://pypi.org/manage/account/token/
- TestPyPI: https://test.pypi.org/manage/account/token/

### 方法 3: 环境变量（CI/CD）
```bash
export TWINE_USERNAME=__token__
export TWINE_PASSWORD=pypi-YOUR_TOKEN
```

---

## 📊 版本管理最佳实践

### 语义版本控制 (Semantic Versioning)

格式: `MAJOR.MINOR.PATCH` (例如: `1.2.3`)

- **MAJOR**: 不兼容的 API 变更
- **MINOR**: 向后兼容的功能添加
- **PATCH**: 向后兼容的 bug 修复

示例：
- `0.1.0` - 初始开发版本
- `0.2.0` - 添加新功能
- `0.2.1` - 修复 bug
- `1.0.0` - 第一个稳定版本
- `2.0.0` - 重大变更

### 预发布版本

- `1.0.0a1` - Alpha 版本
- `1.0.0b1` - Beta 版本
- `1.0.0rc1` - Release Candidate

### 开发版本

- `1.0.0.dev1` - 开发版本

---

## 🤖 自动化发布（GitHub Actions）

创建 `.github/workflows/publish.yml`：

```yaml
name: Publish to PyPI

on:
  release:
    types: [published]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v3
    
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: '3.x'
    
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install build twine
    
    - name: Build package
      run: python -m build
    
    - name: Publish to PyPI
      env:
        TWINE_USERNAME: __token__
        TWINE_PASSWORD: ${{ secrets.PYPI_API_TOKEN }}
      run: twine upload dist/*
```

在 GitHub 仓库设置中添加 Secret:
- Name: `PYPI_API_TOKEN`
- Value: 你的 PyPI API token

---

## ✅ 发布前检查清单

### 代码质量
- [ ] 所有测试通过 (`pytest tests/`)
- [ ] 代码符合风格指南 (`black`, `flake8`)
- [ ] 类型检查通过 (`mypy`)
- [ ] 文档完整

### 包配置
- [ ] `setup.py` / `pyproject.toml` 信息完整
- [ ] 版本号正确
- [ ] 依赖列表准确
- [ ] Python 版本要求正确
- [ ] 分类器 (classifiers) 准确

### 文档
- [ ] README.md 详细且最新
- [ ] LICENSE 文件存在
- [ ] CHANGELOG.md 更新
- [ ] 示例代码可运行
- [ ] 安装说明清晰

### 构建测试
- [ ] `python -m build` 成功
- [ ] `twine check dist/*` 无错误
- [ ] TestPyPI 上传测试成功
- [ ] 从 TestPyPI 安装测试成功

### 最终确认
- [ ] 包名在 PyPI 上可用
- [ ] GitHub 仓库公开（如果开源）
- [ ] Git tag 与版本号一致
- [ ] 所有变更已提交

---

## 🎯 针对您的 gym-ocean 项目

### 立即可以做的改进

1. **添加 LICENSE 文件**：
```bash
# 在项目根目录创建 LICENSE
```

2. **更新 `__init__.py` 添加版本信息**：
```python
# gym_ocean/__init__.py
__version__ = "0.1.0"
```

3. **更新真实信息**：
- 在 `setup.py` 和 `pyproject.toml` 中更新邮箱和 GitHub URL

4. **创建 CHANGELOG.md**：
```markdown
# Changelog

## [0.1.0] - 2024-XX-XX

### Added
- Initial release
- 6-DOF AUV dynamics
- 3D path following
- Obstacle avoidance
- JONSWAP ocean currents
- Gymnasium rendering support
```

5. **添加 MANIFEST.in**（如果需要包含资源文件）：
```text
include README.md
include LICENSE
include requirements.txt
recursive-include objects/resources *.obj
```

### 发布流程建议

```bash
# 1. 确保所有测试通过
pytest tests/ -v

# 2. 更新版本号（在 setup.py, pyproject.toml, __init__.py）

# 3. 清理旧构建
rm -rf build/ dist/ *.egg-info/

# 4. 构建
python -m build

# 5. 检查
twine check dist/*

# 6. 测试发布（TestPyPI）
twine upload --repository testpypi dist/*

# 7. 测试安装
pip install --index-url https://test.pypi.org/simple/ \
    --extra-index-url https://pypi.org/simple/ \
    gym-ocean

# 8. 正式发布
twine upload dist/*

# 9. 创建 Git tag
git tag -a v0.1.0 -m "Release version 0.1.0"
git push origin v0.1.0
```

---

## 📚 参考资源

- **官方指南**: https://packaging.python.org/
- **PyPI**: https://pypi.org/
- **TestPyPI**: https://test.pypi.org/
- **PEP 517/518**: 现代构建系统
- **Semantic Versioning**: https://semver.org/
- **Choose a License**: https://choosealicense.com/

---

## 💡 常见问题

### Q: `setup.py` 还是 `pyproject.toml`?
**A**: 两者都可以。`pyproject.toml` 是现代标准，但 `setup.py` 仍然广泛使用。最保险的做法是两者都保留（您已经这样做了！）。

### Q: 包名用连字符还是下划线？
**A**: PyPI 包名用连字符（`gym-ocean`），Python 导入用下划线（`import gym_ocean`）。

### Q: 如何管理依赖版本？
**A**: 
- `install_requires`: 宽松范围（`>=1.0.0`）
- `requirements.txt`: 固定版本（`==1.2.3`）用于开发

### Q: 如何更新已发布的包？
**A**: 
1. 增加版本号
2. 重新构建 (`python -m build`)
3. 上传新版本 (`twine upload dist/*`)

注意: **不能**覆盖已发布的版本！

### Q: 如何删除 PyPI 上的包？
**A**: 可以删除特定版本，但整个项目删除需要联系 PyPI 管理员。发布前请谨慎！

---

## 🎉 总结

您的 `gym-ocean` 项目已经具备了良好的基础结构！只需要：

1. ✅ 添加 LICENSE
2. ✅ 更新作者信息
3. ✅ 添加 CHANGELOG.md
4. ✅ 测试构建和发布流程

然后就可以发布到 PyPI 了！用户可以通过以下命令安装：

```bash
pip install gym-ocean
```

祝发布顺利！🚀

