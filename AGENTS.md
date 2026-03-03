# 仓库贡献指南

## 项目结构与架构
> **开发重心变更**：目前核心的原生 `gym_ocean` 环境开发已暂停。团队当前的研究重心转移到了基于 PINN 等特定强化学习或数据驱动方法的算法开发与集成上。

- 核心代码位于 `gym_ocean/`：`environment/`（海洋、地形、障碍物）、`envs/`（Gymnasium 环境封装、奖励、包装器）、`tasks/`（路径跟踪、悬停、对接、轨迹跟踪）、`vehicles/`（NTNU、Remus100 及积分器）、`resources/`（模型、GEBCO 数据）、`utils/visualization/`（可视化工具）。
- 配置位于 `config/`，采用分层：`defaults.yaml` → 任务预设 → 运行时覆盖；根目录 `configs/` 放额外场景。保持已发布的 Gymnasium ID（如 `Ocean-PathFollowing-v0`）稳定。
- 示例从项目根目录运行（如 `python examples/basic_usage.py`、`python examples/navigation_tasks_demo.py`），涵盖安全强化学习、可视化与配置加载。
- 测试位于 `tests/`（`unit/`、`integration/`、`test_gaussian_ou.py`），共享 fixtures 在 `tests/conftest.py`。

## 构建、测试与开发命令
- 安装开发依赖：`python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"`；训练额外依赖：`pip install -e ".[training]"`。
- 代码检查：`black .`、`flake8 gym_ocean/`、`mypy gym_ocean/`。
- 运行测试：`pytest`（全部）、`pytest -m unit`、`pytest tests/integration/`、`pytest -m "not slow"`，覆盖率：`pytest --cov=. --cov-report=term-missing`。
- 快速演示：`python examples/basic_usage.py`、`python examples/render_demo.py`。

## 代码风格与命名约定
- Python 3.8+，4 空格缩进，行宽 100（见 `pyproject.toml`）。公共 API 推荐类型标注与文档字符串。
- 命名：模块/函数/变量用 `snake_case`，类用 `PascalCase`；配置与任务 ID 保持描述性且稳定。
- 优先使用已有的组合式模式（任务/载具工厂、奖励组合器），避免引入额外的深层继承。

## 测试指南
- Pytest 发现规则：`test_*.py`，类名 `Test*`，函数 `test_*`。使用标记 `@pytest.mark.unit|integration|slow` 便于筛选。
- 快速逻辑测试放 `tests/unit/`，端到端与渲染相关放 `tests/integration/`；共享 fixtures 置于 `conftest.py`。
- 随机性组件尽量设定确定性种子；为新任务、载具、奖励及配置预设覆盖正常与异常路径。

## 文档与文件命名
> **特定方法文档规则**：由于开发重心转移，所有与特定方法（如 PINN）相关的文档，**必须**统一放置在对应的专属方法目录下，例如 `documents/pinn/`，其他方法同理。

- 新文档存放于 `documents/<category>/`。分类：`architecture/`（架构设计）、`guides/`（使用指南）、`navigation/`（导航算法）、`experiments/`（baseline实验记录）、`changelog/`（变更日志、重构记录）。
- **长期维护文档**：`architecture/`、`guides/`、`navigation/` 下的文档应视为项目的"活文档"（Living Documents）。当代码或架构变更时，直接**原地更新**这些文档，而不是创建新文件。文件名不带时间戳，例如 `config.md`。
- **历史记录文档**：`experiments/`和 `changelog/` 下的文档用于保存特定时间点的记录。文件名**必须**包含日期前缀 `YYYY-MM-DD_topic.md`。
- 标记为 `DEPRECATED` 的旧文档仅供历史参考，实际行为以当前代码、配置与 `CLAUDE.md` 为准。

### 文档元数据规则
每个文档顶部**必须**包含以下元数据块（YAML front matter 格式）：

```yaml
---
title: 文档标题
version: 1.0.0
created: 2025-12-17
updated: 2025-12-17
author: 作者名
status: draft | review | published | deprecated
---
```

字段说明：
| 字段 | 必填 | 说明 |
|------|------|------|
| `title` | 是 | 文档标题 |
| `version` | 是 | 语义版本号 (major.minor.patch) |
| `created` | 是 | 创建日期 (YYYY-MM-DD) |
| `updated` | 是 | 最后修改日期 (YYYY-MM-DD) |
| `author` | 否 | 作者名 |
| `status` | 否 | 文档状态：draft(草稿)/review(评审)/published(发布)/deprecated(废弃) |

## 提交与合并请求指南
- 遵循已存在的 Conventional Commit 风格：`feat:`、`refactor:`、`docs:`、`fix:` 等；主题行不超过 72 字符，使用现在时；尽量将代码、测试、文档一并提交。
- PR 描述需包含行为变更、关联 issue、测试结果/命令及新增配置或资源；若涉及可视化或日志改动，附关键截图或产物路径（如 `evaluation_plots/`）。

## 交流要求
- 针对本仓库的协作与答复，请始终使用中文回复。
