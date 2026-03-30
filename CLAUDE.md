# 基础架构与规范 (CLAUDE.md)

This file provides baseline global guidance across the Gym-Ocean project.

> 适用范围：本仓库内所有 AI 助手及人类开发者。

## 1. 优先级规则与焦点锚点 (Priority & Anchor)

1. **`CURRENT_FOCUS.md`（最高优先级）**：在开始任何代码生成、问题诊断或文档编写前，**必须优先读取并严格遵守项目根目录下的 `CURRENT_FOCUS.md` 文件**。它定义了当前分支的任务范围与技术栈限制。
2. `AGENTS.md` / `CLAUDE.md`（本文件）

若规则冲突，按上述顺序执行。

## 2. 当前项目定位 (Project Overview)

- 项目为 AUV 强化学习环境与算法研究仓库，核心包为 `gym_ocean/`。
- 模块化框架包含 6 自由度动力学、多尺度洋流（`current/`）、海底地形（`terrain/`），以及多种任务和基于物理的深度强化学习（PINN-DRL）。
- 任何重大的环境架构变更，需满足 Gymnasium 标准。

## 3. 关键目录结构 (Architecture)

- `gym_ocean/environment/`：底层环境生成（洋流、地形等）。
- `gym_ocean/envs/`：Gymnasium 任务环境（如 path_following, hover, docking）及组件/包装器。
- `gym_ocean/visualization/`：基于 PyVista 的 3D 渲染与可视化引擎。
- `gym_ocean/vehicles/`：AUV 各类型载具纯动力学与运动学模型。
- `gym_ocean/config/`：分层 YAML 配置（`defaults.yaml` + 任务预设 + 运行时覆盖）。
- `algorithms/`：算法实现主目录，按 `baseline/`、`safe_rl/`、`residual_rl/`、`pinn/` 组织训练与评估入口。
- `algorithms/<algo>/output/`：该算法训练产物目录，如模型、检查点、日志与配置快照。
- `algorithms/<algo>/result/`：该算法评估与分析结果目录，如评估汇总、图表、轨迹与视频。
- `scripts/`：bash 编排层，用于批量训练、参数搜索与实验调度。
- `tests/`：`unit/` 与 `integration/` 按模块高度解耦拆分。
- `documents/`：架构设计、集成指南、实验记录与改动日志。

## 4. 开发与验证命令 (Build & Test)

```bash
# 测试
pytest tests/
pytest tests/unit/
pytest tests/integration/
pytest -m "not slow"

# 代码检查与格式化
black .
flake8 gym_ocean/
mypy gym_ocean/

# 环境与依赖配置
pip install -e "."            # 基础环境
pip install -e ".[dev]"       # 附带测试与开发工具
pip install -e ".[training]"  # RL 训练包（含 sb3, torch 等）

# 算法训练/评估入口（示例）
python algorithms/baseline/train.py
python algorithms/baseline/evaluate.py
python algorithms/safe_rl/train.py
python algorithms/safe_rl/evaluate.py
```

## 5. 代码与风格约束 (Code Rules)

- Python 3.8+，4 空格缩进，行宽 100（以 `pyproject.toml` 为准）。
- 语言：所有开发协同交流、代码注释、以及说明文档务必使用**中文（Chinese）**。
- 命名：函数/变量 `snake_case`，类 `PascalCase`。
- 优先采用组合式设计（组件装配、工厂模式、Wrapper 封装），避免新增深度继承树（Deep Inheritance）。
- Conda 环境要求：必须激活使用 **`auv`** 环境开发。
- **默认情况下不需要考虑向后兼容（Backward Compatibility）**，大胆重构历史代码，除非用户主动要求保留兼容。

## 6. 测试要求 (Testing)

- 任何功能的新增或修改都**必须**在 `tests/unit/` 对应的子模块分类（例如 `tests/unit/vehicles/` 或 `tests/unit/envs/`）下附带对应的单元测试。
- 在调整基础环境参数、网络结构、任务奖励逻辑之后，必须运行测试套件（尤其是 `tests/integration/` 端到端集成）。
- 强随机性的执行逻辑，应当添加可控种子保证实验与测试的可复现性。

## 7. 文档规则 (Documentation)

- **目录限制**：所有的技术或流程说明文件统一放在 `documents/<category>/` 下。
- **独享目录**：专属研究方法（如 PINN / Safe-RL）相关文档，**必须**统一放置在各自对应的目录记录（如 `documents/pinn/`）。
- **Living Documents**：对于架构（`architecture/`）、教程指南（`guides/`）、控制算法理论（`navigation/`）应理解为长期维护文档。有任何改动**原位更新（In-place update）**即可，无需建立新的时间戳文件。
- **Historical Records**：仅有基线实验跑批记录（`experiments/`）、总结日志（`changelog/`）、故障诊断记录等带有极强时间节点属性的事项，允许建立新文件，并且必须带有 `YYYY-MM-DD_` 前缀。

#### 7.1 文档元数据（Metadata Front Matter）
文档开头必须设置 YAML 块：
```yaml
---
title: 文档标题
version: 1.0.0
created: 2026-03-07
updated: 2026-03-07
author: 作者名
status: draft | review | published | deprecated
---
```

## 8. 提交与 PR 规范 (Commit & PR)

- 使用 Conventional Commits 格式：`feat:`, `fix:`, `docs:`, `test:`, `refactor:` 等。
- 首行应使用现在时并且扼要概括（尽量 <= 72 字符）。
- 如果提交牵涉到渲染图形、数据表图表的生成，需要附带对应的产物路径指引或是截图。
