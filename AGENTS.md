# AGENTS.md（Gym-Ocean AI 协作规范）

> 适用范围：本仓库内所有 AI 助手（Codex / Claude / Cursor / Copilot 等）。

## 1. 优先级规则

1. `CURRENT_FOCUS.md`（最高优先级）
2. `AGENTS.md`（本文件）
3. `CLAUDE.md` / 其他通用规范

若规则冲突，按上述顺序执行。

## 2. 当前项目定位

- 项目为 AUV 强化学习环境与算法研究仓库，核心包为 `gym_ocean/`。
- 研究内容包含环境任务、Safe-RL、Residual-RL、PINN、可视化等多个方向。
- 目录边界已重构：`gym_ocean/` 仅承载环境、Gym 接口与通用基础能力；算法训练、评估与算法实现统一放在根目录 `algorithms/`。
- 开始任何修改前，必须先读取 `CURRENT_FOCUS.md`，确认当前分支的研究目标与改动边界。

## 3. 关键目录

- `gym_ocean/environment/`：底层环境生成（洋流、地形等）。
- `gym_ocean/envs/`：Gymnasium 任务环境及组件/包装器。
- `gym_ocean/visualization/`：渲染与可视化。
- `gym_ocean/vehicles/`：AUV 动力学模型。
- `gym_ocean/config/`：分层 YAML 配置（`defaults.yaml` + 任务配置 + 运行时覆盖）。
- `algorithms/`：算法实现主目录，按 `baseline/`、`safe_rl/`、`residual_rl/`、`pinn/` 等子目录组织训练与评估入口。
- `algorithms/<algo>/output/`：该算法训练产物目录，如模型权重、检查点、日志、训练配置快照等。
- `algorithms/<algo>/result/`：该算法评估与分析结果目录，如评估汇总、图表、轨迹、视频与统计结果等。
- `scripts/`：bash 编排层，用于批量训练、网格搜索、多 seed 运行与实验调度。
- `tests/`：`unit/` 与 `integration/` 测试。
- `documents/`：架构、指南、实验与变更文档。

## 4. 开发与验证命令

```bash
# 安装
pip install -e .
pip install -e ".[dev]"
pip install -e ".[training]"

# 代码质量
black .
flake8 gym_ocean/
mypy gym_ocean/

# 测试
pytest
pytest tests/unit/
pytest tests/integration/
pytest -m "not slow"
pytest --cov=. --cov-report=term-missing

# 算法训练/评估入口（示例）
python algorithms/baseline/train.py
python algorithms/baseline/evaluate.py
python algorithms/safe_rl/train.py
python algorithms/safe_rl/evaluate.py
```

## 5. 代码约束

- Python 3.8+，4 空格缩进，行宽 100（以 `pyproject.toml` 为准）。
- 命名：函数/变量 `snake_case`，类 `PascalCase`。
- 优先使用组合式设计（组件、工厂、wrapper），避免新增深层继承。
- 保持已发布环境 ID 与公开接口稳定（如 `Ocean-PathFollowing-v0`）。
- **默认情况下不需要考虑向后兼容（Backward Compatibility）**，请放心并大胆地重构代码，除非用户（我）主动要求保留。

## 6. 测试要求

- 新增/修改功能应附带对应测试，至少覆盖正常路径与关键异常路径。
- 变更 `environment/` 或 `envs/` 后，至少运行：
  - `pytest tests/unit/`
  - `pytest tests/integration/`
- 涉及随机过程需设置确定性种子或可复现实验条件。

## 7. 文档规则

- 文档统一放在 `documents/<category>/`。
- 方法专属文档必须放在对应目录（如 PINN 放 `documents/pinn/`）。
- 长期维护文档（`architecture/`、`guides/`、`navigation/`）应原位更新，不新增时间戳文件。
- 历史记录文档（`experiments/`、`changelog/`）文件名必须使用 `YYYY-MM-DD_topic.md`。
- 每篇文档顶部必须包含 YAML front matter：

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

## 8. 提交与 PR 规范

- 使用 Conventional Commits：`feat:`、`fix:`、`refactor:`、`docs:`、`test:` 等。
- 标题使用现在时，建议不超过 72 字符。
- PR 需包含：行为变化、关联 issue、测试命令与结果、受影响配置/资源。
- 涉及可视化或实验输出时，附关键产物路径（如 `algorithms/baseline/result/...`）。

## 9. AI 助手执行清单

1. 先读 `CURRENT_FOCUS.md`，确认分支目标。
2. 再读相关模块与测试，最小化修改范围，并明确改动属于 `gym_ocean/` 还是 `algorithms/`。
3. 实现后运行对应测试与必要静态检查。
4. 涉及训练/评估流程时，优先维护 `algorithms/<algo>/train.py`、`algorithms/<algo>/evaluate.py` 及其目录内 `output/`、`result/` 约定。
5. 同步更新受影响文档（按第 7 节规则）。
6. 输出变更说明时使用中文，明确列出修改文件与验证命令。

## 10. 交流语言

- 针对本仓库的协作与答复，统一使用中文。
