# AGENTS.md（Gym-Ocean AI 协作规范）

> 适用范围：本仓库内所有 AI 助手（Codex / Claude / Cursor / Copilot 等）。

## 1. 优先级与上下文读取

1. 用户在当前对话中的明确要求最高优先级。
2. `AGENTS.md` 是长期协作规范，定义稳定边界、测试纪律、文档纪律和输出要求。
3. `CURRENT_FOCUS.md` 是轻量任务路由，不再是单一分支的绝对限制；它用于判断当前任务应进入环境、算法、远程实验、验证、审计还是文档工作流。
4. `.agents/skills/*/SKILL.md`、`documents/guides/`、`CLAUDE.md` 等为任务专属或补充规范；只有在任务相关时按需读取。

开始新任务时，先快速读取 `CURRENT_FOCUS.md` 和本文件，确认任务路由和长期边界。进入同一会话后，不必为每个子步骤反复重读入口文件；当用户切换研究方向、worktree、分支、远程实验或 claim 目标时再重新确认。

## 2. 当前项目定位

Gym-Ocean 同时是：

- **AUV Gymnasium 环境仓库**：维护海流、地形、车辆动力学、任务环境、观测、奖励、wrapper 和可视化。
- **DRL 工程研究仓库**：维护 baseline、Safe-RL、Residual-RL、PINN 等算法训练/评估、远程 GPU 队列、环境验证、实验审计和结果到 claim。

核心边界：

- `gym_ocean/` 只承载环境、Gym 接口、车辆、海流、地形、可视化和通用基础能力。
- `algorithms/` 承载训练、评估、算法实现和实验入口。
- 算法训练产物默认写入 `algorithms/<method>/output/`。
- 评估、分析、审计、claim 和 verified registry 默认写入 `algorithms/<method>/result/<run_id>/`。
- 环境验证结果写入 `analysis/env_validation/result/<env_validation_id>/`，不归属于某个算法。
- 不要把算法实现重新放回 `gym_ocean/`。

## 3. 关键目录

- `gym_ocean/environment/`：底层环境生成（洋流、地形等）。
- `gym_ocean/envs/`：Gymnasium 任务环境及组件/包装器。
- `gym_ocean/visualization/`：渲染与可视化。
- `gym_ocean/vehicles/`：AUV 动力学模型。
- `gym_ocean/config/`：分层 YAML 配置（`defaults.yaml` + 任务配置 + 运行时覆盖）。
- `algorithms/baseline/`：PPO、SAC、TD3、DDPG 等基础 DRL baseline。
- `algorithms/safe_rl/`：带 cost/constraint 的安全强化学习。
- `algorithms/residual_rl/`：残差策略、经典控制 + RL 组合。
- `algorithms/pinn/`：PINN、动力学模型、辅助训练或模型验证。
- `analysis/env_validation/result/`：环境验证、random rollout、trainability smoke 和 verdict。
- `scripts/remote_gpu/`：远程 GPU 同步、提交、状态和日志。
- `.agents/skills/`：仓库专属 AI workflow 说明，是默认稳定触发入口。
- `.agents/subagents/`：可选兼容 prompt cards；只有用户明确要求 subagent/并行代理时使用，不作为默认自动触发入口。
- `tests/`：`unit/` 与 `integration/` 测试。
- `documents/`：架构、指南、实验与变更文档。

## 4. 开发与验证命令

```bash
# 环境
conda activate auv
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

# 远程 GPU 编排（示例）
python3 scripts/remote_gpu/remote_experiment.py inventory
python3 scripts/remote_gpu/remote_experiment.py check 5090
python3 scripts/remote_gpu/remote_experiment.py submit 5090 --name sanity --sync -- \
  python algorithms/baseline/train.py --scenario path_following/tests/test_path --timesteps 10000
```

不要在本地默认启动长时间训练。长训练、多 seed、overnight 或 GPU 密集实验优先使用 `scripts/remote_gpu/remote_experiment.py`。

## 5. 代码约束

- Python 3.8+，4 空格缩进，行宽 100（以 `pyproject.toml` 为准）。
- 命名：函数/变量 `snake_case`，类 `PascalCase`。
- 优先使用组合式设计（组件、工厂、wrapper），避免新增深层继承。
- 保持已发布环境 ID 与公开接口稳定（如 `Ocean-PathFollowing-v0`）。
- 默认情况下不需要考虑向后兼容（Backward Compatibility），可以大胆重构历史代码，除非用户主动要求保留兼容。
- 允许重构不等于允许扩大任务范围；修改应服务当前目标，并保护用户已有未提交改动。
- 涉及随机过程需设置确定性种子或可复现实验条件。

## 6. 测试与验证要求

- 新增/修改功能应附带对应测试，至少覆盖正常路径与关键异常路径。
- 变更 `gym_ocean/environment/`、`gym_ocean/envs/`、`gym_ocean/vehicles/` 后，至少考虑运行：
  - `pytest tests/unit/`
  - `pytest tests/integration/`
- 修改任务环境、reward、termination、success condition 或配置 preset，且这些内容会被训练实验引用时，必须生成或引用环境验证证据；没有验证时只能标记为 exploratory。
- 变更训练/评估 pipeline 时，优先补充或运行 `tests/unit/algorithms/`、目标算法的 sanity 命令，以及必要的远程小预算 sanity。
- 修改远程 GPU 编排脚本时，至少运行本地 CLI 帮助、inventory/check 的无破坏命令或对应单元测试。

## 7. DRL 研究证据纪律

- 环境验证先于训练结论：正式训练 claim 必须引用 `env_validation_id` 或明确说明当前证据仅限 exploratory。
- Pilot search 只负责发现候选，不能直接支撑“方法有效”“鲁棒提升”“任务已解决”等正式 claim。
- 进入 training contract 后，evaluator、primary metric、success condition、环境 ground truth、已冻结配置不应被训练搜索自动修改。
- 实验目录结构是强制 contract，不是建议：环境验证必须写入 `analysis/env_validation/result/<env_validation_id>/`，训练实验必须写入 `algorithms/<method>/result/<run_id>/`，并遵守 `artifact-layout-manager` 定义的标准文件树。
- 每个环境验证 run 必须维护 `ENV_CONTEXT.json`、`ENV_CONTRACT.md`、`config_snapshot/`、`rollout_checks/`、`trainability_smoke/`、`metrics/`、`reports/`、`audit/` 和 `index.json`。
- 每个训练 run 必须维护 `RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、`TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、`queue_manifest.yaml`、`queue_state/queue_state.json`、`metrics/results_summary.json`、`reports/TRAINING_MONITOR.md`、`reports/AUTOMATION_STATE.json`、`audit/`、`claims/`、`verified_results.jsonl` 和 `index.json`。
- 所有可写入论文、报告或结论的数字必须能追溯到 source file、seed、config hash、commit 和 `verified_results.jsonl`。
- 审计或 claim 判断优先使用 `training-audit`、`rl-eval-auditor`、`verified-result-registry` 和 `training-result-to-claim`。
- 关键 skill 衔接不能只靠自然语言提醒；训练 run 进入执行、监控、审计或 claim 前应有明确 artifact、原始 evidence path 和 verifier 结果。
- 非标准 layout 的旧 run 必须先 backfill 或降级为 legacy/exploratory；不得直接创建 automation 或正式 claim。

## 8. 文档规则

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

## 9. 提交与 PR 规范

- 使用 Conventional Commits：`feat:`、`fix:`、`refactor:`、`docs:`、`test:` 等。
- 标题使用现在时，建议不超过 72 字符。
- PR 需包含：行为变化、关联 issue、测试命令与结果、受影响配置/资源。
- 涉及可视化或实验输出时，附关键产物路径（如 `algorithms/baseline/result/...`）。

## 10. AI 助手执行清单

1. 先读 `CURRENT_FOCUS.md` 和 `AGENTS.md`，判断任务路由；不要默认把所有任务都压成环境开发任务。
2. 再读相关模块、测试、skill 或指南，最小化修改范围，并明确改动属于 `gym_ocean/`、`algorithms/`、`analysis/`、`scripts/`、`.agents/` 还是 `documents/`。
   默认使用 skills 执行任务；不要因为存在 `.agents/subagents/` 角色卡就自动创建 subagent。
3. 实现后运行与风险匹配的测试、sanity 或静态检查；无法运行时说明原因。
4. 涉及训练/评估流程时，优先维护 `algorithms/<method>/train.py`、`algorithms/<method>/evaluate.py`、`output/`、`result/` 和 evidence layout。
5. 涉及正式训练 claim 时，检查环境验证、训练 contract、verified registry 和 audit 证据是否齐备。
6. 同步更新受影响文档，遵守第 8 节规则。
7. 输出变更说明时使用中文，明确列出修改文件与验证命令。

## 11. 交流语言

- 针对本仓库的协作与答复，统一使用中文。
