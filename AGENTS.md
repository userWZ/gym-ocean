# AGENTS.md（Gym-Ocean AI 协作规范）

> 适用范围：本仓库内所有 AI 助手（Codex / Claude / Cursor / Copilot 等）。

## 1. 优先级与上下文读取

1. 用户在当前对话中的明确要求最高优先级。
2. `AGENTS.md` 是长期协作规范，定义稳定边界、测试纪律、文档纪律和输出要求。
3. `CURRENT_FOCUS.md` 只保留当前研究重心和常用入口，不替代 `.agents` 的训练工具路由。
4. `.agents/skills/` 与 `.agents/agents/` 是当前项目内可用的 DRL 训练协作工具；任务相关时可以读取和使用。
5. `documents/guides/` 和 `CLAUDE.md` 为补充规范，任务相关时读取。

进入同一会话后，不必为每个子步骤反复重读入口文件；当用户切换研究方向、worktree、远程实验目标时再重新确认。

## 2. 当前项目定位

Gym-Ocean 是：

- **AUV Gymnasium 环境仓库**：海流、地形、车辆动力学、任务环境、观测、奖励、wrapper、可视化。
- **DRL 实验工程仓库**：baseline、Safe-RL、Residual-RL、PINN 等算法的训练、评估、远程 GPU 调度。

研究模式以**单人迭代到训练出可用模型**为主线：调环境 → 跑训练 → 看曲线 → 改 → 再跑。

实验证据按强度分层：

- **daily / quickrun**：快速 sanity、smoke、单次调参，保留 `RUN_NOTE.md`、`metrics.json`、命令和关键路径。
- **formal / gated**：准备比较算法、跑多 seed、提交远程长训练或沉淀结论时，工具必须自动生成 gate 需要的 run context、config snapshot、metrics、evaluation evidence 和 claim 升级入口指针；不写正式 audit / registry 内容。
- **claim**：只有要写论文、报告或对外结论时才升级到 claim 级证据；此时允许使用 `verified_results.jsonl`、`claims/`、audit verdict 等结构，但必须基于当前 run layout 自动生成，不让人事后补账。

核心边界：

- `gym_ocean/` 只承载环境、Gym 接口、车辆、海流、地形、可视化和通用基础能力。
- `algorithms/` 承载训练、评估、算法实现和实验入口。
- 算法训练产物（模型、checkpoint、TensorBoard）写入 `algorithms/<method>/output/`。
- 每次 run 的摘要、曲线和指针写入 `algorithms/<method>/result/<run_id>/`；daily 至少保留 `RUN_NOTE.md` + `metrics.json`，formal / claim run 由工具补齐 gate 产物。
- 不要把算法实现重新放回 `gym_ocean/`。
- 拒绝为过时代码、过时文档和旧产物结构增加向后兼容层；清理或迁移到当前 `.agents` 与当前实验规范优先。

## 3. 关键目录

- `gym_ocean/environment/`：底层环境生成（洋流、地形等）。
- `gym_ocean/envs/`：Gymnasium 任务环境及组件 / 包装器。
- `gym_ocean/visualization/`：渲染与可视化。
- `gym_ocean/vehicles/`：AUV 动力学模型。
- `gym_ocean/config/`：分层 YAML 配置。
- `algorithms/baseline/`：PPO、SAC、TD3、DDPG 等基础 DRL baseline。
- `algorithms/safe_rl/`：带 cost/constraint 的安全 RL。
- `algorithms/residual_rl/`：残差策略、经典控制 + RL。
- `algorithms/pinn/`：PINN、动力学模型、辅助训练或模型验证。
- `analysis/env_validation/result/`：环境验证记录（轻量）。
- `scripts/remote_gpu/`：远程 GPU 同步、提交、状态和日志。
- `.agents/skills/`：当前项目级 DRL skills，按 `documents/guides/11_training_skills_standard.md` 使用和维护。
- `.agents/agents/`：当前项目级 role cards，用于把环境、训练、远程、监控、证据审计等任务分给受控 subagent。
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

# 算法训练 / 评估入口（示例）
python algorithms/baseline/drl/train.py
python algorithms/baseline/drl/evaluate.py

# 远程 GPU 编排
python3 scripts/remote_gpu/remote_experiment.py inventory
python3 scripts/remote_gpu/remote_experiment.py check 5090
python3 scripts/remote_gpu/remote_experiment.py submit 5090 --name sanity --sync -- \
  python algorithms/baseline/drl/train.py --scenario path_following/tests/test_path --timesteps 10000
```

本地短 sanity（< 15 分钟）可以直接跑；长训练、多 seed、overnight 走远程 GPU。

## 5. 代码约束

- Python 3.8+，4 空格缩进，行宽 100（以 `pyproject.toml` 为准）。
- 命名：函数 / 变量 `snake_case`，类 `PascalCase`。
- 优先组合式设计（组件、工厂、wrapper），避免新增深层继承。
- 公开接口、环境 ID、配置键、训练入口如需调整，可以直接破坏旧用法；同时迁移当前调用方、测试和文档。
- 拒绝向后兼容作为默认原则：不保留旧入口、旧参数、旧目录结构、旧 wrapper 顺序或旧实验记录体系的兼容层；改动应迁移到当前规范，必要时同步清理过时引用。
- 涉及随机过程需设置确定性种子。
- 保护用户已有未提交改动。

## 6. 测试与验证要求

- 新增 / 修改功能应附带对应测试，至少覆盖正常路径与关键异常路径。
- 变更 `gym_ocean/environment/`、`gym_ocean/vehicles/` 后，至少跑 `pytest tests/unit/`。
- 变更 `gym_ocean/envs/` reward / termination / observation 后，最低验证：random rollout 20 episodes。只改 reward 数值到此即可；若改动涉及观测/动作空间、wrapper、算法 config 或 train.py，再补一次本地 pipeline smoke（可选，只检查入口、wrapper、日志、保存和 NaN/崩溃，不判断是否学会）。
- 变更训练 / 评估 pipeline 时，跑目标算法的 sanity 命令。
- 修改远程编排脚本时，跑本地 CLI 帮助、`inventory` / `check` 等无破坏命令。

## 7. 实验执行纪律（轻量）

- **本地 vs 远程**：本地只跑 < 15 分钟的 sanity / pipeline smoke；凡是想观察学习趋势、reward shaping 是否有效、算法是否 work 的训练都转远程。
- **单 seed 不下结论**：一次单 seed 看着不错 → 跑 3 seeds 确认。
- **改环境就验证**：改 `gym_ocean/envs/<env>/` 的 reward / termination / success / observation 后先 random rollout；只改 reward 数值即可直接上远程，改动训练管线（观测/动作空间/wrapper/config/train.py）时再补一次可选 pipeline smoke，然后喂远程 pilot / 完整训练观察学习信号。
- **改环境不为了让训练 work 而反推 success 阈值或 evaluator 包装**；如果想这么改，先告诉用户并对齐研究意图。
- **每次 run 留痕**：在 `algorithms/<method>/result/<run_id>/` 写 `RUN_NOTE.md` + `metrics.json`。formal / gated run 还应自动写 config snapshot、run context、metrics summary、evaluation evidence 和 claim 升级入口指针。
- **完整日常实验流程**：预设条件、固定目录、远程同步、监控、结果同步、可视化和分析模板见 `documents/guides/10_experiment_execution_standard.md`；可复制模板见 `documents/experiments/templates/`。
- **实验配置规范**：环境 preset、算法 YAML、CLI 覆盖和 run 级配置快照的分层、命名、冻结和验证见 `documents/guides/12_experiment_configuration_standard.md`。
- **训练能力模块**：当前可用的训练 skills 与受控 subagent 见 `.agents/skills/`、`.agents/agents/` 和 `documents/guides/11_training_skills_standard.md`。
- **DRL gate 检查项**：训练和评估工具必须记录 VecNormalize 是否启用、train/eval 统计是否一致、`vec_normalize.pkl` 与 `best_model.zip` 的时点是否对应、success 来自哪个 `info` 字段、多 seed 是如何编排和聚合的。
- **claim 级产物**：`verified_results.jsonl`、`claims/`、audit verdict 只在 claim 需要时由工具生成；formal 只保留升级入口，daily run 不手工补这些文件。

需要升级证据强度时，基于当前 `result/<run_id>/` 规范补充必要记录，由工具产出 gate 所需文件。

## 8. 文档规则

- 文档统一放在 `documents/<category>/`。
- 方法专属文档放对应目录（PINN → `documents/pinn/` 等）。
- 长期维护文档（`architecture/`、`guides/`、`navigation/`）原位更新，不新增时间戳文件。
- 历史记录文档（`experiments/`、`changelog/`）使用 `YYYY-MM-DD_topic.md`。
- 每篇文档顶部包含 YAML front matter：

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

- 使用 Conventional Commits：`feat:`、`fix:`、`refactor:`、`docs:`、`test:`、`chore:` 等。
- 标题使用现在时，建议不超过 72 字符。
- PR 包含：行为变化、关联 issue、测试命令与结果、受影响配置 / 资源。

## 10. AI 助手执行清单

1. 先读 `CURRENT_FOCUS.md` 确认当前研究重心和常用入口。
2. 训练相关任务按 `.agents/skills/`、`.agents/agents/` 和 `documents/guides/11_training_skills_standard.md` 执行；subagent 只能按 role card 做受控、可审计的分工。
3. 最小化修改范围，明确改动属于 `gym_ocean/`、`algorithms/`、`analysis/`、`scripts/` 还是 `documents/`。
4. 实现后运行与风险匹配的测试 / sanity 命令；无法运行时说明原因。
5. 训练 / 评估流程优先维护 `algorithms/<method>/train.py`、`evaluate.py`、`output/`、`result/<run_id>/`。
6. 清理受影响范围内的过时入口、旧模板和旧引用；不为旧流程补兼容，必要时迁移到当前 `.agents` 规范。
7. 受影响文档同步更新，遵守第 8 节规则。
8. 输出变更说明时使用中文，明确列出修改文件与验证命令。

## 11. 交流语言

- 针对本仓库的协作与答复，统一使用中文。
