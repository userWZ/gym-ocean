---
trigger: always_on
---

# Gym-Ocean AI 基础系统规范（全局生效）

> 适用范围：本文件为 AI 提示词注入规则，核心内容浓缩自 `AGENTS.md`。
> 详细规则以仓库根目录 `AGENTS.md` 为准，当前任务路由以 `CURRENT_FOCUS.md` 为准。

## 1. 上下文入口

1. 当前用户请求最高优先级。
2. `AGENTS.md` 定义长期协作规范、目录边界、测试纪律和文档纪律。
3. `CURRENT_FOCUS.md` 是轻量任务路由，用来判断任务属于环境、算法、远程实验、验证、审计还是文档工作流；它不再是单一分支的绝对限制。
4. 任务相关时再读取 `.agents/skills/*/SKILL.md`、`documents/guides/`、模块代码和测试。

同一会话内，不必为每个子步骤反复重读入口文件；当用户切换研究方向、worktree、远程实验或 claim 目标时再重新确认。

## 2. 核心架构

- `gym_ocean/`：
  - `config/`（分层配置）
  - `environment/`（环境生成，包括 `terrain` 和 `current`）
  - `envs/`（任务环境与 Gymnasium 封装）
  - `vehicles/`（AUV 动力学模型）
  - `visualization/`（渲染系统）
- `algorithms/`：baseline、safe_rl、residual_rl、pinn 等训练、评估和算法实现。
- `analysis/env_validation/result/`：环境验证、random rollout、trainability smoke 和 verdict。
- `algorithms/<method>/output/`：模型、checkpoint、TensorBoard 等训练产物。
- `algorithms/<method>/result/<run_id>/`：评估、指标、审计、claim 和 verified registry。
- `scripts/remote_gpu/`：远程 GPU、tmux、多 worktree 同步和日志查看。
- `.agents/skills/`：环境验证、训练研究、远程运行、监控、审计和 result-to-claim workflow。
- `tests/unit/`、`tests/integration/`：单元与集成测试。

## 3. 开发语言与执行纪律

1. 统一中文：用户回复、日志解释和生成文档使用中文。
2. 环境要求：默认使用 `auv` conda 环境。
3. 重构权限：默认不需要保留向后兼容，除非用户主动要求。
4. 目录边界：环境与 Gym 通用能力放在 `gym_ocean/`；训练、评估与算法实现放在 `algorithms/`。
5. 证据纪律：环境验证先于正式训练 claim；pilot 只负责发现候选；claim 数字必须能追溯到 `verified_results.jsonl`。
6. 远程训练：长训练、多 seed、overnight 或 GPU 密集实验优先使用 `scripts/remote_gpu/remote_experiment.py`。
7. 测试纪律：修改核心环境、车辆、任务、配置或训练 pipeline 后，运行与风险匹配的单元、集成、sanity 或远程小预算验证。
8. 文档纪律：长期文档原位更新；历史记录使用 `YYYY-MM-DD_topic.md`；`documents/` 下 Markdown 必须有 YAML front matter。
