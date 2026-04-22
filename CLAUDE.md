# 基础架构与规范 (CLAUDE.md)

> 适用范围：本仓库内 Claude 类助手及其他会读取本文件的 AI 工具。

本文件只保留轻量入口，避免与 `AGENTS.md` 和 `CURRENT_FOCUS.md` 重复、冲突。

## 1. 读取顺序

1. 当前用户请求。
2. `AGENTS.md`：长期协作规范、目录边界、测试纪律、文档纪律。
3. `CURRENT_FOCUS.md`：当前任务路由与活跃工作流，不再是单一研究分支的绝对限制。
4. 任务相关的 `.agents/skills/*/SKILL.md`、`documents/guides/`、模块代码和测试。

同一会话中，只有当用户切换分支、worktree、研究目标、远程实验或 claim 目标时，才需要重新确认入口上下文。

## 2. 稳定边界

- `gym_ocean/`：环境、Gym 接口、车辆、海流、地形、可视化和通用基础能力。
- `algorithms/`：训练、评估、算法实现和实验入口。
- `analysis/env_validation/result/<env_validation_id>/`：环境验证证据。
- `algorithms/<method>/output/`：训练产物。
- `algorithms/<method>/result/<run_id>/`：评估、指标、审计、claim 和 verified registry。
- `scripts/remote_gpu/`：远程 GPU 编排。

不要把算法实现重新放回 `gym_ocean/`。默认不需要为旧代码保留向后兼容，除非用户明确要求。

## 3. 执行纪律

- 回答、说明和文档使用中文。
- 默认使用 `auv` 环境运行本仓库命令。
- 环境验证先于正式训练 claim；pilot 只用于发现候选，不能直接支撑正式结论。
- 长训练、多 seed、overnight 或 GPU 密集实验优先走远程 GPU 编排。
- 保护用户已有未提交改动，不要回滚不属于当前任务的变化。

详细规范以 `AGENTS.md` 为准。
