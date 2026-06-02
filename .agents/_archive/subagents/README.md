---
title: Subagent Compatibility Prompt Cards
version: 1.0.0
created: 2026-05-13
updated: 2026-05-13
author: Wang Zihao
status: legacy
---

# Subagent Compatibility Prompt Cards

> **Status: legacy / compatibility prompt cards.**
> **默认流程不调用本目录的角色卡;主执行单元是 `.agents/skills/*/SKILL.md`。**

## 1. 这个目录是什么

`.agents/subagents/` 下的角色卡是早期 ARIS 风格设计的产物。当时希望让主 Codex
显式 spawn 一个 subagent / fresh thread 来做执行或审计。后续 Gym-Ocean 收敛为
**skill-first** 架构,默认执行单元是 SKILL.md,subagent 角色卡降级为兼容层。

详细架构说明:

- `documents/guides/11_drl_research_agent_architecture.md` §5、§6
- `documents/guides/13_skill_subagent_flow.md` §4

## 2. 什么时候启用

主 Codex 默认 **不** 拆 subagent。只有用户在当前对话中明示以下任一关键词时,
才把对应角色卡作为 delegation prompt 的薄包装使用:

```text
独立审计 | 隔离审计 | fresh review | 并行代理 | parallel review | subagent | sub-agent
```

或用户主动提到 ARIS / autoresearch 等参考项目的 cross-model review 模式时。

启用方式:

- 在 Cursor 中:用 `Task(subagent_type=generalPurpose, readonly=true)` 包装对应 skill workflow,把这里的角色卡当作 prompt 注入。
- 在 Codex CLI / Claude Code 等支持原生 subagent 的环境:用对应平台的 `spawn_agent` / `Task` 机制,prompt 同样来自这里的角色卡。

## 3. 角色卡映射(只读)

| 角色卡 | 等价 skill | 启用条件 |
| --- | --- | --- |
| `pilot-search-runner.md` / `pilot-tuning-runner.md` | `training-pilot-search` | 用户要求并行跑多个 candidate seed |
| `runtime-watchdog.md` | `runtime-watchdog` | 用户要求隔离监控,与主对话不共享上下文 |
| `training-monitor.md` / `training-quality-monitor.md` | `training-monitor` / `training-quality-monitor` | 同上 |
| `env-integrity-auditor.md` / `eval-integrity-auditor.md` | `rl-eval-auditor` / `training-audit` | 用户要求 fresh-thread reviewer 做完整性审计 |
| `result-claim-judge.md` | `training-result-to-claim` | 用户要求独立 claim verdict |
| `training-experiment-planner.md` | `training-contract` + `drl-experiment-bridge` | 用户要求并行规划 |
| `env-benchmark-designer.md` / `ablation-designer.md` | `training-confirmation` | 用户要求并行设计消融矩阵 |

无论是否启用 subagent,**权限仍由对应 skill 决定**:代码、配置、测试修改必须回到
主 Codex 的 Engineering / Tuning Change 流程,不允许 subagent 直接写代码。
违反时必须返回 `ENGINEERING_HANDOFF` / `WRITE_SET_VIOLATION` /
`ARTIFACT_LAYOUT_VIOLATION`(参见 `.agents/skills/_shared/write-set-policy.md` §7)。

## 4. 维护策略

- **不在这里新增角色卡**:任何新功能都先做成 SKILL.md。
- **不在这里修复 bug**:发现 prompt 与对应 SKILL.md 漂移时,以 SKILL.md 为准,
  必要时把这里的角色卡同步刷新,但不要让两边走偏。
- **未来清理时机**:当连续 6 个月没有用户触发关键词,或主 Codex 不再使用任何角色卡时,
  可整体移除并在 changelog 记录。在那之前保留作为已有思考资产。

## 5. 不要做的事

- 不要在 SKILL.md 里 mention "请使用 subagent" 作为默认路径。
- 不要在 guides 里把 subagent 当作必经步骤。
- 不要让 automation / heartbeat 自动 spawn subagent。
- 不要把 subagent 当作绕过 WRITE_SET / artifact layout 的工具。
