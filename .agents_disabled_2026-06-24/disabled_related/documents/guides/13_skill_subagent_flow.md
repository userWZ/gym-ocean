---
title: Skill 主导实验流程
version: 1.0.0
created: 2026-04-23
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# Skill 主导实验流程

本文定义 Gym-Ocean 当前 Codex 实验系统中 skills、主 Codex 和可选 subagent 兼容层的关系。

核心原则：

- **Skills 是主要功能单元**：规划、执行、监控、审计和 claim 判断都优先由 skill 承载。
- **主 Codex 是路由器和决策者**：负责按任务串联 skills、请求用户批准 `WRITE_SET`、汇总证据和停止条件。
- **Artifact layout 是强制门槛**：任何实验执行、远程队列、automation、audit 或 claim 前，
  都必须先满足 `artifact-layout-manager` 的标准目录和文件 contract。
- **Subagent 不是默认架构层**：`.agents/subagents/` 只作为兼容角色卡保留；只有用户明确要求并行代理或隔离审计时才使用。
- **实验执行仍不写代码**：训练侧候选或工程修复必须进入主 Codex 的 Engineering / Tuning Change 流程。

## 1. Skill-First 流程图

```mermaid
flowchart TD
  User["用户请求"] --> Main["主 Codex 路由器"]
  Main --> Gate["Plan Only / Dry Run / Approved WRITE_SET"]

  Gate --> EnvTrack["Environment Track"]
  EnvTrack --> EnvSkills["env-validation-loop + env-trainability-gate"]
  EnvTrack --> EnvEngineering["env_architect + tdd_guardian + yaml_master"]
  EnvTrack --> ArtifactEnv["artifact-layout-manager"]

  Gate --> TrainTrack["Training Track"]
  TrainTrack --> Contract["training-contract"]
  TrainTrack --> Bridge["drl-experiment-bridge"]
  TrainTrack --> Queue["training-queue"]
  TrainTrack --> SB3["stable-baselines3-specialist"]
  TrainTrack --> Pilot["training-pilot-search"]
  TrainTrack --> Confirm["training-confirmation"]
  TrainTrack --> Remote["remote-experiment-runner"]

  Gate --> MonitorTrack["Monitoring Track"]
  MonitorTrack --> Automation["experiment-automation-manager"]
  MonitorTrack --> Runtime["runtime-watchdog"]
  MonitorTrack --> Quality["training-quality-monitor"]
  MonitorTrack --> Aggregate["training-monitor"]

  Gate --> AuditTrack["Audit / Claim Track"]
  AuditTrack --> Audit["training-audit"]
  AuditTrack --> EvalAudit["rl-eval-auditor"]
  AuditTrack --> Registry["verified-result-registry"]
  AuditTrack --> Claim["training-result-to-claim"]

  Gate --> Diagnosis["failure-diagnosis"]

  Pilot -. "needs code/config change" .-> Handoff["ENGINEERING_HANDOFF"]
  EnvSkills -. "environment definition failure" .-> Handoff
  Runtime -. "runtime setup issue" .-> Handoff
  Quality -. "pipeline bug suspected" .-> Handoff
  Handoff --> Main

  Main -. "only if user explicitly asks" .-> OptionalSubagent["optional subagent wrapper"]
```

## 2. Skill 分层

| 层级 | Skills | 用途 |
| --- | --- | --- |
| 总入口 | `training-research-loop` | 主 Codex 路由、双轨实验纪律、Plan/Dry-run/WRITE_SET。 |
| 环境验证 | `env-validation-loop`, `env-trainability-gate` | 环境 API、配置、不变量、rollout、PPO/SAC smoke。 |
| 实验计划 | `training-contract`, `drl-experiment-bridge`, `training-queue` | 固定 evaluator/metric、转成命令和队列。 |
| 远程执行 | `remote-experiment-runner` | 通过 Git/Gitee 同步已提交代码、提交远程任务、status/tail/stop。 |
| 自动化监控 | `experiment-automation-manager`, `training-monitor`, `runtime-watchdog`, `training-quality-monitor` | Codex heartbeat/cron 只负责唤醒，skills 负责只读判断和状态落盘。 |
| DRL 专家 | `stable-baselines3-specialist` | PPO/SAC/TD3/DDPG、VecEnv、action noise、EvalCallback。 |
| 审计与 claim | `training-audit`, `rl-eval-auditor`, `verified-result-registry`, `training-result-to-claim` | 完整性审计、数字注册、claim verdict。 |
| 工程修改 | `env_architect`, `tdd_guardian`, `yaml_master`, `pyvista_renderer` | 修改环境、测试、配置、渲染。实验执行路径默认不得使用这些修改能力。 |
| Artifact | `artifact-layout-manager` | 强制 result layout、index、context、queue、monitor、audit、claims 和 registry；禁止大产物默认落盘。 |
| 诊断 | `failure-diagnosis` | failure taxonomy 和下一步分类。 |

## 3. 主 Codex 边界

主 Codex 可以：

- 选择并串联 skills。
- 请求用户批准 `WRITE_SET`。
- 汇总 skill 输出和证据路径。
- 创建、更新、暂停或关闭只读 experiment automation。
- 在用户明确授权后进入工程修改流程。
- 在批准的 editable tuning surface 内实现训练侧候选，然后让 execution skill 或 remote runner 运行。

主 Codex 不应默认：

- 主动拆 subagent。
- 把 subagent 白名单当成主流程依赖。
- 让实验执行路径修改代码、配置、测试、evaluator、metric 或环境定义。
- 让 automation 启动新实验、同步代码、扩大预算或写正式 claim。

## 4. 可选 Subagent 兼容层

`.agents/subagents/` 保留为历史兼容角色卡，用于两种少数场景：

- 用户明确要求“使用 subagents / 并行代理”。
- 用户明确要求“隔离审计代理”，并且主 Codex 判断并行只读审计能降低自我背书风险。

即使启用 subagent，也只把它当作 skill prompt 的薄包装：

```text
If needed capability is a skill:
  prefer the skill directly.

If user explicitly requests subagent:
  use the subagent role card as a wrapper around the same skill workflow.

If code/config/test changes are required:
  return ENGINEERING_HANDOFF.

If execution requires writing outside approved WRITE_SET:
  return WRITE_SET_VIOLATION.

If the run does not satisfy the standard artifact layout:
  return ARTIFACT_LAYOUT_VIOLATION.
```

## 5. 更新要求

新增或修改实验能力时，优先更新：

- 对应 `.agents/skills/<name>/SKILL.md`。
- 本文的 Skill 分层表。
- `documents/guides/11_drl_research_agent_architecture.md` 和相关使用指南。

只有新增可选 subagent 角色卡时，才更新 `.agents/subagents/`。不要为了普通 workflow
新增 subagent；先判断是否能用 skill 直接承载。
