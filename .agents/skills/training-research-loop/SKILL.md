---
name: training-research-loop
description: >-
  编排 Gym-Ocean 深度强化学习研究循环。用于用户要求设计、执行、监控或审计
  baseline/safe_rl/residual_rl/pinn 训练实验，或需要串联环境验证、训练 contract、
  pilot search、远程队列、confirmation、audit、verified registry 和 result-to-claim。
  本 skill 只做阶段路由和跨 skill 交接；具体规则由对应 owner skill 持有。
---
# Gym-Ocean DRL Research Loop

## 治理元数据

```yaml
tier: formal
status: active
owner_agent: research-orchestrator
tool_generated_artifacts:
  - "index.json : algorithms/baseline/drl/train.py"
```


## 目标

把 Gym-Ocean DRL 研究任务拆成可交接的阶段，并为每个阶段选择 owner skill。不要在本
skill 中复述 artifact layout、verdict、failure taxonomy 或 registry 字段规则；这些规则
由对应 skill 的 `references/` 和 `scripts/` 持有。

## 核心原则

- 先读 `CURRENT_FOCUS.md` 和 `AGENTS.md`，确认当前研究重心、目录边界和远程执行约束。
- 任何会落盘或提交远程任务的实验流程，先使用 `artifact-layout-manager` 输出 artifact plan
  和 `WRITE_SET`。
- 配置规则由 `artifact-layout-manager/references/experiment-config-contract.md` 拥有；
  leaf skill 不应通过本 skill 的 references 获取环境 schema 或 run config 规则。
- 环境可信和训练可信分开处理：环境验证不证明算法有效，训练结果也不能反推环境正确。
- Leaf skill 必须独立执行；不要要求它们先读取本 skill 的某个 Phase。
- 长流程通过 concrete artifacts 交接：JSON、JSONL、TSV、Markdown、日志路径和 index，而不是聊天记忆。

## 阶段路由

| 阶段 | 目标 | Owner skills |
| --- | --- | --- |
| Layout/Config | 建立或检查 result layout、config snapshots、index、context、metrics、audit、registry gate | `artifact-layout-manager` |
| Environment | 环境代码/API、环境验证、训练前工程 gate | `env-architect`, `env-validation-loop`, `env-trainability-gate` |
| Contract | 锁定 evaluator、指标、预算、seed、editable tuning surface 和环境依赖 | `training-contract` |
| Bridge | 把 plan/contract 转成可执行命令、sanity、queue manifest 和 remote submit | `drl-experiment-bridge` |
| Baseline/SB3 | PPO/SAC/TD3/DDPG 配置、VecEnv、Monitor、EvalCallback、seed 和公平比较 | `stable-baselines3-specialist` |
| Pilot | 短预算候选搜索、单假设、results.tsv、candidate promotion | `training-pilot-search` |
| Remote/Queue | 远程 GPU、tmux、队列、overnight、heartbeat | `remote-experiment-runner`, `training-queue`, `experiment-automation-manager` |
| Monitor | runtime health 与 training quality 分层监控 | `training-monitor`, `runtime-watchdog`, `training-quality-monitor` |
| Diagnosis | 失败分类、最小修复和 rerun 策略 | `failure-diagnosis`, `rl-eval-auditor` |
| Confirmation | 多 seed/full budget、baseline/candidate/ablation/cost/failure analysis | `training-confirmation` |
| Audit | evaluator immutability、metric、seed、episode evidence、integrity | `training-audit`, `rl-eval-auditor` |
| Registry/Claim | 注册可信数字并将结果转成 defensible claim | `verified-result-registry`, `training-result-to-claim` |

## 默认流程

```text
artifact-layout-manager
-> env-validation-loop / env-trainability-gate
-> training-contract
-> drl-experiment-bridge
-> remote-experiment-runner or training-queue
-> training-monitor
-> training-confirmation
-> training-audit
-> verified-result-registry
-> training-result-to-claim
```

短探索 run 可以从 `artifact-layout-manager` 的 quickrun gate 开始；它不能直接跳到 audit 或
claim。环境修改任务可以只使用 environment 相关 skills。单次远程状态检查可以只使用
`remote-experiment-runner`、`runtime-watchdog` 和 `training-monitor`。

## 跨 Skill 交接规则

需要跨 skill 衔接、artifact gate、automation gate 或 claim gate 时，读取
`references/integration-contract.md`。该文件只描述 phase transition，不拥有具体 schema。

具体 owner：

- Layout、WRITE_SET、verifier scripts、templates：`artifact-layout-manager`。
- Run config snapshots、environment preset vs algorithm config 边界：`artifact-layout-manager` 的
  `references/experiment-config-contract.md`。
- Failure taxonomy：`failure-diagnosis`。
- Environment verdicts：`env-validation-loop`。
- Monitor verdicts：`training-monitor`。
- Audit verdicts：`training-audit`。
- Registry fields：`verified-result-registry`.
- Claim verdicts：`training-result-to-claim`.

## 硬边界

- 不把算法实现放回 `gym_ocean/`。
- 不让实验执行流程修改 evaluator、success metric、environment ground truth、任务定义、
  termination 语义或 claim 数字来源。
- 不用本 skill 作为公共知识仓库；发现 leaf skill 依赖本 skill 的 Phase 描述时，迁回 owner skill。
- 不主动使用 subagent；如需隔离审计或并行角色，使用 `.agents/agents/` 的薄 role card。

## 参考

更完整的方法来源见 `references/method-extraction.md`。跨 skill gate 见
`references/integration-contract.md`。需要复查 ARIS、autoresearch、ResearchClaw 或 Arbor
来源时再读取，避免平时占用上下文。
