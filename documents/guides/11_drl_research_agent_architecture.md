---
title: Gym-Ocean DRL 工程研究 Agent 架构
version: 1.0.0
created: 2026-04-22
updated: 2026-04-25
author: Wang Zihao
status: draft
---

# Gym-Ocean DRL 工程研究 Agent 架构

本文定义 Gym-Ocean 中面向深度强化学习工程研究的 skill-first agent / artifact
体系。它不是单纯的训练脚本约定，而是一套完整的研究证据
基础设施：Gym-Ocean 同时是一个 **Gymnasium 环境仓库** 和一个 **DRL 算法实验仓库**，
因此任何算法训练结论都必须先回答两个问题：

1. 任务环境是否正确、稳定、可解释、可训练。
2. 训练实验是否在固定 evaluator、固定环境版本、固定指标下产生了可追溯证据。

核心原则：

```text
环境验证先于训练结论。
pilot 只负责发现候选，不能直接支撑正式 claim。
所有 claim 数字必须能追溯到 env validation、run context、episode evidence 和 verified result。
```

## 1. 项目边界

Gym-Ocean 当前分支遵守以下边界：

- `gym_ocean/` 只承载环境、Gym 接口、车辆、海流、地形、观测、奖励和通用基础能力。
- `algorithms/` 承载训练、评估、算法实现和实验入口。
- 训练产物写入 `algorithms/<method>/output/`。
- 评估、结果、分析、审计和 claim 写入 `algorithms/<method>/result/<run_id>/`。
- 环境验证结果不属于某个算法，写入 `analysis/env_validation/result/<env_validation_id>/`。

本文覆盖：

- `algorithms/baseline/`：PPO、SAC、TD3、DDPG 等基础 DRL baseline。
- `algorithms/safe_rl/`：带 cost/constraint 的安全强化学习。
- `algorithms/residual_rl/`：残差策略、经典控制 + RL 组合。
- `algorithms/pinn/`：与 AUV 动力学、数据驱动模型或辅助训练相关的模型验证。
- 未来新增 DRL 方法。

## 2. 双轨 Evidence Pipeline

DRL 工程研究必须分成两条互相依赖的证据轨道。

### 2.1 Environment Track

Environment Track 证明任务环境可被训练实验引用。它不证明某个算法有效，只证明环境
本身满足最低研究可信度。

标准阶段：

```text
env contract
  -> API / config preflight
  -> physics and safety invariants
  -> reward / termination / success audit
  -> random policy rollout
  -> trainability smoke
  -> env validation verdict
```

环境验证必须检查：

- Gymnasium API：`reset` 返回 `(obs, info)`，`step` 返回
  `(obs, reward, terminated, truncated, info)`。
- Space 合规：`observation_space.contains(obs)` 和 `action_space.contains(action)`。
- 配置可加载：scenario YAML、defaults、任务配置、传感器、奖励配置都可解析。
- 确定性：固定 seed 下初始状态、路径/轨迹/目标、障碍物、海流关键摘要可复现。
- 物理边界：位置、速度、姿态、深度、地形边界、海流值域不出现明显非物理值。
- 安全机制：碰撞、姿态限制、越界、能量/cost 计算和 termination reason 可解释。
- 奖励机制：reward components 可拆解，符号和尺度与任务目标一致。
- Success condition：成功判定与任务目标一致，不能只由 reward 间接推断。
- Random policy rollout：记录 reward、length、termination reason、collision、success 分布。
- Trainability smoke：新建或修改任务必须短预算运行 PPO/SAC smoke，证明不是明显不可学或管线损坏。

环境验证输出 verdict：

| Verdict | 含义 |
| --- | --- |
| `validated` | 可以支撑正式训练实验和方法比较。 |
| `validated_with_warnings` | 可以跑训练，但 claim 必须披露 warning。 |
| `exploratory_only` | 只允许调试和 pilot，不允许正式方法 claim。 |
| `failed` | 不允许作为训练结论依据。 |

### 2.2 Training Track

Training Track 只在明确引用 Environment Track 结果后才进入正式训练。

标准阶段：

```text
training contract
  -> experiment bridge
  -> execution preflight
  -> sanity run
  -> baseline
  -> pilot tuning
  -> confirmation
  -> ablation
  -> audit
  -> result-to-claim
```

训练实验必须依赖一个明确的 `env_validation_id` 或环境验证状态。若环境未验证，
训练 run 必须标记为 `exploratory`，不得支撑正式算法 claim。

Training Track 允许自动 agent 在 contract 范围内执行 DRL 调参 pilot，例如：

- learning rate、batch size、n_steps、buffer size、entropy coefficient。
- reward scale、normalization、action noise。
- seed 扩展、短预算阶段配置。

Training Track 禁止自动 agent 修改：

- evaluator。
- success metric。
- environment ground truth。
- 任务定义和 termination 语义。
- claim 数字来源。
- 已冻结的环境配置与验证证据。

## 3. Artifact Layout

### 3.1 环境验证目录

环境验证结果使用独立目录，避免混入算法训练结果：

```text
analysis/env_validation/result/<env_validation_id>/
├── ENV_CONTEXT.json
├── ENV_CONTRACT.md
├── config_snapshot/
├── rollout_checks/
│   ├── random_policy_summary.json
│   └── random_policy_episodes.tsv
├── trainability_smoke/
│   ├── results_summary.json
│   ├── ppo_smoke/
│   └── sac_smoke/
├── metrics/
│   ├── env_validation_summary.json
│   └── env_validation_summary.tsv
├── reports/
│   ├── ENV_VALIDATION_REPORT.md
│   ├── REWARD_TERMINATION_AUDIT.md
│   └── TRAINABILITY_REPORT.md
├── audit/
│   ├── ENV_AUDIT.json
│   └── invariant_checks.json
└── index.json
```

`ENV_CONTEXT.json` 记录环境身份：

```json
{
  "env_validation_id": "env_path_following_hard_20260422_a13f9c",
  "task": "path_following",
  "scenario": "path_following/benchmarks/hard_current_obstacles",
  "env_class": "gym_ocean.envs.path_following.env.PathFollowingEnv",
  "gym_id": "Ocean-PathFollowing-v0",
  "config_paths": ["gym_ocean/config/path_following/benchmarks/hard_current_obstacles.yaml"],
  "config_hashes": {"hard_current_obstacles.yaml": "sha256:..."},
  "seed_policy": {"validation_seeds": [0, 1, 2], "trainability_seeds": [0]},
  "created_at": "2026-04-22T00:00:00+08:00"
}
```

`ENV_CONTRACT.md` 必须说明：

- 任务目标。
- observation/action space 语义。
- reward components。
- termination/truncation reasons。
- success condition。
- 物理/安全不变量。
- random policy 期望范围。
- trainability smoke 预算和通过标准。

### 3.2 训练结果目录

训练结果仍按方法归属：

```text
algorithms/<method>/result/<run_id>/
├── RUN_CONTEXT.json
├── METHOD_CONTEXT.json
├── ENV_DEPENDENCIES.json
├── TRAINING_CONTRACT.md
├── EXPERIMENT_PLAN.md
├── queue_manifest.yaml
├── queue_state/
├── remote_runs/
├── evaluations/
├── metrics/
├── reports/
├── audit/
├── claims/
├── verified_results.jsonl
└── index.json
```

训练产物本体仍写入：

```text
algorithms/<method>/output/
```

`result/<run_id>/` 只保存评估、摘要、索引和证据指针。大模型、checkpoint、完整
TensorBoard、视频和长轨迹不默认复制进 result 目录，而是通过 artifact 指针引用。

## 4. Required Machine Interfaces

### 4.1 `ENV_DEPENDENCIES.json`

每个训练 run 必须声明依赖的环境验证状态：

```json
{
  "env_validation_id": "env_path_following_hard_20260422_a13f9c",
  "validation_verdict": "validated_with_warnings",
  "scenario": "path_following/benchmarks/hard_current_obstacles",
  "env_class": "gym_ocean.envs.path_following.env.PathFollowingEnv",
  "config_paths": ["gym_ocean/config/path_following/benchmarks/hard_current_obstacles.yaml"],
  "config_hashes": {"hard_current_obstacles.yaml": "sha256:..."},
  "trainability_smoke_passed": true,
  "known_warnings": [
    "SAC reaches positive reward but success_rate may remain 0 under strict goal threshold"
  ]
}
```

### 4.2 `RUN_CONTEXT.json`

记录训练 run 的执行上下文：

```json
{
  "run_id": "baseline_path_following_hard_pilot_20260422_a13f9c",
  "method_family": "baseline",
  "worktree": "gym_ocean",
  "branch": "main",
  "git_commit": "...",
  "git_dirty": true,
  "servers": ["ouc-server", "5090"],
  "algorithms": ["ppo", "sac", "td3", "ddpg"],
  "scenarios": ["path_following/benchmarks/hard_current_obstacles"],
  "timesteps": 150000,
  "eval_episodes": 5,
  "seed_policy": {"pilot": [42], "confirmation": [0, 1, 2]},
  "primary_metric": "success_rate",
  "secondary_metrics": ["mean_reward", "mean_length", "wall_clock_sec"]
}
```

### 4.3 `METHOD_CONTEXT.json`

记录方法身份。不同算法族可以有不同字段，但必须有共同入口：

```json
{
  "method_family": "safe_rl",
  "algorithm": "ppo_lagrangian",
  "framework": "omnisafe",
  "train_entrypoint": "algorithms/safe_rl/train.py",
  "evaluate_entrypoint": "algorithms/safe_rl/evaluate.py",
  "method_specific_config": {
    "cost_limit": 25,
    "safety_metric": "collision_rate"
  }
}
```

### 4.4 `metrics/results_summary.json`

必须包含 episode-level 和 aggregate-level 证据：

```json
{
  "run_id": "baseline_path_following_hard_pilot_20260422_a13f9c",
  "jobs": [
    {
      "job_id": 1,
      "algo": "sac",
      "scenario": "path_following/benchmarks/hard_current_obstacles",
      "seed": 42,
      "status": "success",
      "mean_reward": 890.48,
      "std_reward": 159.44,
      "success_rate": 0.0,
      "mean_length": 638.6,
      "episodes_file": "evaluations/job_001/episodes.tsv",
      "training_curve_file": "metrics/curves/job_001_scalars.json"
    }
  ],
  "aggregate": {
    "best_by_success_rate": "sac",
    "best_by_mean_reward": "sac",
    "jobs_failed": 0
  }
}
```

### 4.5 `verified_results.jsonl`

所有可写入 claim 的数字必须先进入 verified registry。每行一个数字：

```json
{"id":"metric_001","run_id":"baseline_path_following_hard_pilot_20260422_a13f9c","env_validation_id":"env_path_following_hard_20260422_a13f9c","method":"baseline","algo":"sac","scenario":"path_following/benchmarks/hard_current_obstacles","seed":42,"metric":"mean_reward","value":890.4833505007476,"direction":"higher_is_better","source_file":"metrics/results_summary.json","source_json_path":"$.jobs[?algo=='sac'].mean_reward","commit":"...","config_hash":"sha256:...","verified_at":"2026-04-22T00:00:00+08:00"}
```

`claims/CLAIMS_FROM_RESULTS.md` 只能引用 `verified_results.jsonl` 中存在的数字。
如果数字未注册，claim verdict 必须是 `not_evaluable_yet` 或 `unsupported_due_to_integrity_concern`。

### 4.6 `reports/TRAINING_MONITOR.md`

每次远程监控必须追加记录：

```markdown
## 2026-04-22T00:00:00+08:00 run_id/job_id

Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED

Evidence:
- Runtime: tmux/session/GPU/log growth/result files
- Training: reward/loss/eval/success_rate/NaN
- Paths: run.log, queue_state, results_summary

Action:
- Continue monitoring / stop run / inspect failure / ingest results
```

## 5. Skill-First 调用模型

Gym-Ocean 的默认协作机制是 **skills 为主，subagents 为显式请求时的可选 prompt cards**。

- `.agents/skills/*/SKILL.md` 是稳定触发入口，用于承载默认工作流、硬规则和产物约定。
- `.agents/subagents/*.md` 不自动触发，也不替代 skill；只有用户明确要求 subagent/并行代理时才作为 delegation prompt 使用。
- 主 agent 在没有明确 subagent 请求时，直接读取相关 skills 并完成任务。
- 长时间远程监控优先由 `training-monitor`、`runtime-watchdog`、`training-quality-monitor` 等 skills 驱动；automation 只负责定时唤醒主线程。

Skills 负责流程纪律，不负责自动拥有副作用权限。

本设计重点参考
`https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep` 的 ARIS 思路，但落地时
收敛为 Gym-Ocean 的 skill-first 规则：

- Markdown skills 是默认工作流入口，避免把关键流程藏在临时 prompt 中。
- 长流程必须有 visible checklist / tracker，避免睡眠式或远程运行中断后丢状态。
- 跨 skill 的关键衔接必须有 integration contract：activation predicate、canonical helper、
  concrete artifact、backfill path 和 verifier。
- 独立审计只读取 raw artifacts，不依赖执行者总结。

Gym-Ocean 对应的本地 reference 为
`.agents/skills/training-research-loop/references/integration-contract.md`。

### 5.1 Core Skills

| Skill | 职责 |
| --- | --- |
| `training-research-loop` | DRL 双轨总入口，协调环境验证与训练研究。 |
| `training-contract` | 冻结 evaluator、metric、budget、seed、可改文件和 rollback。 |
| `training-queue` | 多 job、多 seed、多配置、远程队列状态持久化。 |
| `training-audit` | 审计 evaluator、metric、seed、结果和 claim 范围。 |
| `training-result-to-claim` | 将结果降级成可防守 claim。 |

### 5.2 DRL 专用 Skills

| Skill | 职责 |
| --- | --- |
| `env-validation-loop` | 环境验证总流程。 |
| `env-trainability-gate` | random rollout + PPO/SAC 短训 smoke。 |
| `drl-experiment-bridge` | 将 plan 转为 argparse/config/queue/sanity/remote submit。 |
| `runtime-watchdog` | SSH、tmux、GPU、log 增长、result 文件增长。 |
| `training-quality-monitor` | reward、loss、eval、NaN、plateau、发散。 |
| `failure-diagnosis` | 将失败归类为 runtime/training/environment/claim integrity。 |
| `rl-eval-auditor` | success、termination、reward、evaluation JSON 一致性审计。 |
| `stable-baselines3-specialist` | PPO/SAC/TD3/DDPG、VecEnv、action noise、EvalCallback、seed。 |
| `verified-result-registry` | 注册 claim 可引用数字。 |
| `artifact-layout-manager` | 初始化 result layout、更新 `index.json`、重建 registry。 |

### 5.3 Gym-Ocean 工程 Skills

| Skill | 触发条件 |
| --- | --- |
| `env_architect` | 新建或修改 `gym_ocean/envs/` 任务环境。 |
| `tdd_guardian` | 修改核心环境、车辆、组件或测试覆盖不足。 |
| `yaml_master` | 新增或修改 `gym_ocean/config/` YAML preset。 |
| `remote-experiment-runner` | 远程 GPU、SSH、tmux、多 worktree 同步。 |

## 6. Subagents

Subagents 不替代主 agent，也不是默认自动化入口。它们只在用户明确要求
subagent/并行代理，且任务确实需要独立判断、并行只读或隔离执行时使用。

默认映射规则：

- 需要稳定触发、默认执行、维护产物：写成 skill。
- 需要独立审计、并行规划、隔离执行：可使用 subagent prompt card。
- 已有同名 skill 时，subagent 只作为该 skill 的可选 delegation 形态，不再重复承载流程规则。

| Prompt card | 类型 | 默认权限 | 仅在用户明确要求 subagent/并行代理时使用 |
| --- | --- | --- | --- |
| `training-experiment-planner` | Planner | 写计划，不执行 | 新研究问题或 claim 不清楚。 |
| `env-benchmark-designer` | Planner | 写环境验证矩阵 | 新任务、困难场景、课程任务。 |
| `ablation-designer` | Planner | 写消融矩阵 | pilot winner 或候选方法出现。 |
| `runtime-watchdog` | Read-only | 只读 SSH/log/GPU/state | 多远程 run 或 heartbeat 监控。 |
| `training-monitor` | Read-only | 汇总 runtime 与 quality evidence | 多 job 训练健康判断。 |
| `training-quality-monitor` | Read-only | 只读 metric/log/curve | 判断训练质量。 |
| `env-integrity-auditor` | Read-only | 只读 env/config/test/result | claim 引用新环境前。 |
| `eval-integrity-auditor` | Read-only | 只读 eval/log/result | 训练完整性独立审计。 |
| `result-claim-judge` | Read-only | 只读 audit/verified result | 写论文或报告结论前。 |
| `pilot-tuning-runner` | Executor | 受限执行 | 隔离 worktree、明确 GPU、预算、可改文件后。 |
| `pilot-search-runner` | Executor | Legacy alias | 旧提示兼容；新任务优先 `pilot-tuning-runner`。 |

Executor subagent 必须有：

- worktree。
- editable files。
- immutable files。
- max budget。
- server/GPU。
- keep/revert policy。
- failure logging path。

## 7. Automation

Automation 只负责定时唤醒主线程，不是独立研究智能体。

创建 automation 的条件：

- 远程训练预计超过 10-15 分钟。
- 有明确 `run_id`、server、GPU、result dir。
- heartbeat prompt 明确禁止启动新实验。

Heartbeat 必须检查：

- `remote_experiment status`。
- `run.log` 尾部。
- `queue_state/`。
- `metrics/results_summary.json` 或 worker TSV。
- GPU util/memory。
- OOM、NaN、Traceback、stale log、missing result。

Heartbeat 必须停止的条件：

- 全部完成：写 summary，更新 `TRAINING_MONITOR.md`，删除 automation。
- 明确失败：通知用户，保留证据，删除或改成 repair heartbeat。
- 当前环境无 SSH 权限：通知用户并删除 automation，避免重复无效检查。

## 8. Failure Taxonomy

失败必须结构化记录，不允许只写“训练失败”。

| 类型 | 例子 | 默认动作 |
| --- | --- | --- |
| Runtime failure | SSH 失败、tmux 消失、GPU idle、OOM、stale log | watchdog 记录，必要时 stop/inspect。 |
| Training failure | NaN/Inf、reward collapse、plateau、eval metric 异常 | training monitor 诊断，必要时 pilot tuning。 |
| Environment definition failure | API 不合规、space mismatch、reward 符号错误、termination 错误 | env validation failed，禁止正式训练 claim。 |
| RL evaluation failure | reward 高但 success 为 0、success 判定过严、TD3/DDPG 异常一致 | rl-eval-auditor 标记 warning/inspect。 |
| Claim integrity failure | 数字无来源、seed cherry-pick、未注册 verified result | result-to-claim 降级或拒绝 claim。 |

## 9. Repair And Tuning Policy

允许自动修复：

- import、argparse、路径、目录创建。
- YAML 加载和覆盖路径。
- result JSON/TSV 写盘。
- remote env PATH、PYTHONPATH、tmux 启动。
- 明显的 logging / artifact index 缺失。

允许自动 pilot tuning，但必须在 contract 中声明：

- learning rate。
- batch size。
- PPO `n_steps` / `n_epochs`。
- SAC/TD3/DDPG buffer、learning starts、action noise。
- reward scale 或 normalization。
- seed 扩展。

禁止自动修改：

- evaluator。
- success metric。
- environment ground truth。
- 任务定义、termination、truncation、reward 真义。
- 旧 baseline 的比较口径。
- claim 中已注册数字。

## 10. Cross-Worktree Sync

多个本地和远程 worktree 必须共享规范，但不共享所有大产物。

应同步：

```text
.agents/skills/
.agents/subagents/
.agents/research_state/schema/
.agents/research_state/templates/
.agents/research_state/tools/
documents/guides/
scripts/remote_gpu/
algorithms/<method>/run_*.py
```

不默认同步：

```text
algorithms/*/output/
algorithms/*/result/*/remote_runs/long_logs
large checkpoints
full TensorBoard event files
videos
full trajectories
```

跨 worktree 读取实验结果时应按 `run_id` 拉取轻量摘要：

- `index.json`
- `RUN_CONTEXT.json`
- `ENV_DEPENDENCIES.json`
- `metrics/results_summary.json`
- `verified_results.jsonl`
- `audit/EXPERIMENT_AUDIT.json`
- `claims/CLAIMS_FROM_RESULTS.md`

## 11. Result-To-Claim Rules

训练结果的 claim verdict 只能是：

- `supported`
- `partially_supported`
- `not_supported`
- `unsupported_due_to_integrity_concern`
- `not_evaluable_yet`

正式 claim 必须满足：

1. 环境验证不是 `failed` 或 `exploratory_only`。
2. evaluator、metric、success condition 未漂移。
3. baseline first。
4. confirmation 使用足够 seeds，不能只报告 best seed。
5. claim 数字进入 `verified_results.jsonl`。
6. audit 未发现 blocking integrity concern。

示例：

```text
可接受：在 seed=42 的 hard path-following pilot 中，SAC 的 mean_reward 高于 PPO/TD3/DDPG，
但 success_rate 仍为 0，因此该结果只支持“候选优先级”，不支持“任务已解决”。

不可接受：SAC robustly solves hard path-following。
```

## 12. Recommended Rollout

后续实现按以下顺序推进：

1. 落地环境验证 layout 和 `env-validation-loop` 文档/模板。
2. 让 baseline run 写入新训练 result layout。
3. 增加 `verified-result-registry`，把现有 TSV/JSON 指标注册成可信数字。
4. 增加 `runtime-watchdog` 与 `training-quality-monitor` 的监控记录。
5. 迁移 `safe_rl`、`residual_rl`、`pinn`。
6. 增加跨 worktree `run_registry` 重建工具。

第一版实现时可以只强制 `Episode+Curve` 证据粒度；视频、完整轨迹和可视化失败案例作为
后续扩展，不作为 V1 阻塞项。
