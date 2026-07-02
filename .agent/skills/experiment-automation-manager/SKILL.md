---
name: experiment-automation-manager
description: >-
  管理 Gym-Ocean 远程实验的 Codex automation / heartbeat 监控生命周期：
  为长训练、overnight queue、pilot/confirmation run 创建、更新、暂停或关闭只读监控；
  维护 AUTOMATION_STATE.json，串联 runtime-watchdog、training-quality-monitor 和 training-monitor。
---
# Gym-Ocean Experiment Automation Manager

## 治理元数据

```yaml
tier: formal
status: active
owner_agent: remote-ops-agent
tool_generated_artifacts:
  - "reports/AUTOMATION_STATE.json : algorithms/baseline/drl/train.py"
```


## 目标

Codex automation 只负责定时唤醒主线程，不是独立实验代理。每次唤醒后必须把判断交给
`training-monitor`，由 `runtime-watchdog` 和 `training-quality-monitor` 分层给出证据。

核心模型：

```text
automation = 闹钟
skills = 判断逻辑
artifacts = 记忆
verdict / stop condition = 刹车
```

## 触发条件

使用本 skill：

- 用户要求“监控实验”“创建 heartbeat”“overnight 盯训练”“定时检查远程 run”。
- 远程训练、队列、confirmation 或 pilot 预计超过 10-15 分钟。
- 需要查看、更新、暂停或关闭已有实验 automation。

不要使用本 skill：

- 只是手动查一次状态；直接用 `remote-experiment-runner` 和 monitor skills。
- 没有明确 `run_id`、server、result dir 或 remote log path。
- 监控任务需要改代码、改配置或启动新实验；先输出 `ENGINEERING_HANDOFF`。

## 必需输入

- `run_id`
- method/result dir：`algorithms/<method>/result/<run_id>/`
- server：`5090`、`ouc-server` 或 `2080ti`
- remote run id 或 remote log path
- 预期输出：`queue_state/`、`metrics/results_summary.json`、evaluation JSON/TSV 等
- 监控间隔和终止条件

缺少输入时，先从 `RUN_CONTEXT.json`、`EXPERIMENT_PRESET.md`、`metrics.json`、`index.json`、
`remote_runs/` 和远程 `.remote_runs/` 推断；仍无法确定时停止并请主 Codex 或用户补齐。

启动或更新 automation 前，`method/result dir` 必须已经符合 `artifact-layout-manager`
定义的标准训练目录。至少应存在 `EXPERIMENT_PRESET.md`、`commands.sh`、`metrics.json`、
`config/`、`RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、
`ENV_DEPENDENCIES.json`、`TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、`queue_manifest.yaml`、
`queue_state/queue_state.json`、`metrics/`、`reports/`、`audit/`、`claims/`、
`verified_results.jsonl` 和 `index.json`。缺失时先输出 layout backfill 需求，不创建
heartbeat/cron。

## 产物

每次检查必须追加：

```text
algorithms/<method>/result/<run_id>/reports/TRAINING_MONITOR.md
```

并更新：

```text
algorithms/<method>/result/<run_id>/reports/AUTOMATION_STATE.json
```

旧 run 没有 `reports/` 时，必须先 backfill 到标准 layout，或只读检查后输出
`INSPECT/BLOCKED`。不要再写旧式根目录 `TRAINING_MONITOR.md` 或 `AUTOMATION_STATE.json`。

`AUTOMATION_STATE.json` 最少包含：

```json
{
  "run_id": "...",
  "automation_kind": "heartbeat",
  "server": "...",
  "last_check_at": "...",
  "last_successful_check_at": "...",
  "consecutive_failures": 0,
  "last_decision": "WAIT",
  "last_log_size": 0,
  "last_result_mtime": null,
  "blocked_reason": null,
  "next_action": "check_again"
}
```

## 工作流

1. 读取 `RUN_CONTEXT.json`、`EXPERIMENT_PRESET.md`、`metrics.json`、`config/`、
   `TRAINING_CONTRACT.md`、`ENV_DEPENDENCIES.json` 和
   `reports/AUTOMATION_STATE.json`。
2. 确认 automation prompt 只读：不得启动新实验、同步代码、修改代码、修改配置、删除远程产物。
3. 用 `runtime-watchdog` 检查 SSH、tmux/session、GPU、log growth、queue/result 文件。
4. 用 `training-quality-monitor` 检查 reward/loss/eval/success_rate、NaN/Inf、plateau、发散。
5. 用 `training-monitor` 汇总为 `CONTINUE`、`WAIT`、`STOP`、`INSPECT` 或 `COMPLETED`。
6. 更新 `reports/TRAINING_MONITOR.md` 和 `reports/AUTOMATION_STATE.json`。
7. 若 `COMPLETED`，建议进入 result ingest、`verified-result-registry` 和 `training-audit`，并关闭 automation。
8. 若连续失败或阻塞，标记 `BLOCKED/INSPECT`，说明最后可读证据，暂停或关闭 automation。

## 决策规则

- `CONTINUE`：进程和学习信号健康；下次按稳定间隔检查。
- `WAIT`：训练太早或信号不足；保留当前或缩短间隔。
- `STOP`：OOM loop、进程死亡、日志长期停滞、反复 NaN/Inf、关键产物缺失。
- `INSPECT`：需要主 Codex 或用户判断，例如 success/reward 不一致、评估异常、证据缺口。
- `COMPLETED`：全部 job 完成且结果文件可读；停止监控并进入审计/claim 前置流程。

连续 3 次 SSH/权限/路径失败时，不要继续静默重试；写入 `blocked_reason` 并通知用户。

## Automation Prompt 要求

创建或更新 automation 时，prompt 必须包含：

- 只读监控范围。
- run/result/remote/log 路径。
- 使用 `training-monitor`，并分层调用 `runtime-watchdog` 与 `training-quality-monitor`。
- 每次检查追加 `reports/TRAINING_MONITOR.md` 并更新 `reports/AUTOMATION_STATE.json`。
- 禁止启动新实验、同步代码、改代码、改配置、改 evaluator、改 metric、改环境定义。
- `COMPLETED` 或 `BLOCKED` 时关闭或暂停本 automation。

不要在 prompt 中要求 automation 写正式 claim。claim 必须由 `verified-result-registry`、
`training-audit` 和 `training-result-to-claim` 处理。

## 硬规则

- 不为未批准的实验创建 automation。
- 不把 automation 当作研究决策者；它只能唤醒并执行只读检查。
- 不在 automation 中扩大预算、增加新方向或提交后续实验。
- 不隐藏 automation 自身失败；连续失败必须写入 `AUTOMATION_STATE.json`。
- 不用 automation 绕过 `WRITE_SET`。写入范围必须限于批准的 run result 目录。
- 不为非标准 artifact layout 的 run 创建 automation；先 backfill 或降级为手动只读检查。
