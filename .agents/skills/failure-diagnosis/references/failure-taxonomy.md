---
title: Failure Taxonomy (Canonical)
version: 1.0.0
created: 2026-05-13
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# Failure Taxonomy

失败必须结构化记录,不允许只写"训练失败"。所有 SKILL.md、guides、
`failure-diagnosis` skill 与 changelog 必须使用本表分类。

## 1. 五类失败

| 类型 | 例子 | 主要 skill | 默认动作 |
| --- | --- | --- | --- |
| `runtime` | SSH 失败、tmux 消失、GPU idle、OOM、stale log、磁盘满、import error | `runtime-watchdog` | 记录证据;必要时 stop / inspect / `ENGINEERING_HANDOFF` 修运行环境 |
| `training` | NaN/Inf、reward collapse、plateau、eval metric 长期不动、发散 | `training-quality-monitor` | 训练侧诊断;在 `editable tuning surface` 内 pilot tuning |
| `environment_definition` | API 不合规、space mismatch、reward 符号错误、termination 逻辑错误、success 条件不可达 | `env-architect` + `env-validation-loop` | 环境验证 verdict 标 `failed`,**禁止正式训练 claim**;先修环境再重新生成 `env_validation_id` |
| `rl_evaluation` | reward 高但 success 为 0、TD3/DDPG 异常一致、success 判定过严、evaluator 与 trainer 包装不一致 | `rl-eval-auditor` | 标 warning 或 inspect;视情况补 eval episode evidence 或降级 claim |
| `claim_integrity` | 数字无来源、seed cherry-pick、未注册 verified result、跨 env_validation_id 拼比 | `training-audit` + `training-result-to-claim` | claim verdict 降级为 `unsupported_due_to_integrity_concern` 或拒绝 claim |

## 2. 边界规则

- **一次失败可以同时属于多个类型**,记录时全部列出。例:OOM 导致训练崩溃 → `runtime`;
  崩溃后 result 文件被部分写入 → 同时 `claim_integrity`(数字不完整不能进 registry)。
- **`runtime` failure 不自动等于实验失败**。一次 SSH 失败 → 重试;连续 3 次失败 → automation
  写 `blocked_reason`,通知用户(参见 `training-monitor/references/monitor-verdicts.md` 的 `BLOCKED`)。
- **`environment_definition` failure 是最严重的**:它使所有引用该 env 的旧 run 都变成
  non-comparable。修复后必须 **重新生成 `env_validation_id`** 而不是覆盖旧 id。
- **`rl_evaluation` failure 单独成类**,因为它最容易被 reward / training loss 掩盖:
  reward 曲线漂亮但 success 永远 0 是 DRL 最常见 silent failure,必须独立审计。
- **`claim_integrity` failure 不允许沉默删除**:即便决定不写 claim,也要在
  `claims/CLAIMS_FROM_RESULTS.md` 留 `not_supported` / `unsupported_due_to_integrity_concern`
  记录,防止下次有人重新尝试同一份证据。

## 3. 记录格式

`reports/TRAINING_MONITOR.md` 与 `audit/EXPERIMENT_AUDIT.md` 推荐使用:

```text
Failure type: runtime | training | environment_definition | rl_evaluation | claim_integrity
Evidence:
  - <文件路径或日志行号>
  - <metric 值或异常 stack>
Affected artifacts:
  - <run_id 或 env_validation_id>
Action:
  - <下一步,例:ENGINEERING_HANDOFF / pilot tuning / 降级 claim verdict>
```

## 4. 用 verifier 卡死的失败

下列情况由 `verify_research_artifacts.py` 直接 FAIL,不依赖人工判断:

| 触发 | 归类 | mode |
| --- | --- | --- |
| 缺当前 verifier mode 的必需 artifact（如 quickrun 缺 `RUN_CONTEXT.json`，pilot 缺 contract/queue/metrics） | `runtime` + `claim_integrity` | 任意 mode |
| `ENV_DEPENDENCIES.json.validation_verdict ∈ {failed, exploratory_only}` 但 mode=confirmation/claim | `environment_definition` | confirmation, claim |
| `metrics/results_summary.json.status ∈ {planned, pending, not_started}` 但 mode=confirmation/claim | `claim_integrity` | confirmation, claim |
| 缺少 `EXPERIMENT_PRESET.md`、`commands.sh` 或 `config/` 快照但进入 pilot/confirmation/claim | `runtime` + `claim_integrity` | pilot, confirmation, claim |
| 环境 preset 含 PPO/SAC/seed/GPU/output/run_id 等训练字段 | `environment_definition` | 任意 |
| 算法 config 重新定义 `env`、`task_config`、`rewards` 等环境语义 | `training` + `environment_definition` | 任意 |
| `evaluations/` 为空但 mode=confirmation/claim | `claim_integrity` | confirmation, claim |
| `audit/EXPERIMENT_AUDIT.json.verdict ∈ {FAIL, FAILED, BLOCKED, REJECTED}` 但 mode=claim | `claim_integrity` | claim |
| `verified_results.jsonl` 任一行缺必需字段(`source_json_path` / `env_validation_id` 等) | `claim_integrity` | claim |
| quickrun run 出现非空 `verified_results.jsonl` | `claim_integrity`(范围 inflation) | quickrun |
| `AUTOMATION_STATE.consecutive_failures >= 3` | `runtime` | automation |
| `RUN_CONTEXT.json.mode != "exploratory_quickrun"` 但用 quickrun verify | `claim_integrity` | quickrun |
