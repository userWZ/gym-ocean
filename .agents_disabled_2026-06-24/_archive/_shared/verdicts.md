---
title: Verdict 词表 (Canonical)
version: 1.0.0
created: 2026-05-13
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# Verdict 词表

Gym-Ocean 研究流程的四类 verdict。所有 SKILL.md、guides 与 verifier 输出必须使用本表词汇,
不允许临时造词。

## 1. Environment Validation Verdict

写入 `analysis/env_validation/result/<env_validation_id>/audit/ENV_AUDIT.json`
与 `ENV_DEPENDENCIES.json.validation_verdict`。

| Verdict | 含义 | 对训练 run 的影响 |
| --- | --- | --- |
| `validated` | 完整通过,可支撑正式训练 claim | mode=pilot/confirmation/claim 均可 |
| `validated_with_warnings` | 通过但有 known warnings | 可跑训练,claim 必须披露 warning |
| `exploratory_only` | 不允许正式 claim | mode=confirmation/claim 时 verifier FAIL,只允许 quickrun/pilot |
| `failed` | 不允许作为训练结论依据 | 同 `exploratory_only`,且通常需要先修环境 |

## 2. Monitor Verdict (training-monitor / automation)

写入 `reports/TRAINING_MONITOR.md` 与 `reports/AUTOMATION_STATE.json.last_decision`。

| Verdict | 含义 |
| --- | --- |
| `CONTINUE` | 进程与学习信号健康,下次按稳定间隔检查 |
| `WAIT` | 信号不足或训练太早,缩短间隔再看 |
| `STOP` | NaN/Inf、反复发散、OOM loop、进程死、日志长期停滞 |
| `INSPECT` | 需要主 Codex 或用户判断(success/reward 不一致、评估异常、证据缺口) |
| `COMPLETED` | 全部 job 完成,进入 result ingest / audit |
| `BLOCKED` | automation 自身阻塞(SSH / 权限 / 路径连续失败),暂停或关闭 automation |

## 3. Audit Verdict

写入 `audit/EXPERIMENT_AUDIT.json.verdict` 与 `audit/ENV_AUDIT.json.verdict`。

| Verdict | 含义 | 对 claim 的影响 |
| --- | --- | --- |
| `PASS` | 无 blocking 问题 | 可写 claim |
| `WARN` 或 `PASS_WITH_WARNINGS` | 有非阻断 warning | 可写 claim,但 claim 范围需缩到 evidence scope |
| `FAIL` / `FAILED` | 严重完整性问题 | claim 必须降级为 `unsupported_due_to_integrity_concern` |
| `BLOCKED` | audit 无法完成(数据缺失等) | 同 FAIL |
| `REJECTED` | 设计或执行不可接受 | 同 FAIL |

verifier 在 `--mode claim` 时,`FAIL/FAILED/BLOCKED/REJECTED` 直接 FAIL。
其他未识别值给 WARN 但不阻塞。

## 4. Claim Verdict

写入 `claims/CLAIMS_FROM_RESULTS.md`。每条 claim 单独打 verdict。

| Verdict | 何时使用 |
| --- | --- |
| `supported` | claim 数字在 `verified_results.jsonl`,env_validation_id 是 `validated` 或 `validated_with_warnings`,audit PASS/WARN,多 seed,无 best-seed cherry-pick |
| `partially_supported` | 数字可信但 claim scope 超过实际 evidence(单 seed / 单任务 / 短预算) |
| `not_supported` | 数字可信但结果不支持 claim(metric 没有显著差异) |
| `unsupported_due_to_integrity_concern` | audit FAIL/BLOCKED 或字段缺失或字段级追溯失败 |
| `not_evaluable_yet` | 必要 evidence 尚未生成(verifier FAIL on `--mode claim`) |

## 5. Verifier Status

`verify_research_artifacts.py` 输出 `status` 字段的三档:

| Status | 含义 | shell 退出码 |
| --- | --- | --- |
| `PASS` | 无 failure 无 warning | 0 |
| `WARN` | 有 warning,无 failure | 0 |
| `FAIL` | 至少一条 failure | 1(可被 pipeline 卡断) |

## 6. 不允许的混用

- **不要把 monitor verdict 写进 claim verdict**(`STOP` 不是 `not_supported`)。
- **不要把 audit verdict 当 claim verdict**(audit `PASS` 不等于 claim `supported`,还需要数字在 registry 内)。
- **不要把 env validation verdict 写进 audit JSON**(env verdict 在 `ENV_AUDIT.json` 与 `ENV_DEPENDENCIES.json`,不在 `EXPERIMENT_AUDIT.json`)。
- **不要发明 `partial_pass` / `accepted_with_caveats` 等表外词汇**。

## 7. 跨 env_validation_id 比较规则

`verified_results.jsonl` 中的数字钉死在一个 `env_validation_id` 上。

- **同 `env_validation_id`** 内的数字:可直接比较(同 scenario / 同 reward / 同 termination)。
- **跨 `env_validation_id`** 比较:必须先在两份 `ENV_CONTEXT.json` 之间显式声明
  "哪些字段允许变(地形难度 / 海流强度),哪些不允许变(reward 函数 / success 条件)";
  若涉及 reward / termination / success / observation space 变化,**默认不可比**,
  claim verdict 应为 `partially_supported` 并披露环境变化。
