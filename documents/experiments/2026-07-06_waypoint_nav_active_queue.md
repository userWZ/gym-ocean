---
title: WaypointNav Active Queue Snapshot
version: 1.1.0
created: 2026-07-06
updated: 2026-07-07
author: Wang Zihao
status: draft
---

# WaypointNav Active Queue Snapshot

本文件是 `2026-07-05_waypoint_nav_all_config_training_queue.tsv` 的短线执行视图。
TSV 仍是完整队列来源；这里只记录当前恢复远程后最容易误判的活跃项。

## Monitor Verdict

当前 verdict: `READY_FOR_V4_PILOT` for experiment planning.

证据:

- `chain_long_fls_bridge` 已完成 seed11/12/13 eval20 confirmation。
- 三 seed success_rate = `0.80 / 0.55 / 0.45`，mean = `0.600`，std = `0.180`。
- failure split 为 20 个 `max_steps_exceeded` + 4 个 `attitude_exceeded`。
- 因此 v1 bridge 不能升级为 hard-FLS fine-tune 起点；允许创建 reward-only v4 candidate。
- v4 已通过 config contract 和 random rollout 20；main commit `d299267` 已推送并同步到 ouc-server，
  seed11 pilot 已在 GPU0 启动。

## Active Runs

| Run | Scenario | Current evidence | Verdict | Next action after SSH recovers |
| --- | --- | --- | --- | --- |
| `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge` | v1 270k/280k snapshot eval20 was `11/20`; 350k snapshot had visible `5/18` before SSH failure, max possible final `7/20`. | `INSPECT`, pilot fail below gate | Read final 350k eval files for completeness only; do not confirm, fine-tune, or launch another eval20 unless a later aligned best is substantially stronger. |
| `go_20260706_155112_ouc-server_wpn_chain_long_fls_bridge_v2_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v2` | Reward-only completion/time candidate. Visible trend improved to about 150k but remained long-episode and no eval evidence. | `WAIT/CONTINUE` if still running | Read latest train-time eval windows first; no eval20 until shorter completion-like behavior appears. |
| `go_20260706_161037_ouc-server_wpn_chain_long_fls_bridge_v2_flsbase_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v2` | FLS-base warm-start. 70k eval5 was `0/5`, with `3 attitude_exceeded` and `2 max_steps`; short episodes were instability, not success. | `WAIT/CONTINUE` if still running | Read latest windows only; do not evaluate from short-length signals unless failure reasons prove they are not attitude early-stops. |
| `go_20260706_165228_ouc-server_wpn_chain_long_fls_bridge_v3_flsbase_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v3` | Stability-first reward-only candidate. Visible 10k-40k eval reward improved `-2108 -> -882`, but length stayed long/high-variance. | `WAIT/CONTINUE` | Continue to at least 100k. If 100k shows stable improvement and fewer attitude failures, freeze eval5/eval10 before eval20. |
| `go_20260706_170331_ouc-server_eval_wpn_chain_long_fls_bridge_350k_s11_cpu` | v1 350k snapshot eval20 | CPU eval20 visible at `18/20`, `5/18` success, VecNormalize loaded from frozen snapshot. | `INSPECT` | Read `evaluation.json`, `episodes.tsv`, `metrics/results_summary.json`, media count, and failure split; result cannot exceed 270k/280k snapshot, so it is not a promotion trigger. |
| `go_20260707_034957_ouc-server_wpn_chain_long_fls_bridge_v4_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v4` | Reward-only candidate after full v1 confirmation failed; config contract passed, random rollout 20 passed; startup healthy on `main@d299267`, GPU0, output `algorithms/baseline/output/waypoint_nav/robustness/chain_long_fls_bridge_v4_sac_seed11_20260707_035001`. | `CONTINUE/WAIT` | Read-only monitor train-time eval, runtime health, and best/VecNormalize alignment. Gate is best eval20 `>=14/20`; no eval20, seed12/13, or hard-FLS fine-tune from heartbeat alone. |

## Recovery Order

1. Run `remote_experiment.py status ouc-server --remote-dir /disk1/all_users_sed/yangwj/gym-ocean --limit 12`.
2. Read the final v1 350k eval result files.
3. Tail v3 first; if it has reached 100k, inspect 50k-100k eval windows and best/VecNormalize timestamps.
4. Tail v2 and v2_flsbase only after v3, because v3 is the active stability-first candidate.
5. Update `2026-07-05_waypoint_nav_remote_dispatch.md` and the TSV queue only from readable remote evidence.

## Reward Decision Guard

`chain_long_fls_bridge_v4` is now allowed because the evidence is no longer partial: v1 failed full
seed11/12/13 confirmation and the dominant failure was max-step timeout with a smaller attitude tail.

v4 changes must stay in `reward_weights` / `reward_configs`; do not relax success, termination, evaluator,
observation, or action space. If v4 seed11 fails, inspect eval20 visual evidence and failure split before
creating any v5 or starting hard-FLS fine-tune.
