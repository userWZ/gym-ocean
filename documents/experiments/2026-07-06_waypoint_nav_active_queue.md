---
title: WaypointNav Active Queue Snapshot
version: 1.0.0
created: 2026-07-06
updated: 2026-07-06
author: Wang Zihao
status: draft
---

# WaypointNav Active Queue Snapshot

本文件是 `2026-07-05_waypoint_nav_all_config_training_queue.tsv` 的短线执行视图。
TSV 仍是完整队列来源；这里只记录当前恢复远程后最容易误判的活跃项。

## Monitor Verdict

当前 verdict: `INSPECT/BLOCKED` for monitor chain, not for training.

证据:

- `ouc-server` 连续返回 `Connection closed by 111.228.32.202 port 6000`。
- `5090` 也关闭 SSH。
- `2080ti` 可检查环境，但只适合 sanity，不承接当前 4-waypoint/FLS bridge 长训练。
- 因此不能确认远程训练是否完成、崩溃或继续；禁止据此启动新实验或修改 reward。

## Active Runs

| Run | Scenario | Current evidence | Verdict | Next action after SSH recovers |
| --- | --- | --- | --- | --- |
| `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge` | v1 270k/280k snapshot eval20 was `11/20`; 350k snapshot had visible `5/18` before SSH failure, max possible final `7/20`. | `INSPECT`, pilot fail below gate | Read final 350k eval files for completeness only; do not confirm, fine-tune, or launch another eval20 unless a later aligned best is substantially stronger. |
| `go_20260706_155112_ouc-server_wpn_chain_long_fls_bridge_v2_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v2` | Reward-only completion/time candidate. Visible trend improved to about 150k but remained long-episode and no eval evidence. | `WAIT/CONTINUE` if still running | Read latest train-time eval windows first; no eval20 until shorter completion-like behavior appears. |
| `go_20260706_161037_ouc-server_wpn_chain_long_fls_bridge_v2_flsbase_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v2` | FLS-base warm-start. 70k eval5 was `0/5`, with `3 attitude_exceeded` and `2 max_steps`; short episodes were instability, not success. | `WAIT/CONTINUE` if still running | Read latest windows only; do not evaluate from short-length signals unless failure reasons prove they are not attitude early-stops. |
| `go_20260706_165228_ouc-server_wpn_chain_long_fls_bridge_v3_flsbase_s11_sac` | `waypoint_nav/robustness/chain_long_fls_bridge_v3` | Stability-first reward-only candidate. Visible 10k-40k eval reward improved `-2108 -> -882`, but length stayed long/high-variance. | `WAIT/CONTINUE` | Continue to at least 100k. If 100k shows stable improvement and fewer attitude failures, freeze eval5/eval10 before eval20. |
| `go_20260706_170331_ouc-server_eval_wpn_chain_long_fls_bridge_350k_s11_cpu` | v1 350k snapshot eval20 | CPU eval20 visible at `18/20`, `5/18` success, VecNormalize loaded from frozen snapshot. | `INSPECT` | Read `evaluation.json`, `episodes.tsv`, `metrics/results_summary.json`, media count, and failure split; result cannot exceed 270k/280k snapshot, so it is not a promotion trigger. |

## Recovery Order

1. Run `remote_experiment.py status ouc-server --remote-dir /disk1/all_users_sed/yangwj/gym-ocean --limit 12`.
2. Read the final v1 350k eval result files.
3. Tail v3 first; if it has reached 100k, inspect 50k-100k eval windows and best/VecNormalize timestamps.
4. Tail v2 and v2_flsbase only after v3, because v3 is the active stability-first candidate.
5. Update `2026-07-05_waypoint_nav_remote_dispatch.md` and the TSV queue only from readable remote evidence.

## Reward Decision Guard

Do not create `chain_long_fls_bridge_v4` from the current partial evidence alone.

Create v4 only if readable v3 evidence shows one of these:

- attitude failures still dominate after 100k: reduce control saturation / pitch drive further or inspect vehicle-control dynamics;
- stable but long/full-length episodes dominate: restore arrival pressure while preserving early attitude guard;
- reward improves but success remains zero with high dense credit: reduce non-completing dense reward and strengthen later-leg completion.

All reward changes must stay in `reward_weights` / `reward_configs` unless a separate environment bug is proven. Do not relax success, termination, or evaluator.
