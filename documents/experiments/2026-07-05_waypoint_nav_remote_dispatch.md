---
title: WaypointNav 远程训练调度记录
version: 1.0.0
created: 2026-07-05
updated: 2026-07-06
author: Wang Zihao
status: draft
---

# WaypointNav 远程训练调度记录

## 本轮上下文

- Campaign plan: `documents/experiments/2026-07-05_waypoint_nav_all_config_training_plan.md`
- Training queue: `documents/experiments/2026-07-05_waypoint_nav_all_config_training_queue.tsv`
- Env preflight id: `2026-07-05_waypoint_nav_all_config_preflight`
- Remote code commit: `b91e567`
- Primary host: `ouc-server`
- 5090 status: SSH 当前被远端关闭，暂不用于第一波训练。
- Config audit: 当前远程命令均通过 `--scenario waypoint_nav/...` 选择
  `gym_ocean/config/waypoint_nav/` 下的 preset；2 waypoint run 只作 diagnostic，不作为主任务有效模型证据。

## 第一波 pilot

2026-07-05 00:28:33 +0800 发起第一波 3 个远程 SAC pilot。

| Job | Scenario | Host | GPU | Timesteps | Remote run id | Initial monitor |
| --- | --- | --- | ---: | ---: | --- | --- |
| `pilot_obstacle_sparse_static_s11` | `waypoint_nav/robustness/obstacle_sparse_static` | `ouc-server` | 0 | 500000 | `go_20260705_002833_ouc-server_wpn_obstacle_sparse_static_sac_s11` | `CONTINUE`: tmux 存在，45 维 FLS 模型启动，rollout 日志已增长 |
| `pilot_medium_dense_s11` | `waypoint_nav/trainability/medium_reward_dense_v1` | `ouc-server` | 1 | 300000 | `go_20260705_002833_ouc-server_wpn_medium_dense_sac_s11` | `CONTINUE`: tmux 存在，21 维 no-FLS 模型启动 |
| `pilot_chain_long_s11` | `waypoint_nav/robustness/chain_long` | `ouc-server` | 2 | 600000 | `go_20260705_002833_ouc-server_wpn_chain_long_sac_s11` | `CONTINUE`: tmux 存在，21 维 no-FLS 模型启动，并加载 medium dense 预训练模型 |

## 第二波补位 pilot

2026-07-05 00:31:42 +0800，确认 `ouc-server` GPU 3 空闲后补发一个三航点 no-FLS reward 对齐候选。

| Job | Scenario | Host | GPU | Timesteps | Remote run id | Initial monitor |
| --- | --- | --- | ---: | ---: | --- | --- |
| `pilot_medium_success_aligned_s11` | `waypoint_nav/trainability/medium_reward_success_aligned_v2` | `ouc-server` | 3 | 300000 | `go_20260705_003142_ouc-server_wpn_medium_success_aligned_sac_s11` | `CONTINUE`: tmux 存在，21 维 no-FLS 模型启动 |

## 轻量节点补充 pilot

2026-07-05 00:36:12 +0800，确认 `2080ti` GPU 空闲后，只补发最轻量的 default 两航点基础配置。复杂任务仍留给 `ouc-server` / `5090`。

| Job | Scenario | Host | GPU | Timesteps | Remote run id | Initial monitor |
| --- | --- | --- | ---: | ---: | --- | --- |
| `pilot_default_s11` | `waypoint_nav/default` | `2080ti` | 0 | 250000 | `go_20260705_003612_2080ti_wpn_default_sac_s11` | `CONTINUE`: tmux 存在，21 维 no-FLS 模型启动，rollout 日志已增长 |

## 监控命令

```bash
python3 scripts/remote_gpu/remote_experiment.py status ouc-server
python3 scripts/remote_gpu/remote_experiment.py tail ouc-server go_20260705_002833_ouc-server_wpn_obstacle_sparse_static_sac_s11
python3 scripts/remote_gpu/remote_experiment.py tail ouc-server go_20260705_002833_ouc-server_wpn_medium_dense_sac_s11
python3 scripts/remote_gpu/remote_experiment.py tail ouc-server go_20260705_002833_ouc-server_wpn_chain_long_sac_s11
python3 scripts/remote_gpu/remote_experiment.py tail ouc-server go_20260705_003142_ouc-server_wpn_medium_success_aligned_sac_s11
python3 scripts/remote_gpu/remote_experiment.py tail 2080ti go_20260705_003612_2080ti_wpn_default_sac_s11
```

## 配置复核：2 waypoint 降级为诊断

2026-07-05 复核 `gym_ocean/config/waypoint_nav/` 与 `WaypointNavEnv` 实现后确认：

- 训练和评估命令通过 `--scenario waypoint_nav/...` 选择配置，运行时由 `gym_ocean.config.compose_config()` 合成 YAML。
- `WaypointNavEnv` 使用 `waypoints[0]` 作为出生点，`n_waypoints=2` 实际只有 1 个目标腿段。
- 后续不再启动新的 `n_waypoints=2` 训练；`default/easy/current_moderate/current_rough/terrain_slope` 在队列中标记为 `skipped_too_simple_one_target_leg`。
- 已完成或正在运行的 2 waypoint run 只保留为配置链路、终止条件、传感器或单轴鲁棒性诊断，不作为“可用 waypoint_nav 主模型”的证据。
- 主训练和 confirmation 继续聚焦 `n_waypoints>=3`：`medium*`、`chain_long`、`hard`。

## 监控快照

### 2026-07-05 00:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, GPU 1, commit `b91e567` | 10000 steps eval reward `-1482.75 +/- 1177.43`, eval length `2471.30 +/- 930.42`, best model saved | clean: no Traceback/OOM/NaN/Inf |
| `pilot_chain_long_s11` | running, GPU 2, commit `b91e567` | 10000 steps eval reward `220.86 +/- 231.59`, eval length `2013.40 +/- 1281.40`, 14008 total steps observed, best model saved | clean: no Traceback/OOM/NaN/Inf |
| `pilot_obstacle_sparse_static_s11` | running, GPU 0, commit `b91e567` | 20000 steps eval reward `914.53 +/- 276.78`, eval length `166.80 +/- 181.06`, 23374 total steps observed, best model saved | clean: no Traceback/OOM/NaN/Inf |
| `pilot_medium_success_aligned_s11` | running, GPU 3, commit `b91e567` | 10000 steps eval reward `-629.91 +/- 336.08`, eval length `1383.50 +/- 665.34`, best model saved | clean: no Traceback/OOM/NaN/Inf |

Notes:

- `ouc-server` GPUs 0/1/2/3 are all occupied by current campaign jobs.
- No run has finished yet; 20 episode evaluation is not started.
- `obstacle_sparse_static` is currently the most promising early FLS branch signal, but pilot conclusion waits for full training and post-training evaluation.
- `chain_long` and the two medium reward candidates are still early; do not stop based on 10k-step reward.

### 2026-07-05 00:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 16401 total steps observed, rollout reward around `174`, rollout length around `52`, training loss finite | tmux exists, no startup failure |

Notes:

- `default` is progressing as a lightweight 2080ti job; it has not finished, so evaluation is not started.
- `ouc-server` remains fully occupied by the four larger campaign jobs.

### 2026-07-05 00:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 29002 total steps observed, rollout reward around `270`, rollout length around `56.3` | clean; still training |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 30000-step eval reward `-747.74 +/- 401.50`, 32159 total steps observed | clean; still training |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 30000-step eval reward `620.71 +/- 327.15`, 34041 total steps observed | clean; still training |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 40000-step eval reward `760.45 +/- 360.98`, 47034 total steps observed | clean; still training |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 30000-step eval reward `-55.69 +/- 146.66`, 34763 total steps observed | clean; still training |

Notes:

- No run has written `exit_code` yet, so post-training 20 episode evaluation is still pending.
- `5090` check still fails with `Connection closed by 111.228.32.202 port 6002`; do not schedule jobs there until SSH recovers.
- `ouc-server` and `2080ti` have no free GPU after the current dispatch.

### 2026-07-05 00:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 40000-step eval reward `185.36 +/- 577.62`, 43910 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 30000-step eval reward `-747.74 +/- 401.50`, 32159 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 40000-step eval reward `464.21 +/- 310.39`, 40000+ total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 50000-step eval reward `838.39 +/- 376.04`, 54240 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 40000-step eval reward `-617.00 +/- 473.14`, 40130 total steps observed | clean; no Traceback/OOM/NaN/Inf |

Notes:

- All current GPU slots are occupied: `ouc-server` GPUs 0/1/2/3 and `2080ti` GPU 0.
- No run has written `exit_code`; post-training 20 episode evaluation remains pending.
- `obstacle_sparse_static` continues to show the strongest early FLS signal. This is still pilot evidence only.

### 2026-07-05 00:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 70000-step eval reward `753.83 +/- 56.15`, 74000 total steps observed, best model refreshed | clean; still training |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 40000-step eval reward `-360.04 +/- 467.41`, 44159 total steps observed, best model refreshed | clean; still training |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 50000-step eval reward `338.88 +/- 533.06`, 57892 total steps observed | clean; still training |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 70000-step eval reward `514.24 +/- 537.12`, 71124 total steps observed | clean; still training |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 50000-step eval reward `-331.23 +/- 476.88`, 54548 total steps observed | clean; still training |

Notes:

- No run has written `exit_code`; no post-training evaluation has been submitted.
- `default` is improving and has the strongest short-task signal so far.
- `obstacle_sparse_static` remains viable but has noisy eval variance; wait for full 500k before diagnosing reward.
- `medium_dense` and `medium_success_aligned` remain inconclusive early-stage medium-task pilots.

### 2026-07-05 00:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 80000-step eval reward `768.22 +/- 87.61`, 88618 total steps observed, best model refreshed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 50000-step eval reward `-344.49 +/- 652.82`, 56159 total steps observed, best model refreshed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 60000-step eval reward `584.43 +/- 533.05`, 61810 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 70000-step eval reward `514.24 +/- 537.12`, 76414 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 60000-step eval reward `-594.91 +/- 633.87`, 67053 total steps observed | clean; no Traceback/OOM/NaN/Inf |

Notes:

- No run has completed; continue waiting before evaluation.
- `default` has a strong and stable early signal for the easy two-waypoint branch.
- `5090` still rejects SSH with connection closed; keep it out of scheduling.

### 2026-07-05 00:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 100000-step eval reward `782.65 +/- 63.87`, 101620 total steps observed, best model refreshed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 50000-step eval reward `-344.49 +/- 652.82`, 56159 total steps observed, best model refreshed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 60000-step eval reward `584.43 +/- 533.05`, 65536 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 80000-step eval reward `794.61 +/- 320.01`, 87121 total steps observed | clean; no Traceback/OOM/NaN/Inf |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 70000-step eval reward `-490.08 +/- 450.71`, 70000+ total steps observed | clean; no Traceback/OOM/NaN/Inf |

Notes:

- No run has finished; post-training evaluation remains pending.
- All available GPUs remain occupied.
- `default` continues to look healthy; do not treat this as final until full 250k training plus 20 episode evaluation.
- `default` 是 2 waypoint diagnostic run，即便通过 20 episode evaluation，也不能替代 3/4 waypoint 主任务结果。

### 2026-07-05 00:57 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 155653 total steps observed, rollout reward around `774`, rollout length around `84` | clean; diagnostic 2 waypoint only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 70000-step eval reward `316.00 +/- 310.55`, 75403 total steps observed, best model refreshed | clean; main 3 waypoint signal improving |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 90000-step eval reward `1640.43 +/- 477.97`, best model refreshed | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 117905 total steps observed, rollout reward around `930`, rollout length around `174` | clean; FLS warm-start base candidate only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 90000-step eval reward `-383.92 +/- 344.52`, 94811 total steps observed | clean; still inconclusive |

Notes:

- `ouc-server` GPUs 0/1/2/3 and `2080ti` GPU 0 are occupied; no post-training evaluation can start yet because all current jobs are still running.
- `5090` still closes SSH on port 6002, so do not schedule `hard` there until the host recovers.
- Next free `ouc-server` slot should go to a main 3 waypoint no-FLS job first: `medium_reward_terminal_v1`, `medium_reward_fast_v1`, or plain `medium`; 2 waypoint jobs stay diagnostic and lower priority.
- If `obstacle_sparse_static` completes and passes eval20, use its own FLS model and VecNormalize stats as the warm-start source for `sensor_fls_noisy`, `obstacle_dynamic`, and then `hard`.

### 2026-07-05 00:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 172483 total steps observed, rollout reward around `758`, rollout length around `76` | clean; 2 waypoint diagnostic only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 80000-step eval reward `389.11 +/- 479.01`, 87403 total steps observed, best model refreshed | clean; 3 waypoint main-task signal still improving |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 98863 total steps observed after 90000-step eval reward `1640.43 +/- 477.97` | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 127495 total steps observed, rollout reward around `950`, rollout length around `167` | clean; FLS warm-start base candidate only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 100000-step eval reward `-49.57 +/- 144.85`, 99005+ total steps observed | clean; improving but still below dense candidate |

Notes:

- No current run has completed; no eval20 or visual evidence job has been submitted yet.
- No GPU slot is free on `ouc-server` or `2080ti`; queue status remains unchanged.
- `5090` still closes SSH on port 6002; keep `hard` queued behind FLS-base completion or wait for host recovery.
- `medium_dense` and `chain_long` remain the main evidence-bearing runs; `default` and other 2 waypoint tasks are diagnostic only.

### 2026-07-05 01:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 186563 total steps observed, rollout reward around `754`, rollout length around `74` | clean; 2 waypoint diagnostic only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 90000-step eval reward `387.64 +/- 323.75`, 87403+ total steps observed, best model already refreshed at 80k | clean; 3 waypoint main-task signal improving but not eval20-ready |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 100000-step eval reward `1456.87 +/- 706.44` after 90k best `1640.43 +/- 477.97` | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 135155 total steps observed, rollout reward around `950`, rollout length around `151` | clean; FLS warm-start base candidate only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 105112 total steps observed after 100000-step eval reward `-49.57 +/- 144.85` | clean; improving but still below dense candidate |

Notes:

- `ouc-server` status shows all four campaign tmux sessions still running; no eval20 job is due yet.
- `2080ti status` briefly returned `Connection closed`, but direct tail succeeded and showed `default` still advancing, so this is a transient monitor warning rather than a completed or failed run.
- `5090` still closes SSH on port 6002; keep `hard` off that host.
- Queue TSV remains unchanged because no job crossed a state boundary.

### 2026-07-05 01:03 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 200000-step eval reward `751.30 +/- 85.54`, 201204 total steps observed | clean; nearing 250k completion, diagnostic 2 waypoint only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 90000-step eval reward `387.64 +/- 323.75`, 97952 total steps observed | clean; 3 waypoint main-task signal still positive |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 100000-step eval reward `1456.87 +/- 706.44`, 106682 total steps observed | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 143299 total steps observed, rollout reward around `971`, rollout length around `107` | clean; FLS warm-start base candidate only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 110000-step eval reward `-388.95 +/- 703.93`, 113257 total steps observed | clean; unstable and still below dense candidate |

Notes:

- No run has completed yet; no eval20 job was submitted in this checkpoint.
- `default` should be the next likely completion. When it reaches 250k and exits cleanly, submit eval20 first; only after that consider using 2080ti for another lightweight diagnostic config.
- `ouc-server` remains fully occupied by main/FLS jobs, so no new main 3/4 waypoint training can be submitted yet.
- `5090` still closes SSH on port 6002; `hard` remains queued and unscheduled.

### 2026-07-05 01:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 213546 total steps observed, rollout reward around `759`, rollout length around `76` | clean; still short of 250k, diagnostic 2 waypoint only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 100000-step eval reward `230.09 +/- 290.63`, 97952+ total steps observed | clean; positive but weaker than 80k/90k best signal |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 110000-step eval reward `1806.32 +/- 758.51`, best model refreshed | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 150000-step eval reward `986.69 +/- 71.06`, 150494 total steps observed | clean; FLS warm-start base signal is healthy |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 120000-step eval reward `-302.40 +/- 781.16`, still unstable | clean; below dense candidate |

Notes:

- No current run has exited; no eval20 job should be submitted yet.
- `default` remains the likely next completion; wait for clean 250k exit before using 2080ti for evaluation.
- `chain_long` and `obstacle_sparse_static` are the strongest evidence-bearing runs in this checkpoint.
- Queue TSV remains unchanged because no job crossed a state boundary.

### 2026-07-05 01:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 223697 total steps observed, rollout reward around `758`, rollout length around `75` | clean; still short of 250k, diagnostic 2 waypoint only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 100000-step eval reward `230.09 +/- 290.63`, 107662 total steps observed | clean; positive but below 80k/90k best |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 110000-step eval reward `1806.32 +/- 758.51`, 115351 total steps observed | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 156304 total steps observed, rollout reward around `973`, rollout length around `97` | clean; FLS warm-start base signal remains healthy |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 122391 total steps observed after 120000-step eval reward `-302.40 +/- 781.16` | clean; below dense candidate |

Notes:

- No run has exited; no eval20 or visual evidence job has been submitted.
- `default` is close to completion but still running; wait for clean exit before submitting evaluation.
- `ouc-server` remains fully occupied; no new main 3/4 waypoint job can be submitted yet.
- `5090` still closes SSH on port 6002; keep `hard` unscheduled.

### 2026-07-05 01:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 233946 total steps observed, rollout reward around `750`, rollout length around `72` | clean; still short of 250k, diagnostic 2 waypoint only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 110000-step eval reward `591.68 +/- 478.54`, best model refreshed | clean; 3 waypoint main-task signal recovered |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 120000-step eval reward `1781.41 +/- 500.13` after 110k best `1806.32 +/- 758.51` | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 162331 total steps observed, rollout reward around `977`, rollout length around `105` | clean; FLS warm-start base signal remains healthy |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 122391 total steps observed after 120000-step eval reward `-302.40 +/- 781.16` | clean; below dense candidate |

Notes:

- No run has exited; no eval20 or visual evidence job has been submitted.
- `default` is very close to completion but still has an active tmux session; do not submit evaluation until clean exit.
- `medium_dense` recovered at 110k and should remain in the main no-FLS comparison pool.
- `ouc-server` remains fully occupied and `5090` still closes SSH on port 6002.

### 2026-07-05 01:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest training evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | running, 2080ti GPU 0, commit `b91e567` | 244569 total steps observed, rollout reward around `768`, rollout length around `80` | clean; very close to 250k, diagnostic 2 waypoint only |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 110000-step eval reward `591.68 +/- 478.54`, best model refreshed | clean; 3 waypoint main-task signal recovered |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 125323 total steps observed after 120000-step eval reward `1781.41 +/- 500.13` | clean; strongest current 4 waypoint main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 168539 total steps observed, rollout reward around `970`, rollout length around `89` | clean; FLS warm-start base signal remains healthy |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 130000-step eval reward `-643.19 +/- 337.37`, 131984 total steps observed | clean; below dense candidate and trending poorly |

Notes:

- No run has exited; no eval20 or visual evidence job has been submitted.
- `default` is within the final few thousand steps. Next check should prioritize its clean exit and immediate eval20 submission.
- `medium_success_aligned` is now clearly weaker than `medium_dense` in this pilot window; keep running to full budget before diagnosing.
- `ouc-server` remains fully occupied and `5090` still closes SSH on port 6002.

### 2026-07-05 01:12 +0800

Decision: `INSPECT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_default_s11` | training completed on 2080ti, commit `b91e567` | final 250k training eval reward `769.45 +/- 72.42`, episode length `80.10 +/- 32.80` | clean exit `0`; two waypoint diagnostic only |
| `eval_default_s11` | evaluation completed on 2080ti GPU 0 | remote run id `go_20260705_011258_2080ti_eval_wpn_default_sac_s11`; `20/20` success, mean reward `774.75 +/- 76.59`, mean length `85.95` | clean exit `0`; local result pulled |

Notes:

- `default` comes from `gym_ocean/config/waypoint_nav/default.yaml` via `--scenario waypoint_nav/default`.
- This run is useful for checking the train/eval/visualization path, but it is too simple to count as a main waypoint navigation model.
- Local diagnostic evidence is under `algorithms/baseline/result/waypoint_nav/default_sac_seed11_20260705_003615/`, including `episodes.tsv`, `metrics/results_summary.json`, and `evaluations/media/`.
- Do not schedule additional two waypoint training while main 3/4 waypoint work is waiting. The next free main GPU slot should go to `medium`, `medium_reward_terminal_v1`, `medium_reward_fast_v1`, `chain_long` continuation/confirmation, or `hard` after FLS prerequisites.

### 2026-07-05 01:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1, commit `b91e567` | 130000-step eval reward `1066.57 +/- 580.00`, best model refreshed; 134069 total steps observed | clean; 3 waypoint main-task signal improving |
| `pilot_chain_long_s11` | running, ouc GPU 2, commit `b91e567` | 140000-step eval reward `2607.09 +/- 810.76`, best model refreshed; 143674 total steps observed | clean; strongest 4 waypoint no-FLS signal so far |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0, commit `b91e567` | 200000-step eval reward `831.44 +/- 349.63`; 201504 total steps observed | clean; FLS warm-start base still viable, critic loss noisy but finite |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3, commit `b91e567` | 150000-step eval reward `-587.77 +/- 829.70`; 152104 total steps observed | clean but weak; below dense candidate |
| `pilot_medium_terminal_s11` | newly submitted on 2080ti GPU 0 | remote run id `go_20260705_011806_2080ti_wpn_medium_terminal_sac_s11`; output dir `algorithms/baseline/output/waypoint_nav/trainability/medium_reward_terminal_v1_sac_seed11_20260705_011810` | startup clean; 21-dim no-FLS model, VecNormalize enabled |

Notes:

- `5090` still closes SSH on port 6002, so `hard` remains queued behind FLS prerequisites and host recovery.
- 2080ti is used only for a three waypoint main reward ablation because it was idle; no additional two waypoint training is scheduled.
- Next available main slot should still prioritize `medium`, `medium_reward_fast_v1`, or post-training eval20 for whichever running job completes first.

### 2026-07-05 01:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 140000-step eval reward `789.62 +/- 427.53`; 141508 total steps observed | clean; still positive but below 130k best |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 150000-step eval reward `3111.89 +/- 997.00`, best model refreshed; 154831 total steps observed | clean; strongest main-task signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | 212727 total steps observed, rollout reward around `966`, rollout length around `96` | clean; FLS base still healthy |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 160000-step eval reward `165.52 +/- 1000.69`, best model refreshed; 164104 total steps observed | clean; improving but high variance and still weaker than dense |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 10000-step eval reward `-1234.49 +/- 720.32`, first best model saved; 9559+ total steps observed | startup clean; too early to judge |

Notes:

- No active run has exited, so no eval20/visual evidence job is due at this checkpoint.
- `5090` still closes SSH on port 6002; do not schedule `hard` there.
- All usable GPUs are occupied by main or FLS-base work. Next action is to wait for completion or a clear failure signal, then eval20 or reward diagnosis.

### 2026-07-05 01:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 150000-step eval reward `1863.87 +/- 595.47`, best model refreshed; 150072 total steps observed | clean; strongest three waypoint no-FLS signal so far |
| `pilot_chain_long_s11` | running, ouc GPU 2 | latest visible best remains 150000-step eval reward `3111.89 +/- 997.00`; log updated at `01:22:06` | clean; still strongest four waypoint signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | 220000-step eval reward `990.87 +/- 75.85`; log updated at `01:22:25` | clean; FLS base looks stable |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | latest visible best remains 160000-step eval reward `165.52 +/- 1000.69`; log updated at `01:21:54` | clean; still high variance and weaker than dense |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | latest visible eval remains 10000-step reward `-1234.49 +/- 720.32`; log updated at `01:22:16` | clean; early stage, not stale |

Notes:

- `status` still shows all five active tmux sessions; no `exit=0` or failure boundary yet.
- Direct log mtime and GPU process checks confirm runs are alive, not stale.
- No eval20, reward change, or additional dispatch is appropriate at this checkpoint.

### 2026-07-05 01:24 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 150000-step eval reward `1863.87 +/- 595.47`, best model refreshed; rollout reached 150072 steps | clean; strongest three waypoint no-FLS signal |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 160000-step eval reward `3318.89 +/- 774.17`, best model refreshed; 164665 total steps observed | clean; strongest four waypoint signal |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | 220000-step eval reward `990.87 +/- 75.85`; rollout reached 229376 steps | clean; FLS base remains stable |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 170000-step eval reward `-392.45 +/- 1777.49`; 173601 total steps observed | clean; high variance and still weaker than dense |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 20000-step eval reward `-563.16 +/- 662.16`, best model refreshed; 20805 total steps observed | clean; improving but still max-step dominated |

Notes:

- No active run has exited; no post-training eval20 is due.
- All usable GPUs remain occupied; no new dispatch is appropriate.
- `medium_dense` and `chain_long` are now the main candidates to evaluate first when they finish. `medium_success_aligned` remains a weaker reward candidate unless it recovers later.

### 2026-07-05 01:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 160000-step eval reward `1585.58 +/- 559.69`; best remains 150000-step `1863.87 +/- 595.47`; 160343 total steps observed | clean; still strongest three waypoint no-FLS candidate |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 160000-step eval reward `3318.89 +/- 774.17`, best model refreshed; 164665 total steps observed | clean; strongest four waypoint candidate |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 220000-step `990.87 +/- 75.85`; rollout reached 236290 steps | clean; FLS base remains stable |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 180000-step eval reward `-460.90 +/- 1540.87`; 173601+ total steps observed | clean; weak/high variance vs dense |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 30000-step eval reward `-687.88 +/- 611.21`; 30620 total steps observed | clean; early and still max-step dominated |

Notes:

- No `exit=0` or crash boundary yet, so no eval20 is submitted.
- All usable GPUs remain occupied. `5090` still closes SSH and stays out of scheduling.
- Current priority order on completion: evaluate `medium_dense` and `chain_long` first; keep `obstacle_sparse_static` as FLS warm-start evidence; treat `success_aligned` and `terminal` as reward ablation diagnostics unless they recover later.

### 2026-07-05 01:31 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 170000-step eval reward `1748.03 +/- 720.97`; best remains 150000-step `1863.87 +/- 595.47`; 179307 total steps observed | clean; strongest three waypoint no-FLS candidate |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 180000-step eval reward `1429.66 +/- 679.80`; best remains 170000-step `3484.50 +/- 526.22`; 181387 total steps observed | clean; strongest four waypoint candidate but latest eval regressed from best |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 220000-step `990.87 +/- 75.85`; rollout reached 258136 steps with reward around `976-981` | clean; two waypoint FLS base only, not main model evidence |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 190000-step eval reward `45.83 +/- 820.24`; 194299 total steps observed | clean; still weaker and higher variance than dense |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 60000-step eval reward `-779.43 +/- 486.02`; eval length `3000.00 +/- 0.00`; 59510 total steps observed | clean; early, timeout-dominated |

Config audit:

- `conda run -n auv python -c "from gym_ocean.config import list_configs; ..."` confirms 16 loadable `waypoint_nav/*` scenarios from `gym_ocean/config/waypoint_nav/`.
- Training and evaluation both instantiate environments through `gym_ocean.make(scenario)`; `train.py` also writes `config/env_preset.yaml` from `load_env_config(scenario)` and `config/resolved_env.yaml` from `compose_config(scenario)`.
- Current remote commands therefore select environment settings by `--scenario waypoint_nav/...`, not by ad hoc command-line environment parameters.
- Two waypoint jobs are too simple for the main objective. The queue has been updated so unstarted two waypoint diagnostics are `skipped_too_simple_one_target_leg`; already running/completed two waypoint jobs remain diagnostic only and must not enter main confirmation.

### 2026-07-05 01:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 180000-step eval reward `2136.69 +/- 676.67`, best model refreshed; 186668 total steps observed | clean; strongest three waypoint no-FLS candidate and still improving |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 190000-step eval reward `3033.61 +/- 1185.65`; best remains 170000-step `3484.50 +/- 526.22`; 190048 total steps observed | clean; strongest four waypoint candidate, variance remains high |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | 270000-step eval reward `1015.97 +/- 51.57`, eval length `102.30 +/- 28.19` | clean; stable FLS base signal, but still two waypoint diagnostic / warm-start source only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 200000-step eval reward `23.78 +/- 284.35`; 201486 total steps observed | clean; weak and below dense, keep to budget before reward diagnosis |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 70000-step eval reward `-44.21 +/- 113.92`, best model refreshed; 70778 total steps observed | clean; improving but still near timeout-dominated lengths |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted at this checkpoint.
- `5090` still closes SSH on port 6002, so `hard` remains queued behind FLS-base evaluation and host recovery.
- Current next-slot priority remains: eval completed `medium_dense` / `chain_long` first when they exit; if a training slot frees before completion, schedule only main three/four waypoint work (`medium`, `medium_reward_fast_v1`, or confirmation seed), not additional two waypoint diagnostics.

### 2026-07-05 01:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 190000-step eval reward `1944.10 +/- 565.25`; best remains 180000-step `2136.69 +/- 676.67`; 194978 total steps observed | clean; current strongest three waypoint no-FLS pilot |
| `pilot_chain_long_s11` | running, ouc GPU 2 | latest visible eval remains 190000-step `3033.61 +/- 1185.65`; best remains 170000-step `3484.50 +/- 526.22`; 198410 total steps observed | clean; current strongest four waypoint pilot, high variance |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 270000-step `1015.97 +/- 51.57`; rollout reached 279475 steps with reward around `960-971` | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 210000-step eval reward `-470.66 +/- 1282.40`; 209393 total steps observed | clean; weak/high variance, no reason to expand this candidate before full-budget diagnosis |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 80000-step eval reward `-208.12 +/- 1089.14`; 79959 total steps observed | clean; still timeout-heavy and weaker than dense |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- No OOM/Traceback/NaN boundary is visible in the tailed logs.
- Main evidence still comes from `medium_dense` and `chain_long`. `obstacle_sparse_static` is useful only as FLS curriculum base despite strong two waypoint scores.
- Continue waiting for clean exits, then evaluate `best_model.zip` with `--n-episodes 20 --save-plots` before deciding confirmation seeds or reward iteration.

### 2026-07-05 01:37 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 200000-step eval reward `1798.83 +/- 746.86`; best remains 180000-step `2136.69 +/- 676.67`; 200k training boundary reached | clean; still strongest three waypoint no-FLS pilot |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 200000-step eval reward `3236.85 +/- 981.05`; best remains 170000-step `3484.50 +/- 526.22` | clean; strongest four waypoint pilot remains viable |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 270000-step `1015.97 +/- 51.57`; rollout reached 286240 steps with reward around `967-974` | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | latest visible eval remains 210000-step `-470.66 +/- 1282.40` | clean; weak/high variance reward ablation |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 90000-step eval reward `-47.15 +/- 536.54`; 90743 total steps observed | clean; still weaker than dense and timeout-heavy |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled.
- Do not stop `medium_dense` or `chain_long`: both still provide the main 3/4 waypoint evidence. Wait for configured budgets, then evaluate with plots and inspect success/termination rather than reward alone.
- `medium_success_aligned` and `medium_terminal` are tracking as weaker reward ablations; diagnose after full-budget eval rather than expanding them now.

### 2026-07-05 01:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | latest visible eval remains 200000-step `1798.83 +/- 746.86`; best remains 180000-step `2136.69 +/- 676.67`; rollout reached 206115 steps | clean; still strongest three waypoint no-FLS pilot |
| `pilot_chain_long_s11` | running, ouc GPU 2 | latest visible eval remains 200000-step `3236.85 +/- 981.05`; best remains 170000-step `3484.50 +/- 526.22`; rollout reached 207670 steps | clean; strongest four waypoint pilot remains viable |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 270000-step `1015.97 +/- 51.57`; rollout reached 292004 steps with reward around `966-974` | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 220000-step eval reward `600.28 +/- 1179.10`, best model refreshed | clean; improving but high variance and still below dense |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 100000-step eval reward `230.05 +/- 1076.85`, best model refreshed; rollout reached 100612 steps | clean; improving but still weaker than dense |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `medium_dense` and `chain_long` remain the only main 3/4 waypoint candidates close to usable-model evidence.
- The two reward ablations (`success_aligned`, `terminal`) now show some positive evals, but variance/length still require post-budget evaluation before deciding whether they are useful or need reward diagnosis.
- `5090` still closes SSH on port 6002; `hard` remains queued.

### 2026-07-05 01:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 210000-step eval reward `2345.80 +/- 316.43`, best model refreshed; rollout reached 211197 steps | clean; strongest three waypoint no-FLS pilot and improving |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 210000-step eval reward `2653.10 +/- 1051.09`; best remains 170000-step `3484.50 +/- 526.22` | clean; strongest four waypoint pilot remains viable but variance remains high |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 270000-step `1015.97 +/- 51.57`; rollout reached 298667 steps with reward around `967-972` | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | latest visible eval remains 220000-step `600.28 +/- 1179.10`; rollout reached 221268 steps | clean; improving but still high variance |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | latest visible eval remains 100000-step `230.05 +/- 1076.85`; rollout reached 100612 steps | clean; improving but still weaker than dense |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `medium_dense` now has the best current three waypoint signal and should be evaluated first on clean exit.
- `chain_long` still has the best four waypoint signal by historical best reward, but 20-episode success/termination evidence is required before treating it as usable.
- `obstacle_sparse_static` is nearing the middle of its 500k budget and remains the FLS curriculum base, not main-task evidence.

### 2026-07-05 01:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | latest visible eval remains 210000-step `2345.80 +/- 316.43`, best model refreshed; rollout reached 216868 steps | clean; strongest three waypoint no-FLS pilot, critic loss had one spike to `911` but no NaN/OOM/Traceback |
| `pilot_chain_long_s11` | running, ouc GPU 2 | latest visible eval remains 210000-step `2653.10 +/- 1051.09`; rollout reached 216318 steps | clean; strongest four waypoint pilot remains viable |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 270000-step `1015.97 +/- 51.57`; rollout reached 305672 steps with reward around `979-981` | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | latest visible eval remains 220000-step `600.28 +/- 1179.10`; rollout reached 221268 steps | clean; improving but high variance |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 110000-step eval reward `-175.80 +/- 513.96`; rollout reached 112055 steps | tail succeeded after transient status connection close; still weaker than dense |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `2080ti status` briefly returned `Connection closed by 111.228.32.202 port 6001`, but direct tail succeeded, so this is a monitor connectivity warning rather than a completed/failed run.
- Continue waiting for configured budgets. The next hard gate is clean exit followed by 20-episode evaluation with plots, not training reward alone.

### 2026-07-05 01:43 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 220000-step eval reward `2270.75 +/- 367.28`; best remains 210000-step `2345.80 +/- 316.43`; rollout reached 224623 steps | clean; strongest three waypoint no-FLS pilot |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 220000-step eval reward `2725.32 +/- 1390.59`; best remains 170000-step `3484.50 +/- 526.22` | clean; four waypoint pilot remains viable, high variance |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | 310000-step eval reward `1002.10 +/- 85.86`; rollout reached 311817 steps | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 230000-step eval reward `-239.19 +/- 721.05`; rollout reached 232590 steps | clean; reward ablation remains unstable, critic loss spiked to `8.48e+03` without crash |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 120000-step eval reward `-690.30 +/- 1357.38`; rollout reached 124055 steps | clean; weaker than dense, still timeout-heavy |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `medium_dense` remains the best main three waypoint candidate. Wait for clean exit, then run 20-episode evaluation with plots before confirmation seeds.
- `success_aligned` has unstable rewards and a large finite critic-loss spike; keep monitoring to full budget, then diagnose with eval evidence rather than stopping early.
- `obstacle_sparse_static` is healthy but still only an FLS curriculum source because it is a two waypoint task.

### 2026-07-05 01:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 250000-step eval reward `2265.07 +/- 502.19`; best remains 230000-step `2486.53 +/- 292.91`; rollout reached 248250 steps before the 250k eval | clean; strongest three waypoint no-FLS candidate, losses finite |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 240000-step eval reward `3107.92 +/- 548.55`; best refreshed at 230000-step `3759.24 +/- 497.80`; rollout reached 235610 steps before the 240k eval | clean; strongest four waypoint candidate, still high variance |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 310000-step `1002.10 +/- 85.86`; rollout reached 342692 steps with reward around `967-970` | clean; stable FLS warm-start base only, still two waypoint |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 250000-step eval reward `-28.78 +/- 392.20`; best remains 220000-step `600.28 +/- 1179.10`; rollout reached 255694 steps | clean but unstable; weaker than dense and success evidence still pending |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 160000-step eval reward `988.71 +/- 1052.20`, best model refreshed | clean; improving reward ablation but still high variance and needs full budget + eval20 |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `5090` still closes SSH on port 6002, so it remains out of scheduling.
- `medium_dense` is close to its 300k pilot budget and should be the first three waypoint eval20 candidate once it exits cleanly.
- `chain_long` has the strongest four waypoint reward so far, but long episode length and variance mean it still needs post-training 20-episode success/termination evidence before it can count as usable.
- `terminal` is recovering and may become a useful reward ablation, but it is not yet stronger than dense.

### 2026-07-05 01:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | rollout reached 257354 steps after 250000-step eval reward `2265.07 +/- 502.19`; best remains 230000-step `2486.53 +/- 292.91` | clean; strongest three waypoint no-FLS candidate, critic loss spike to `402` but finite |
| `pilot_chain_long_s11` | running, ouc GPU 2 | rollout reached 247869 steps after 240000-step eval reward `3107.92 +/- 548.55`; best remains 230000-step `3759.24 +/- 497.80` | clean; strongest four waypoint candidate, continuing long budget |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | 350000-step eval reward `981.99 +/- 80.10`, eval length `83.50 +/- 35.63`; rollout reached 350537 steps | clean; stable FLS warm-start base only, still two waypoint |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 260000-step eval reward `875.66 +/- 1201.27`, best model refreshed | clean but high variance; recovered above previous best but still needs full-budget eval20 |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 170000-step eval reward `-146.81 +/- 944.87`; best remains 160000-step `988.71 +/- 1052.20` | clean; reward ablation improving intermittently but still weaker/noisy |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `medium_dense` and `success_aligned` are the next likely 300k exits. On clean exit, evaluate immediately with 20 episodes and plots before launching another training job in the freed slot.
- `obstacle_sparse_static` remains healthy for FLS curriculum, but it cannot count as main task success because it is a two waypoint configuration.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled.

### 2026-07-05 01:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | running, ouc GPU 1 | 270000-step eval reward `2323.42 +/- 232.04`, eval length `491.40 +/- 191.92`; rollout reached 272778 steps | clean; strongest three waypoint no-FLS candidate, shorter eval episodes are encouraging |
| `pilot_chain_long_s11` | running, ouc GPU 2 | 260000-step eval reward `3215.73 +/- 784.90`; best remains 230000-step `3759.24 +/- 497.80`; rollout reached 260453 steps | clean; four waypoint candidate continues long-budget run |
| `pilot_obstacle_sparse_static_s11` | running, ouc GPU 0 | latest visible eval remains 350000-step `981.99 +/- 80.10`; rollout reached 368832 steps | clean; stable FLS warm-start base only |
| `pilot_medium_success_aligned_s11` | running, ouc GPU 3 | 270000-step eval reward `301.04 +/- 1571.62`; best remains 260000-step `875.66 +/- 1201.27`; rollout reached 274882 steps | clean but high variance; no conclusion before eval20 |
| `pilot_medium_terminal_s11` | running, 2080ti GPU 0 | 190000-step eval reward `1139.56 +/- 1087.62`, best model refreshed | clean; reward ablation recovered, still high variance and later than dense |

Notes:

- No active run has exited; no eval20 or visual evidence job was submitted.
- `medium_dense` and `success_aligned` are both close enough to 300k that the next monitor pass should prioritize clean exit and immediate eval20 submission.
- `terminal` has now exceeded its earlier best, but high variance means it remains a pilot candidate, not a usable-model claim.
- No GPU slot is free; no new training was submitted.

### 2026-07-05 02:13 +0800

Decision: `INSPECT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_dense_s11` | training completed on ouc GPU 1, exit `0` | final 300000-step eval reward `2525.74 +/- 224.69`, eval length `592.00 +/- 122.86`, best model refreshed at final eval | clean; three waypoint no-FLS pilot winner |
| `eval_medium_dense_s11` | evaluation completed on ouc GPU 1, exit `0` | 20 episodes: `20/20` success, mean reward `2492.66 +/- 440.22`, mean length `566.0`; VecNormalize loaded; 100 episode plot PNGs pulled locally | `PASS`: pilot gate passed, eligible for confirmation seeds |
| `pilot_medium_success_aligned_s11` | training completed on ouc GPU 3, exit `0` | final 300000-step train eval reward `109.00 +/- 628.56`; best remained earlier 260000-step `875.66 +/- 1201.27` | clean but weak/high variance |
| `eval_medium_success_aligned_s11` | evaluation completed on ouc GPU 3, exit `0` | 20 episodes: `4/20` success, mean reward `448.18 +/- 1062.31`, mean length `2313.5`; VecNormalize loaded; result pulled locally | `FAIL`: below pilot gate, keep as reward-ablation evidence only |
| `pilot_medium_s11` | newly submitted on ouc GPU 1 | remote run id `go_20260705_020856_ouc-server_wpn_medium_sac_s11`; output dir `algorithms/baseline/output/waypoint_nav/trainability/medium_sac_seed11_20260705_020901` | startup clean; 21-dim no-FLS, VecNormalize enabled |
| `pilot_medium_fast_s11` | newly submitted on ouc GPU 3 | remote run id `go_20260705_021306_ouc-server_wpn_medium_fast_sac_s11`; output dir `algorithms/baseline/output/waypoint_nav/trainability/medium_reward_fast_v1_sac_seed11_20260705_021310` | startup clean; 21-dim no-FLS, VecNormalize enabled |

Notes:

- Local `medium_dense` evidence is under `algorithms/baseline/result/waypoint_nav/trainability/medium_reward_dense_v1_sac_seed11_20260705_002838/`.
- Local `success_aligned` evidence is under `algorithms/baseline/result/waypoint_nav/trainability/medium_reward_success_aligned_v2_sac_seed11_20260705_003146/`.
- `medium_dense` is now the first real three waypoint usable pilot. It still needs seeds `12/13` before a formal multi-seed claim, but it is enough to guide reward selection and no-FLS curriculum.
- `success_aligned` should not be promoted; visual evidence exists for its failures and can be used for reward diagnosis if needed.
- `ouc-server` GPUs 0/1/2/3 are occupied by `obstacle_sparse_static`, `medium`, `chain_long`, and `medium_fast`; `2080ti` is still running `medium_terminal`; `5090` still closes SSH on port 6002.

### 2026-07-05 02:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `eval_medium_terminal_s11` | evaluation completed on 2080ti GPU 0, exit `0` | 20 episodes: `9/20` success, mean reward `1824.07 +/- 1017.32`, mean length `1661.8`; VecNormalize loaded; 100 episode plot PNGs pulled locally | `FAIL`: below pilot gate, better than success-aligned but not usable |
| `pilot_medium_s11` | running on ouc GPU 1 | startup clean; first 10000-step eval reward `2.51 +/- 70.82`, best model saved | early; no conclusion |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | startup clean; 21-dim no-FLS SAC model initialized | early; no conclusion |
| `pilot_chain_long_s11` | running on ouc GPU 2 | still active long-budget four waypoint pilot | continue |
| `pilot_obstacle_sparse_static_s11` | running on ouc GPU 0 | still active FLS base pilot | continue |

Notes:

- Among completed three waypoint reward variants, `medium_reward_dense_v1` is the only pilot-pass run so far:
  `dense 20/20`, `terminal 9/20`, `success_aligned 4/20`.
- Local `terminal` evidence is under `algorithms/baseline/result/waypoint_nav/trainability/medium_reward_terminal_v1_sac_seed11_20260705_011810/`.
- `2080ti` is now idle. It is kept out of new long training for now; next confirmation seeds should preferably use a stronger OUC/5090 slot when available.
- `5090` still closes SSH on port 6002.

### 2026-07-05 02:30 +0800

Decision: `INSPECT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `eval_obstacle_sparse_static_s11` | evaluation completed on ouc GPU 0, exit `0` | 20 episodes: `20/20` success, mean reward `984.09 +/- 83.19`, mean length `86.8`; VecNormalize loaded; local pull completed | `PASS` as FLS base only; two waypoint geometry is too easy for main-model evidence |
| `pilot_chain_long_s11` | running on ouc GPU 2 | four waypoint long-chain pilot remains active | continue; main 4 waypoint evidence |
| `pilot_medium_s11` | running on ouc GPU 1 | three waypoint baseline-medium pilot remains active | continue; main 3 waypoint evidence |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | three waypoint reward-speed ablation remains active | continue; reward ablation evidence |

Notes:

- Current experiment settings are selected by `--scenario waypoint_nav/...` from `gym_ocean/config/waypoint_nav/`; they are not hand-coded in the remote command.
- The config matrix has 2 waypoint diagnostics (`default`, `easy`, `current_*`, `terrain_slope`, `precision_tight`, and FLS obstacle/sensor diagnostics), 3 waypoint main trainability/reward-ablation configs (`medium*`), and 4 waypoint main/hard configs (`chain_long`, `hard`).
- `obstacle_sparse_static` is useful only as FLS observation / obstacle-branch warm-start evidence. Episode 15 ended after 1 step and still counted success, which is a strong sign that the 2 waypoint geometry can be trivially satisfied in some initial states.
- Local FLS base evidence is under `algorithms/baseline/result/waypoint_nav/robustness/obstacle_sparse_static_sac_seed11_20260705_002838/`; media count is `96` PNGs because the 1-step episode did not produce the usual five per-episode plots.
- Scheduling implication: do not launch more 2 waypoint no-FLS diagnostics while 3/4 waypoint main work is pending. FLS follow-ups (`sensor_fls_noisy`, `obstacle_dynamic`, then `hard`) should use this pass only as a prerequisite, not as a claim that waypoint navigation is solved.

### 2026-07-05 02:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_dense_s12` | newly submitted on 2080ti GPU 0 | remote run id `go_20260705_023353_2080ti_wpn_medium_dense_confirm_s12_sac`; output dir `algorithms/baseline/output/waypoint_nav/trainability/medium_reward_dense_v1_sac_seed12_20260705_023356` | startup clean; 21-dim no-FLS SAC, VecNormalize enabled |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest inspected tail around 382k/600k, eval reward near `3047-3586`, episode length around `1367-1426` | continue; main 4 waypoint evidence |
| `pilot_medium_s11` | running on ouc GPU 1 | latest inspected tail around 60k/300k, eval reward `432.29 +/- 328.52`, length `2856.30 +/- 431.10` | continue; improving but still timeout-heavy |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest inspected tail around 54k/300k, eval reward remains weak/negative and rollout reward timeout-heavy | continue for now; likely weaker than dense unless later recovers |

Notes:

- `confirm_medium_dense_s12` intentionally changes only `seed` from the passed dense pilot (`11 -> 12`). Scenario, algorithm config, budget and `n_envs` stay fixed.
- First `submit --sync` attempt to 2080ti hit a transient SSH close on port 6001; `check 2080ti` immediately afterward passed and the no-sync submit succeeded against remote `main@b91e567`.
- This confirmation seed does not replace the all-config pilot queue; it moves the only current 3 waypoint pass (`medium_reward_dense_v1`) toward the required 3-seed evidence.

### 2026-07-05 02:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 392k/600k; 390k eval reward `3785.60 +/- 305.35`, episode length `1332.00 +/- 240.93`; rollout reward around `3.61e3` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 79k/300k; best visible eval remains 60k reward `432.29 +/- 328.52`; 70k eval regressed to `-202.61 +/- 1866.19`; episode length still near timeout | clean but inconclusive; continue, do not judge before 300k/eval20 |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 60k/300k; best visible eval `46.06 +/- 411.93`; episode length still `3000.00 +/- 0.00` | clean but weak early; likely worse than dense unless later recovery |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | startup clean; 10k eval reward `-370.23 +/- 527.74`, episode length `540.90 +/- 545.61`; VecNormalize saved with best model | early confirmation seed; no conclusion yet |

Notes:

- No active run has reached clean exit since the previous dispatch entry, so no eval20 was submitted in this monitor pass.
- `5090` still closes SSH on port 6002 and remains out of scheduling.
- Next action remains event-driven: when `chain_long`, `medium`, `medium_fast`, or `confirm_medium_dense_s12` exits with `0`, run 20-episode evaluation with `--save-plots`, pull result artifacts, then update queue status.

### 2026-07-05 02:37 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_dense_s13` | newly submitted on ouc GPU 0 | remote run id `go_20260705_023637_ouc-server_wpn_medium_dense_confirm_s13_sac`; output dir `algorithms/baseline/output/waypoint_nav/trainability/medium_reward_dense_v1_sac_seed13_20260705_023641` | startup clean; 21-dim no-FLS SAC, VecNormalize enabled |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | seed12 remains active | continue; paired confirmation seed |
| `pilot_chain_long_s11` | running on ouc GPU 2 | still active | continue; main 4 waypoint evidence |
| `pilot_medium_s11` | running on ouc GPU 1 | still active | continue; baseline medium evidence |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | still active | continue; reward-speed ablation evidence |

Notes:

- OUC GPU0 was free after `obstacle_sparse_static` eval, so it was assigned to dense seed13 rather than launching another 2 waypoint diagnostic.
- `confirm_medium_dense_s13` changes only seed (`13`) relative to the passed seed11 pilot; scenario, SAC config, budget and `n_envs` are fixed.
- If seed12 and seed13 both complete and pass eval20, run `aggregate_seeds.py` over seeds 11/12/13 before making any formal statement about usable 3 waypoint dense baseline.

### 2026-07-05 02:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 402k/600k; 400k eval reward `3861.58 +/- 300.05`, episode length `1417.30 +/- 518.48`; rollout reward around `3.6e3` | clean and improving; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 80k/300k; 80k eval reward `325.24 +/- 733.65`, episode length `2368.10 +/- 1024.61` | clean but still timeout-heavy; continue to full budget |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 66k/300k; best visible eval remains 60k reward `46.06 +/- 411.93`, episode length `3000.00 +/- 0.00` | clean but weak; continue for now, likely not promoted unless late recovery |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 26k/300k; 20k eval reward `-879.61 +/- 511.03`, episode length `2517.70 +/- 965.39` | early confirmation seed; no conclusion |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 3.6k/300k; rollout reward `-596`, episode length `911` | startup clean; too early to judge |

Notes:

- No active run has reached clean exit, so no eval20 was submitted in this pass.
- Runtime health is clean: no OOM, Traceback, NaN/Inf, or stalled log evidence in inspected tails.
- `5090` still closes SSH on port 6002. All usable GPUs are occupied by 3/4 waypoint main work or dense confirmation seeds.

### 2026-07-05 02:39 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 406k/600k; 400k eval reward `3861.58 +/- 300.05`; rollout reward around `3.61e3`, episode length around `1.39e3` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 90k/300k; 90k eval reward `-310.27 +/- 1566.60`, episode length `988.70 +/- 852.85`; 80k eval was `325.24 +/- 733.65` | clean but high variance; continue to full budget before judging |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 70k/300k; 70k eval reward `-700.87 +/- 2844.46`, episode length `3000.00 +/- 0.00` | clean but weak; continue, likely not promoted unless later recovery |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 30k/300k; 30k eval reward `-586.51 +/- 601.37`, episode length `2129.30 +/- 1161.26` | early confirmation seed; no conclusion |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 10k/300k; 10k eval reward `-520.21 +/- 338.13`, episode length `1119.90 +/- 308.81` | early confirmation seed; startup clean |

Notes:

- No active run has reached clean exit, so no eval20 was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled logs.
- `5090` still closes SSH on port 6002; all usable GPUs remain occupied by main 3/4 waypoint runs or dense confirmation seeds.

### 2026-07-05 02:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 411k/600k; 410k eval reward `3630.78 +/- 764.29`, episode length `1484.50 +/- 627.13`; 400k eval remains best visible `3861.58 +/- 300.05` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 95k/300k; 90k eval reward `-310.27 +/- 1566.60`; rollout reward near `-17.3`, episode length around `2.15e3` | clean but high variance; continue to full budget |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 78k/300k; 70k eval reward `-700.87 +/- 2844.46`; rollout reward around `-531`, episode length around `2.77e3` | clean but weak; continue unless runtime fails |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 40k/300k; 40k eval reward `-165.53 +/- 454.80`, episode length `1967.40 +/- 1128.05`; best model refreshed | early confirmation seed; improving but no conclusion |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 12k/300k; 10k eval reward `-520.21 +/- 338.13`; rollout reward around `-839` | early confirmation seed; no conclusion |

Notes:

- No active run has reached clean exit, so no eval20 was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled logs.
- `5090` still closes SSH on port 6002; all usable GPUs remain occupied.

## 下一步

1. 当前 running 的 pilot 完成后，对每个 `best_model.zip` 跑 20 episodes evaluation。
2. `obstacle_sparse_static` 已通过 FLS base gate，但只作 FLS 分支 warm-start；等主线 3/4 waypoint slot 允许后，再发起 `sensor_fls_noisy`、`obstacle_dynamic` 和 `hard`。
3. no-FLS 侧后续优先补 `medium`、`medium_reward_terminal_v1`、`medium_reward_fast_v1` 等三航点主线配置；`current_*`、`terrain_slope`、`precision_tight` 等两航点只在需要定位单轴问题或主 GPU 空闲时作为 diagnostic。
4. pilot 未通过时先做训练监控和评估一致性诊断，只有证据指向 reward 问题时新增 reward preset。

### 2026-07-05 02:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 430k/600k; 430k eval reward `3784.63 +/- 588.94`, episode length `1599.40 +/- 694.61`; rollout reward around `3.6e3` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 112k/300k; 110k eval reward `970.65 +/- 695.63`, episode length `2790.90 +/- 623.64`; best model refreshed | clean and recovering, but still long-episode / high-variance; continue to full budget |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 90k/300k; 90k eval reward `259.32 +/- 474.97`, episode length `3000.00 +/- 0.00`; best visible remains 80k reward `333.37 +/- 829.10` | clean but timeout-dominated; continue for now, likely weaker than dense unless later success improves |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 70k/300k; 70k eval reward `-208.03 +/- 408.94`, episode length `2635.00 +/- 805.09`; best visible 50k reward `-37.51 +/- 544.12` | clean; confirmation seed still early and not eval20-ready |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 34k/300k; 30k eval reward `-634.31 +/- 527.71`, episode length `1019.70 +/- 464.90` | clean; confirmation seed still early |

Notes:

- No active campaign run has reached clean exit; no eval20 / visual-evidence job was submitted in this pass.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.
- Current experiment settings continue to come from `gym_ocean/config/waypoint_nav/` via `--scenario`; two-waypoint configs remain diagnostic only, not main model evidence.

### 2026-07-05 02:49 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 434k/600k; 430k eval reward `3784.63 +/- 588.94`, episode length `1599.40 +/- 694.61`; rollout reward around `3.57e3` | clean; still strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 120k/300k; 120k eval reward `1563.00 +/- 806.74`, episode length `2094.20 +/- 887.31`; best model refreshed | clean and improving; still needs full-budget eval20 before promotion |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest visible eval remains 90k reward `259.32 +/- 474.97`, episode length `3000.00 +/- 0.00` | clean but timeout-dominated; do not promote unless later success improves |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 80k/300k; 80k eval reward `-416.73 +/- 862.47`, episode length `2294.80 +/- 788.44`; best visible remains 50k reward `-37.51 +/- 544.12` | clean; confirmation seed not yet recovered |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 40k/300k; 40k eval reward `-916.33 +/- 884.04`, episode length `2200.70 +/- 919.39` | clean; confirmation seed still early and weak |

Notes:

- No active campaign run has reached clean exit; no eval20 / visual-evidence job was submitted in this pass.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `medium` is now showing the clearest recovery signal among unfinished 3 waypoint pilots; `medium_fast` remains timeout-heavy and is likely an inferior reward variant unless late training changes.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 02:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 445k/600k; 440k eval reward `3886.75 +/- 254.12`, episode length `1330.20 +/- 249.56`; best model refreshed | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 124k/300k; 120k eval reward `1563.00 +/- 806.74`, episode length `2094.20 +/- 887.31`; rollout reward around `160` | clean and improving, but still needs full-budget eval20 before promotion |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 100k/300k; 100k eval reward `785.86 +/- 1014.66`, episode length `2666.50 +/- 667.05`; best model refreshed | clean; improved from pure timeout but still weaker and high-variance |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 90k/300k; 90k eval reward `-121.31 +/- 596.32`, episode length `1899.80 +/- 940.44` | clean; recovering slowly, not promotion-ready |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 45k/300k; 40k eval reward `-916.33 +/- 884.04`, episode length `2200.70 +/- 919.39`; rollout reward around `-755` | clean; confirmation seed remains weak/early |

Notes:

- No active campaign run has reached clean exit; no eval20 / visual-evidence job was submitted in this pass.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` continues to improve and should be evaluated immediately after 600k completion.
- `medium_fast` has a first recovery signal at 100k, but episode length remains too long; keep running rather than stopping early.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 02:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 450k/600k; 450k eval reward `3668.60 +/- 292.52`, episode length `1594.70 +/- 803.52`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 130k/300k; 130k eval reward `1277.75 +/- 775.86`, episode length `2105.90 +/- 1098.50`; best visible remains 120k reward `1563.00 +/- 806.74` | clean and improved versus early training, but still high-variance |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest visible around 100k/300k; 100k eval reward `785.86 +/- 1014.66`, episode length `2666.50 +/- 667.05`; best model refreshed at 100k | clean; recovery signal exists but episode length remains long |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 95k/300k; 90k eval reward `-121.31 +/- 596.32`, episode length `1899.80 +/- 940.44` | clean; confirmation seed still not promotion-ready |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 45k/300k; 40k eval reward `-916.33 +/- 884.04`; rollout reward around `-755` | clean; confirmation seed remains weak/early |

Notes:

- No active campaign run has reached clean exit; no eval20 / visual-evidence job was submitted in this pass.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` remains the best 4 waypoint candidate and should get immediate eval20 + plots after completion.
- `medium` and `medium_fast` both show learning signal, but neither should be judged before full budget and eval20.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 02:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 456k/600k; 450k eval reward `3668.60 +/- 292.52`, episode length `1594.70 +/- 803.52`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 134k/300k; 130k eval reward `1277.75 +/- 775.86`, episode length `2105.90 +/- 1098.50`; rollout reward around `234` | clean and improved versus early training, but still high-variance |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 110k/300k; 110k eval reward `1180.71 +/- 1070.22`, episode length `2601.50 +/- 641.71`; best model refreshed | clean; improving, but still long-episode/high-variance |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 109k/300k; 100k eval reward `-1203.70 +/- 1635.25`, episode length `2303.20 +/- 781.22`; rollout reward improving to around `-269` | clean; confirmation seed remains not promotion-ready |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 55k/300k; 50k eval reward `-648.62 +/- 613.78`, episode length `2121.30 +/- 975.49`; rollout reward around `-727` | clean; confirmation seed remains weak but still early |

Notes:

- No active campaign run has reached clean exit; no eval20 / visual-evidence job was submitted in this pass.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `medium_fast` now has a clearer recovery signal, but full-budget eval20 is still required before any promotion.
- `chain_long` remains the best 4 waypoint candidate and should get immediate eval20 + plots after completion.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 02:55 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 460k/600k; 460k eval reward `3733.12 +/- 414.27`, episode length `1309.30 +/- 270.47`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; strongest 4 waypoint candidate, continue to full budget then eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 140k/300k; 140k eval reward `1235.44 +/- 719.44`, episode length `2159.00 +/- 917.52`; best visible remains 120k reward `1563.00 +/- 806.74` | clean and improved versus early training, but still high-variance |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 110k/300k; 110k eval reward `1180.71 +/- 1070.22`, episode length `2601.50 +/- 641.71`; best model refreshed | clean; improving, but still long-episode/high-variance |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 110k/300k; 110k eval reward `-284.29 +/- 551.78`, episode length `2375.30 +/- 831.24` | clean; confirmation seed remains not promotion-ready |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 60k/300k; 60k eval reward `-663.45 +/- 1195.64`, episode length `1132.30 +/- 959.99` | clean; confirmation seed remains weak/early |

Notes:

- No active campaign run has reached clean exit; no eval20 / visual-evidence job was submitted in this pass.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` remains the best 4 waypoint candidate and should get immediate eval20 + plots after completion.
- `medium_fast` continues to improve but still needs full-budget eval20 before any promotion.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 480k/600k; 480k eval reward `3611.33 +/- 627.74`, episode length `1293.80 +/- 345.52`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; strongest four-waypoint candidate, keep to full budget then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 160k/300k; 160k eval reward `1625.93 +/- 726.55`, episode length `1426.20 +/- 858.35`; best model refreshed | clean and improving; strongest unfinished three-waypoint baseline candidate |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 128k/300k; latest completed eval remains 120k reward `596.50 +/- 1495.61`, episode length `2274.10 +/- 1116.44`; best visible remains 110k reward `1180.71 +/- 1070.22` | clean; still high-variance and weaker than dense/medium so far |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 140k/300k; 140k eval reward `401.01 +/- 935.22`, episode length `2329.60 +/- 749.78`; best model refreshed | clean; recovering, but not yet confirmation-pass evidence |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 77k/300k; 70k eval reward `73.02 +/- 491.86`, episode length `1529.10 +/- 1100.74`; best model refreshed | clean; early recovery signal, still weak |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` should remain reserved for immediate eval20 with `--save-plots` after the 600k clean exit.
- `medium` is improving more clearly than `medium_fast`; keep both to full-budget eval20 before choosing the next reward iteration.
- Dense confirmation seeds 12/13 are weaker than seed11 so far; do not aggregate or claim until their full-budget eval20 evidence exists.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:03 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 490k/600k; 490k eval reward `3359.16 +/- 565.89`, episode length `1084.70 +/- 308.62`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; four-waypoint candidate remains strong, continue to full budget before eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 168k/300k; latest completed eval remains 160k reward `1625.93 +/- 726.55`, episode length `1426.20 +/- 858.35`; rollout reward improved to around `718` | clean; baseline medium is recovering well and remains a main three-waypoint candidate |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 130k/300k; 130k eval reward `1184.84 +/- 872.40`, episode length `2956.00 +/- 132.00`; best model refreshed | clean; reward has signal but eval episodes are near timeout, weaker than `medium` so far |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 151k/300k; 150k eval reward `273.20 +/- 472.08`, episode length `1961.10 +/- 959.69`; best remains 140k reward `401.01 +/- 935.22` | clean; confirmation seed still weaker than seed11 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 84k/300k; 80k eval reward `-743.51 +/- 2127.61`, episode length `1775.30 +/- 562.47`; rollout reward around `-372` | clean; still weak, wait for full-budget evidence |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` remains the next likely eval20 trigger once it reaches 600k and exits cleanly.
- `medium` is now the clearest unfinished three-waypoint baseline signal; do not choose between `medium` and `medium_fast` until both have full-budget eval20 evidence.
- Dense confirmation seeds 12/13 remain weaker than seed11; keep them running rather than aggregating early.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:05 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 496k/600k; latest completed eval remains 490k reward `3359.16 +/- 565.89`, episode length `1084.70 +/- 308.62`; rollout reward around `3650-3670` | clean; four-waypoint candidate remains strong, continue to full budget before eval20 |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 175k/300k; 170k eval reward `1343.80 +/- 953.49`, episode length `1216.10 +/- 894.23`; rollout reward improved to around `750` | clean; main three-waypoint baseline still improving |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 140k/300k; 140k eval reward `1958.41 +/- 788.40`, episode length `2137.10 +/- 986.04`; best model refreshed | clean; late recovery signal is real, but full-budget eval20 is still required before comparing with `medium` |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 163k/300k; 160k eval reward `105.86 +/- 1316.61`, episode length `2402.30 +/- 680.25`; best remains 140k reward `401.01 +/- 935.22` | clean; confirmation seed remains weak |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 92k/300k; 90k eval reward `484.09 +/- 444.35`, episode length `1096.00 +/- 409.32`; best model refreshed | clean; seed13 has first positive recovery signal, still early |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` is now close enough to 600k that the next likely action is eval20 + plots immediately after clean exit.
- `medium_fast` improved sharply at 140k, so it should not be stopped early despite earlier timeout-heavy behavior.
- Dense confirmation seeds remain mixed; wait for full-budget eval20 before deciding whether seed11 was unusually lucky.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 501k/600k; 500k eval reward `3681.61 +/- 289.12`, episode length `1207.40 +/- 222.22`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; strong four-waypoint candidate, keep to full budget then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 181k/300k; 180k eval reward `1763.14 +/- 528.86`, episode length `1716.70 +/- 967.15`; best model refreshed | clean; strongest unfinished three-waypoint baseline signal so far |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 140k/300k; 140k eval reward `1958.41 +/- 788.40`, episode length `2137.10 +/- 986.04`; best model refreshed | clean; useful recovery signal, but still needs full-budget eval20 because episodes remain long |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 174k/300k; 170k eval reward `-539.20 +/- 2159.27`, episode length `2889.80 +/- 270.59`; rollout reward recovered to around `2.27` | clean; confirmation seed remains weak/high-variance |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 98k/300k; 90k eval reward `484.09 +/- 444.35`, episode length `1096.00 +/- 409.32`; rollout reward around `-276` | clean; positive recovery signal but still early |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` is past 500k/600k and should be evaluated immediately after clean exit.
- `medium` and `medium_fast` both have viable learning signals; final selection waits for full-budget eval20, not intermediate reward.
- Dense confirmation seeds remain mixed, so no `aggregate_seeds.py` run yet.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 506k/600k; 500k eval reward `3681.61 +/- 289.12`, episode length `1207.40 +/- 222.22`; rollout reward remains around `3650` | clean; strong four-waypoint candidate, continue to full budget then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 185k/300k; 180k eval reward `1763.14 +/- 528.86`, episode length `1716.70 +/- 967.15`; rollout reward improved to around `806-862` | clean; strongest unfinished three-waypoint baseline signal |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 150k/300k; 150k eval reward `1583.39 +/- 663.58`, episode length `2459.90 +/- 679.26`; best remains 140k reward `1958.41 +/- 788.40` | clean; recovery signal persists but episodes remain long |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 180k/300k; 180k eval reward `1011.00 +/- 1050.65`, episode length `2797.70 +/- 411.54`; best model refreshed | clean; seed12 finally has a recovery signal but still timeout-heavy |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 100k/300k; 100k eval reward `222.80 +/- 1049.74`, episode length `2214.10 +/- 844.33`; best remains 90k reward `484.09 +/- 444.35` | clean; still weak/high-variance |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` remains the next likely eval20 trigger once it exits cleanly at 600k.
- `medium` is the clearest unfinished three-waypoint baseline, while `medium_fast` remains a plausible but timeout-heavy reward variant.
- Dense confirmation seeds are still too mixed for aggregation; wait for full-budget eval20.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:10 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 515k/600k; 510k eval reward `3397.09 +/- 664.97`, episode length `1029.30 +/- 297.37`; best visible remains 440k reward `3886.75 +/- 254.12` | clean; strong four-waypoint candidate, continue to full budget then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 191k/300k; 190k eval reward `2209.08 +/- 169.83`, episode length `1020.40 +/- 301.68`; best model refreshed | clean; strongest three-waypoint baseline signal so far |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 150k/300k; 150k eval reward `1583.39 +/- 663.58`, episode length `2459.90 +/- 679.26`; best remains 140k reward `1958.41 +/- 788.40` | clean; plausible but still timeout-heavy |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 182k/300k; 180k eval reward `1011.00 +/- 1050.65`, episode length `2797.70 +/- 411.54`; rollout reward around `27.2` | clean; recovery signal exists, still long episodes |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 106k/300k; 100k eval reward `222.80 +/- 1049.74`, episode length `2214.10 +/- 844.33`; rollout reward around `-225` | clean; still weak/high-variance |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` remains on track for full-budget evaluation and should be the first eval20 target after clean exit.
- `medium` now has the clearest three-waypoint baseline signal; keep running to 300k and judge only after eval20.
- `medium_fast` is not dead, but current episode length makes it weaker than `medium` unless full-budget eval20 improves.
- Dense confirmation seeds remain mixed; no aggregation until seeds 12/13 finish and are evaluated.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 543k/600k; 530k eval reward `3926.86 +/- 242.46`, episode length `1276.30 +/- 223.60`; 540k eval reward `3858.22 +/- 269.70`, episode length `1336.70 +/- 346.70`; best model refreshed at 520k | clean; strongest four-waypoint candidate, wait for clean 600k exit then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 227k/300k; 220k eval reward `2172.94 +/- 258.69`, episode length `819.70 +/- 301.30`; rollout reward rising to around `1.94e3` | clean; strong three-waypoint baseline signal, continue to full budget |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 181k/300k; 180k eval reward `2515.25 +/- 627.60`, episode length `732.50 +/- 289.81`; best model refreshed at 180k | clean; reward-fast recovered into a serious three-waypoint candidate, continue to full budget |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 228k/300k; 210k eval reward `1428.67 +/- 934.80`, episode length `2479.50 +/- 703.16`; 230k eval reward `-358.41 +/- 2622.95`, episode length `2871.70 +/- 293.27`; best visible 210k | clean; high variance, confirmation verdict waits for eval20 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 126k/300k; 120k eval reward `489.67 +/- 670.70`, episode length `2683.00 +/- 872.40`; best model refreshed at 120k | clean; seed13 remains weak/high-variance, still early |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` is now the nearest completion trigger; submit eval20 + `--save-plots` immediately after a clean 600k exit.
- `medium` and `medium_fast` both now have credible three-waypoint learning signals; final comparison waits for full-budget eval20 rather than intermediate reward.
- Dense confirmation remains mixed across seeds 12/13; do not aggregate seeds until both finish and have eval20 evidence.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail at 550k/600k; 550k eval reward `4006.76 +/- 232.06`, episode length `1311.90 +/- 263.55`; best model refreshed at 550k | clean; strongest four-waypoint candidate, continue to clean 600k exit then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 233k/300k; 230k eval reward `2147.59 +/- 148.74`, episode length `762.50 +/- 190.23`; rollout reward around `1.97e3` | clean; stable three-waypoint baseline signal |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 186k/300k; best visible remains 180k eval reward `2515.25 +/- 627.60`, episode length `732.50 +/- 289.81`; rollout reward rising from `817` to `908` | clean; reward-fast is now a serious candidate, continue to full budget |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail at 240k/300k; 240k eval reward `2046.83 +/- 523.76`, episode length `1180.20 +/- 829.81`; best model refreshed at 240k | clean; seed12 recovered but confirmation still waits for eval20 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail at 130k/300k; 130k eval reward `1957.15 +/- 857.12`, episode length `2227.90 +/- 757.73`; best model refreshed at 130k | clean; seed13 recovered strongly but remains mid-run |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` crossing 4k eval reward at 550k makes it the strongest main-task evidence so far, but final verdict still needs post-training eval20 with plots.
- `medium` is stable and shorter, while `medium_fast` has higher peak reward; both should finish before reward-selection.
- Dense confirmation seeds 12/13 both recovered, so seed11 may not be a pure fluke, but no aggregation before full-budget eval20.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 558k/600k; 550k eval reward `4006.76 +/- 232.06`, episode length `1311.90 +/- 263.55`; rollout reward remains around `3.56e3` | clean; nearest completion trigger, continue to 600k then eval20 + plots |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 243k/300k; 240k eval reward `1873.49 +/- 581.21`, episode length `553.00 +/- 234.75`; rollout reward around `2.04e3` | clean; stable three-waypoint baseline, full-budget eval still required |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 196k/300k; 190k eval reward `1642.56 +/- 1374.33`, episode length `1400.90 +/- 1068.72`; best visible remains 180k reward `2515.25 +/- 627.60` | clean; high variance but still viable, continue |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 254k/300k; 250k eval reward `1983.94 +/- 841.65`, episode length `1483.10 +/- 1017.46`; best visible remains 240k reward `2046.83 +/- 523.76` | clean; recovery persists, confirmation waits for eval20 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail at 140k/300k; 140k eval reward `1579.00 +/- 920.39`, episode length `2132.60 +/- 970.88`; best visible remains 130k reward `1957.15 +/- 857.12` | clean; recovered from early weak phase but still mid-run |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` should be checked again soon because it is past 558k/600k.
- `medium` has shorter eval episodes than `medium_fast`, while `medium_fast` has the higher peak reward; keep both to full budget before selecting reward preset.
- Dense confirmation seeds are now encouraging but remain single-run in-progress evidence; no `aggregate_seeds.py` until both finish and pass eval20.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:24 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 566k/600k; 560k eval reward `3782.52 +/- 435.96`, episode length `1128.30 +/- 294.29`; best visible remains 550k reward `4006.76 +/- 232.06` | clean; nearest completion trigger, keep waiting for clean 600k exit |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail at 250k/300k; 250k eval reward `1617.93 +/- 803.90`, episode length `524.70 +/- 226.54`; rollout episodes continue shortening | clean; stable but eval reward dipped, continue to full budget before judging |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 203k/300k; 200k eval reward `2289.21 +/- 820.02`, episode length `878.40 +/- 683.41`; best visible remains 180k reward `2515.25 +/- 627.60` | clean; recovered again and remains a serious three-waypoint candidate |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 264k/300k; 260k eval reward `2054.33 +/- 859.22`, episode length `1231.90 +/- 735.86`; best model refreshed at 260k | clean; seed12 recovery remains real, wait for eval20 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 142k/300k; 140k eval reward `1579.00 +/- 920.39`, episode length `2132.60 +/- 970.88`; rollout reward now positive around `26.2` | clean; mid-run, no verdict |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` is close enough that the next pass should check for `exit=0` before reading long tails.
- `medium` and `medium_fast` remain both viable; `medium` has shorter episodes, `medium_fast` has higher reward peaks.
- Dense seed12 is now strongly recovered; seed13 is still too early for confirmation judgment.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | running on ouc GPU 2 | latest tail around 571k/600k; 570k eval reward `3433.37 +/- 382.47`, episode length `937.20 +/- 210.05`; best visible remains 550k reward `4006.76 +/- 232.06` | clean; near completion, check `status` first on next pass |
| `pilot_medium_s11` | running on ouc GPU 1 | latest tail around 258k/300k; 250k eval reward `1617.93 +/- 803.90`, episode length `524.70 +/- 226.54`; rollout reward stays around `2.02e3-2.04e3` | clean; stable, continue to full budget |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 209k/300k; 200k eval reward `2289.21 +/- 820.02`, episode length `878.40 +/- 683.41`; rollout reward around `1.29e3` | clean; still viable, continue |
| `confirm_medium_dense_s12` | running on 2080ti GPU 0 | latest tail around 272k/300k; 270k eval reward `2555.63 +/- 229.62`, episode length `1077.30 +/- 478.27`; best model refreshed at 270k | clean; strongest dense confirmation recovery so far, wait for full-budget eval20 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 151k/300k; 150k eval reward `2017.16 +/- 833.84`, episode length `1608.10 +/- 882.88`; best model refreshed at 150k | clean; recovery continues, still mid-run |

Notes:

- No active campaign run reached clean exit in this pass; no eval20 / visual-evidence job was submitted.
- Runtime health remains clean across inspected tails: no OOM, Traceback, NaN/Inf, or stalled log evidence.
- `chain_long` is now close enough that the next action should be `status ouc-server`; if `exit=0`, submit eval20 + `--save-plots` immediately.
- `medium` and `medium_fast` remain unresolved until full budget; do not select reward preset from intermediate eval alone.
- Dense seed12/13 both recovered, strengthening the case for dense reward confirmation, but aggregation remains blocked until both finish and eval20 passes.
- `5090` still closes SSH on port 6002, so `hard` remains unscheduled there.

### 2026-07-05 03:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_chain_long_s11` | training completed on ouc GPU 2; eval20 completed exit `0`; local result pull completed | `20/20` success, mean reward `3776.02 +/- 636.99`, mean length `1245.3`; success source `termination.success`; 101 PNG visual files | `PASS` as strongest current four-waypoint no-FLS evidence; still single seed, so not a formal claim |
| `pilot_medium_s11` | training completed on ouc GPU 1; eval20 completed exit `0`; local result pull completed | `20/20` success, mean reward `2225.25 +/- 343.93`, mean length `600.05`; success source `termination.success`; 101 PNG visual files | `PASS` as plain three-waypoint baseline |
| `confirm_medium_dense_s12` | training/eval20 completed on 2080ti GPU 0; local result pull completed | `18/20` success, mean reward `2323.13 +/- 641.57`, mean length `1260.15`; failures are `max_steps_exceeded`; success source `termination.success`; 101 PNG visual files | `PASS` for confirmation threshold, but seed variance remains until seed13 eval20 |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 266k/300k; 260k eval reward `2657.13 +/- 370.25`, episode length `654.40 +/- 271.02`; best model refreshed at 260k | clean; now the strongest medium reward-ablation candidate by training eval, wait for full-budget eval20 |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 200k/300k; 200k eval reward `2345.45 +/- 523.95`, episode length `1254.30 +/- 738.46`; best model refreshed at 200k | clean; recovery is real, but no aggregation until full-budget eval20 |
| `pilot_hard_s11` | running on ouc GPU 2 after `5090` remained unavailable | launched from FLS `obstacle_sparse_static` warm-start; model has 45-dim FLS observation input; 10k eval reward `-397.27 +/- 716.77`, episode length `1244.70 +/- 1803.79`; best stats saved | `WAIT`; early hard-task signal is weak but runtime/config are healthy |

Notes:

- `n_waypoints=2` is now explicitly treated as one target leg because `waypoints[0]` is the spawn point. These runs remain diagnostic only.
- `chain_long` is the first strong four-waypoint result: it should be promoted to confirmation seeds before any claim-like statement.
- Plain `medium` is solved at seed11, while `medium_fast` may beat it on reward; choose between them only after `medium_fast` eval20.
- Dense reward confirmation is encouraging: seeds 11 and 12 both passed eval20, seed13 is still running. Run `aggregate_seeds.py` only after seed13 completes and passes eval20.
- `hard` has finally started on ouc GPU 2 instead of waiting for `5090`; if it remains timeout/negative after meaningful budget, the next aligned action is a new hard-specific reward preset, not success/evaluator changes.

### 2026-07-05 03:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_precision_tight_s11` | submitted to idle `2080ti` GPU 0 | run id `go_20260705_034208_2080ti_wpn_precision_tight_sac_s11`; scenario `waypoint_nav/robustness/precision_tight`; budget `350000`; seed `11` | `WAIT`; diagnostic only, because `n_waypoints=2` means one target leg |

Notes:

- This job uses otherwise idle 2080ti capacity to advance the all-config campaign without stealing ouc slots from `medium_fast`, dense seed13, or `hard`.
- Even if it passes, it should not be promoted to main waypoint-navigation evidence; it only checks tighter success threshold / crossing behavior on the one-target-leg branch.

### 2026-07-05 03:45 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_fast_s11` | running on ouc GPU 3 | latest tail around 280k/300k; 270k eval reward `2565.18 +/- 265.66`, episode length `570.20 +/- 105.28`; 280k eval reward `2446.39 +/- 281.27`, episode length `457.20 +/- 76.54` | clean; near completion, eval20 trigger should come soon |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest tail around 210k/300k; 200k eval reward `2345.45 +/- 523.95`, 210k eval reward `1522.49 +/- 785.98`; best remains 200k | clean; still viable but high variance |
| `pilot_hard_s11` | running on ouc GPU 2 | latest tail around 12k/800k; 10k eval reward `-397.27 +/- 716.77`; rollout reward around `-1.66e3` with long episodes | `WAIT`; early hard-task signal weak, but runtime and FLS warm-start are valid |
| `pilot_precision_tight_s11` | running on 2080ti GPU 0 | latest tail around 17.8k/350k; rollout length around `120`, reward around `182`; no eval yet | clean; diagnostic only |
| `pilot_sensor_fls_noisy_s11` | submitted and running on ouc GPU 1 | run id `go_20260705_034459_ouc-server_wpn_sensor_fls_noisy_sac_s11`; FLS warm-start loaded from `obstacle_sparse_static`; 45-dim observation model; early rollout reward around `1.05e3` | clean; FLS-noise diagnostic branch now covered |

Notes:

- No completed run required eval submission in this pass. `medium_fast` is the nearest next trigger; submit eval20 + `--save-plots` immediately after `exit=0`.
- `5090` still closes SSH on port 6002, so it remains excluded from scheduling.
- All ouc GPUs are now occupied by `dense_s13`, `sensor_fls_noisy`, `hard`, and `medium_fast`; 2080ti is occupied by `precision_tight`.
- Remaining not-yet-launched configs after this pass are `easy`, `current_moderate`, `current_rough`, `terrain_slope`, and `obstacle_dynamic`. They are diagnostic or FLS follow-up, so launch them only when slots free without delaying main eval/confirmation work.

### 2026-07-05 03:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_medium_fast_s11` | training completed on ouc GPU 3; eval20 completed exit `0`; local result pull completed | `20/20` success, mean reward `2714.96 +/- 465.78`, mean length `639.6`; success source `termination.success`; 101 PNG visual files | `PASS`; strongest current single-seed three-waypoint reward-ablation result |
| `confirm_medium_dense_s13` | running on ouc GPU 0 | latest inspected tail around 236k/300k; 220k eval reward `2460.71 +/- 237.29`, 230k eval reward `2022.28 +/- 698.20`; best refreshed at 220k | clean; wait full budget then eval20 before seed aggregation |
| `pilot_hard_s11` | running on ouc GPU 2 | early inspected tail around 12k/800k; 10k eval reward `-397.27 +/- 716.77` | `WAIT`; hard-task signal still weak but too early to modify reward |
| `pilot_sensor_fls_noisy_s11` | running on ouc GPU 1 | latest inspected tail around 21k/600k; 20k eval reward `953.76 +/- 381.35`; FLS warm-start valid | clean; diagnostic FLS-noise branch |
| `pilot_obstacle_dynamic_s11` | submitted and running on ouc GPU 3 | run id `go_20260705_035247_ouc-server_wpn_obstacle_dynamic_sac_s11`; FLS warm-start loaded; early rollout reward around `489` after a few episodes | clean; dynamic-obstacle diagnostic branch now covered |
| `pilot_precision_tight_s11` | running on 2080ti GPU 0 | latest inspected tail around 17.8k/350k; no eval yet | clean; one-target-leg precision diagnostic |

Notes:

- `medium_reward_fast_v1` now beats plain `medium` and dense seed11/seed12 on single-seed eval reward while preserving 100% eval success. It is a strong candidate for confirmation seeds, but no claim should be made before multi-seed evaluation.
- Added planned confirmation jobs `confirm_medium_fast_s12` and `confirm_medium_fast_s13`; launch them when a suitable GPU frees up after current main/hard tasks.
- Dense confirmation remains pending on seed13; do not run `aggregate_seeds.py` until seed13 completes and has eval20 evidence.
- All `waypoint_nav` FLS branches now have either completed base evidence or active runs (`sensor_fls_noisy`, `obstacle_dynamic`, `hard`).
- Remaining unlaunched one-target-leg no-FLS diagnostics are `easy`, `current_moderate`, `current_rough`, and `terrain_slope`; skip them unless we are explicitly debugging config loading, rendering, termination, current, or terrain behavior.

### 2026-07-05 04:12 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_dense_s13` | training completed on ouc GPU 0; eval20 completed exit `0`; local result pull completed | `19/20` success, mean reward `2391.80 +/- 564.47`, mean length `605.8`; success source `termination.success`; 101 PNG visual files | `PASS`; final dense confirmation seed is now evaluated |
| `medium_reward_dense_v1` 3-seed aggregate | local aggregation completed with `aggregate_seeds.py` | seeds `11/12/13`; mean success rate `0.95 +/- 0.05`; mean reward `2402.53 +/- 85.27`; mean length `810.65 +/- 389.79`; no warnings | `PASS`; first confirmed 3-waypoint SAC baseline in this campaign |
| `confirm_medium_fast_s12` | submitted to ouc GPU 0 | run id `go_20260705_041012_ouc-server_wpn_medium_fast_confirm_s12_sac`; scenario `waypoint_nav/trainability/medium_reward_fast_v1`; seed `12`; budget `300000` | `CONTINUE`; confirmation run started, only seed differs from seed11 |
| `pilot_hard_s11` | still running on ouc GPU 2 | early hard-task signal remains weak but runtime/config are healthy | `WAIT`; no reward edit until meaningful budget evidence |
| `pilot_sensor_fls_noisy_s11` / `pilot_obstacle_dynamic_s11` | still running on ouc GPUs 1/3 | diagnostic FLS branches remain healthy | diagnostic only; not main evidence because both are one-target-leg configs |

Notes:

- Dense reward now has formal confirmation-level evidence for the 3-waypoint medium task. It is no longer just a pilot observation.
- `medium_fast` remains the challenger because seed11 had higher single-seed reward; seed12 is now running, and seed13 should launch only after another suitable slot frees up.
- Keep `n_waypoints=2` jobs out of main confirmation even if their reward is high.
- `5090` is still excluded until SSH recovers.

### 2026-07-05 04:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on ouc GPU 0 | startup clean; model input is 21-dim no-FLS; early rollout around `9.4k/300k`, reward still negative and episode length long | `WAIT`; too early for quality judgment, keep to budget |
| `pilot_hard_s11` | running on ouc GPU 2 | reached about `84k/800k`; eval improved from negative to `486.38 +/- 516.09` at 80k, but mean episode length is still near max (`3897.2/4000`) | `WAIT`; no reward edit yet because learning signal is improving but success is not proven |
| `pilot_sensor_fls_noisy_s11` | running on ouc GPU 1 | around `108k/600k`; rollout reward about `1.03e3`, episode length around `75-80` | healthy diagnostic branch |
| `pilot_obstacle_dynamic_s11` | running on ouc GPU 3 | around `71k/600k`; 70k eval reward `821.93 +/- 505.82`, mean length `185.7` | healthy diagnostic branch |
| `pilot_precision_tight_s11` | running on 2080ti GPU 0 | around `218k/350k`; rollout reward about `1.07e3`, episode length around `123-126` | healthy one-target-leg diagnostic |

Notes:

- No active run reached `exit=0` in this checkpoint, so no eval20 or result pull was triggered.
- All OUC GPUs are occupied; `medium_fast_s13` remains planned until a suitable slot frees up.
- `5090` still closes SSH on port 6002 and remains excluded.
- No reward or environment changes are justified at this checkpoint. `hard` is still timeout-heavy, but the 70k/80k eval improvement means we should wait for more budget before creating a hard-specific reward preset.

### 2026-07-05 04:15 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on ouc GPU 0 | startup and 10k eval completed; 10k eval reward `-780.25 +/- 588.41`, length `2041.90 +/- 1213.65`; rollout improved from `-1.99e3` to about `-471` by 14.4k | `WAIT`; early seed12 learning signal is moving in the right direction, no intervention |
| `pilot_hard_s11` | running on ouc GPU 2 | reached 90k/800k; 80k eval reward `486.38 +/- 516.09`, 90k eval `341.75 +/- 325.86`; episode length still high/variable | `WAIT`; still timeout-heavy, but not failed enough to justify reward preset |
| `pilot_sensor_fls_noisy_s11` | running on ouc GPU 1 | around `114k/600k`; rollout reward about `1.04e3`, episode length around `76-77` | healthy diagnostic branch |
| `pilot_obstacle_dynamic_s11` | running on ouc GPU 3 | around `76k/600k`; rollout reward about `1.01e3`, episode length around `138-148` | healthy diagnostic branch |
| `pilot_precision_tight_s11` | running on 2080ti GPU 0 | around `230k/350k`; rollout reward about `1.05e3`, episode length around `107-111` | healthy one-target-leg diagnostic |

Notes:

- No run reached `exit=0`; no eval20, rsync, or aggregation action was triggered.
- `medium_fast_s13` remains queued because all OUC GPUs and 2080ti are occupied.
- `5090` still closes SSH on port 6002.
- No reward/environment change at this checkpoint. For `hard`, wait for substantially more than 90k/800k before deciding whether a hard-specific reward preset is needed.

### 2026-07-05 04:16 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on ouc GPU 0 | reached about `21k/300k`; 20k eval reward improved to `-500.80 +/- 597.88`, length `1162.70 +/- 1228.52`; best model stats saved | `WAIT`; still early, but seed12 is improving |
| `pilot_hard_s11` | running on ouc GPU 2 | reached about `97k/800k`; 90k eval reward `341.75 +/- 325.86`, rollout reward around `-68.8` | `WAIT`; hard is still not solved but has not failed decisively |
| `pilot_sensor_fls_noisy_s11` | running on ouc GPU 1 | 120k eval reward `1044.66 +/- 56.53`, length `74.40 +/- 24.14`; around `120k/600k` total | healthy diagnostic branch |
| `pilot_obstacle_dynamic_s11` | running on ouc GPU 3 | around `84k/600k`; rollout reward about `1.02e3`, episode length around `114` | healthy diagnostic branch |
| `pilot_precision_tight_s11` | running on 2080ti GPU 0 | 240k eval reward `1019.16 +/- 55.43`, length `88.70 +/- 25.70`; around `242k/350k` total | healthy one-target-leg diagnostic |

Notes:

- No run reached `exit=0`; no eval20 or result pull was triggered.
- `medium_fast_s13` remains queued behind active OUC jobs.
- `5090` still closes SSH on port 6002.
- Continue without reward edits. The only candidate for later reward iteration is `hard`, but the run is still only ~12% through its budget.

### 2026-07-05 04:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on ouc GPU 0 | still around `21k/300k`; latest visible evidence remains 20k eval reward `-500.80 +/- 597.88`, length `1162.70 +/- 1228.52` | `WAIT`; early improvement but no conclusion |
| `pilot_hard_s11` | running on ouc GPU 2 | around `98k/800k`; latest rollout reward around `-68.8`; 90k eval reward `341.75 +/- 325.86` | `WAIT`; still timeout-heavy, not enough evidence for reward edit |
| `pilot_sensor_fls_noisy_s11` | running on ouc GPU 1 | around `126k/600k`; rollout reward about `1.05e3`, episode length around `80-85` | healthy diagnostic branch |
| `pilot_obstacle_dynamic_s11` | running on ouc GPU 3 | around `90k/600k`; rollout reward about `1.04e3`, episode length around `109-111` | healthy diagnostic branch |
| `pilot_precision_tight_s11` | running on 2080ti GPU 0 | around `252k/350k`; 250k eval reward `1059.74 +/- 76.51`, length `109.80 +/- 34.38` | healthy one-target-leg diagnostic |

Notes:

- No run reached `exit=0`; no eval20, result pull, or queue state transition was triggered.
- All OUC GPUs and 2080ti remain occupied; `medium_fast_s13` waits for the next suitable slot.
- `5090` still closes SSH on port 6002.
- Continue without reward or environment changes.

### 2026-07-05 04:23 +0800

Decision: `STOP_DIAGNOSTIC_AND_REFOCUS`

Config audit:

- Current experiment settings are selected from `gym_ocean/config/waypoint_nav/` by `--scenario waypoint_nav/...`.
- `train.py` and `evaluate.py` instantiate environments with `gym_ocean.make(scenario)`, which resolves YAML through `Config.from_yaml()` / `compose_config()`.
- `n_waypoints=2` means spawn point plus one target leg in `WaypointNavEnv`; these runs are too simple for the current objective and must remain diagnostic only.

Stopped diagnostic-only two-waypoint sessions:

| Job | Run id | Reason |
| --- | --- | --- |
| `pilot_precision_tight_s11` | `go_20260705_034208_2080ti_wpn_precision_tight_sac_s11` | one target leg; stopped to free 2080ti |
| `pilot_sensor_fls_noisy_s11` | `go_20260705_034459_ouc-server_wpn_sensor_fls_noisy_sac_s11` | one target leg FLS diagnostic; stopped to free OUC GPU 1 |
| `pilot_obstacle_dynamic_s11` | `go_20260705_035247_ouc-server_wpn_obstacle_dynamic_sac_s11` | one target leg FLS diagnostic; stopped to free OUC GPU 3 |

New multi-waypoint submissions:

| Job | Scenario | Run id | Host/GPU | Purpose |
| --- | --- | --- | --- | --- |
| `confirm_medium_fast_s13` | `waypoint_nav/trainability/medium_reward_fast_v1` | `go_20260705_042322_ouc-server_wpn_medium_fast_confirm_s13_sac` | `ouc-server` GPU 1 | third seed for 3-waypoint fast reward confirmation |
| `confirm_chain_long_s12` | `waypoint_nav/robustness/chain_long` | `go_20260705_042329_ouc-server_wpn_chain_long_confirm_s12_sac` | `ouc-server` GPU 3 | second seed for 4-waypoint no-FLS confirmation |

Notes:

- `medium_fast_s12` continues on OUC GPU 0.
- `hard_s11` continues on OUC GPU 2; no reward edit yet because the eval signal is still improving.
- Next free slot should go to `confirm_chain_long_s13`, `hard` follow-up, or evaluation of completed confirmation runs; do not relaunch two-waypoint diagnostics unless debugging a specific config/rendering/sensor bug.

### 2026-07-05 04:26 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `44k/300k`; 30k eval improved to `-311.70 +/- 508.02`, 40k eval regressed to `-458.29 +/- 660.00`; rollout reward around `-486` | `WAIT`; still early and not a failure |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | startup clean; scenario `waypoint_nav/trainability/medium_reward_fast_v1`; 21-dim no-FLS SAC; 10k eval `-485.05 +/- 1295.55`, length `542.70 +/- 801.84` | `WAIT`; just started, no intervention |
| `confirm_chain_long_s12` | running on OUC GPU 3 | startup clean; scenario `waypoint_nav/robustness/chain_long`; 21-dim no-FLS SAC; loaded medium dense pretrained model; first visible rollout around `7.6k/600k`, reward `157` | `WAIT`; warm-start path is valid |
| `pilot_hard_s11` | running on OUC GPU 2 | around `110k/800k`; eval reward improved to `1507.51 +/- 670.81`, but episode length still high at `3875.10 +/- 374.70` | `WAIT`; learning signal improving, reward edit not justified yet |

Notes:

- No run reached `exit=0`; no eval20, visual evidence, rsync, or seed aggregation was triggered.
- `2080ti` is idle but remains reserved for short sanity/eval work; do not put long confirmation training there unless OUC/5090 remain unavailable and the user explicitly accepts slower execution.
- `5090` still closes SSH on port 6002 and remains excluded.
- The active training set is now fully multi-waypoint: two `medium_fast` confirmation seeds, one `chain_long` confirmation seed, and one `hard` pilot.

### 2026-07-05 04:27 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `51k/300k`; 50k eval regressed to `-985.57 +/- 2118.24`, length `2484.40 +/- 980.15`; latest rollout reward recovered to about `-438` | `WAIT`; noisy early confirmation seed, no runtime failure |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `15k/300k`; 10k eval `-485.05 +/- 1295.55`; rollout improved from `-1.05e3` to about `-139` by 14.9k | `WAIT`; early learning signal improving |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `10k/600k`; 10k eval `240.23 +/- 176.61`, length `2256.60 +/- 1647.23`; pretrained no-FLS model loaded successfully | `WAIT`; warm-start and VecNormalize path are healthy |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible eval still 110k reward `1507.51 +/- 670.81`, length `3875.10 +/- 374.70` | `WAIT`; reward signal improving but timeout-heavy, not enough evidence for reward edit |

Notes:

- No active run reached `exit=0`; no eval20, visual evidence, rsync, or aggregation was triggered.
- No Traceback/OOM/NaN pattern was visible in the inspected tails.
- `5090` remains unavailable with SSH closing on port 6002.
- `2080ti` is idle, but no long confirmation job was placed there; keep it for short eval/sanity unless OUC becomes unavailable.

### 2026-07-05 04:29 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `59k/300k`; 50k eval remained weak at `-985.57 +/- 2118.24`, latest rollout reward improved to about `-409` | `WAIT`; noisy but alive, no failure signature |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `16.6k/300k`; 10k eval `-485.05 +/- 1295.55`; rollout reward improved to about `-111` | `WAIT`; early trend is better than seed12, keep running |
| `confirm_chain_long_s12` | running on OUC GPU 3 | latest visible eval remains 10k reward `240.23 +/- 176.61`; warm-start and VecNormalize save path are valid | `WAIT`; too early for quality judgment |
| `pilot_hard_s11` | running on OUC GPU 2 | 120k eval `1055.71 +/- 612.42`, length `3163.90 +/- 1341.77`; rollout reward around `205` by 120.7k | `WAIT`; 110k best regressed but reward signal remains positive, no reward edit yet |

Notes:

- No active run reached `exit=0`; no eval20, plots, rsync, or aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` remains unavailable; `2080ti` remains idle and reserved for short eval/sanity.
- Continue the active multi-waypoint set without adding new two-waypoint diagnostics.

### 2026-07-05 04:30 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `60k/300k`; 60k eval recovered to `-143.86 +/- 484.88`, length `2319.00 +/- 1058.29`, best model refreshed | `WAIT`; noisy but improving again after the 50k dip |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `23.5k/300k`; 20k eval dropped to `-955.75 +/- 1245.12`, length `2282.30 +/- 861.04`; latest rollout reward around `-198` | `WAIT`; early evaluation is poor but not a runtime/pipeline failure |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `21.5k/600k`; 20k eval improved to `364.85 +/- 296.86`, length `2801.20 +/- 1258.66`; best model refreshed | `WAIT`; four-waypoint confirmation seed has positive early signal |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible hard eval remains 120k `1055.71 +/- 612.42`, length `3163.90 +/- 1341.77`; rollout around `205` | `WAIT`; still timeout-heavy but not failed enough to edit reward |

Notes:

- No active run reached `exit=0`; no eval20, plots, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` remains unavailable with SSH closing on port 6002.
- `2080ti` remains idle for short eval/sanity only; no new long training was submitted.

### 2026-07-05 04:32 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `62k/300k`; 60k eval remains best visible `-143.86 +/- 484.88`, latest rollout reward improved to about `-339` | `WAIT`; improving from earlier dip, no stop signal |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `23.5k/300k`; 20k eval `-955.75 +/- 1245.12`, latest rollout reward around `-198` | `WAIT`; poor eval but still early, no runtime failure |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `21.5k/600k`; 20k eval improved to `364.85 +/- 296.86`, rollout reward around `108` | `WAIT`; positive early four-waypoint confirmation signal |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible hard eval remains 120k `1055.71 +/- 612.42`, rollout reward around `205` | `WAIT`; still too early for hard reward intervention |

Notes:

- No active run reached `exit=0`; no eval20, plots, rsync, or aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` remains unavailable; `2080ti` remains idle for short eval/sanity.
- Active set remains all multi-waypoint; no two-waypoint diagnostics were launched.

### 2026-07-05 04:39 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `84.7k/300k`; 70k eval `-142.50 +/- 376.44` refreshed best, 80k eval regressed to `-545.48 +/- 1274.15`, rollout reward about `-324` | `WAIT`; noisy but still alive, no runtime failure |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `48.9k/300k`; 40k eval recovered to `-341.10 +/- 900.57`, rollout reward about `-293` | `WAIT`; seed13 recovered from poor 30k eval, continue |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `47.5k/600k`; best visible 30k eval `408.59 +/- 660.26`, 40k eval lower at `110.96 +/- 152.75`, rollout reward about `228` | `WAIT`; four-waypoint warm-start remains healthy, too early to judge |
| `pilot_hard_s11` | running on OUC GPU 2 | around `140k/800k`; 140k eval `1577.16 +/- 781.12`, but eval length is `4000.00 +/- 0.00` | `WAIT`; reward signal improves, but timeout-heavy behavior requires final eval success/termination evidence before reward changes |

Notes:

- No active run reached `exit=0`; no eval20, plots, rsync, or aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active tmux sessions are the authority for current running jobs; older stopped two-waypoint diagnostic runs still appear as `exit=running` in metadata but are not active tmux sessions.
- The active set remains all multi-waypoint; no new `n_waypoints=2` job was launched.

### 2026-07-05 04:40 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | latest visible remains around `84.7k/300k`; 70k eval best `-142.50 +/- 376.44`, 80k eval `-545.48 +/- 1274.15`, rollout reward about `-324` | `WAIT`; no failure signature, but confirmation quality remains uncertain |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `55.9k/300k`; 50k eval `-488.96 +/- 765.26`, rollout reward about `-261` | `WAIT`; recovered from 30k collapse but has not matched seed11/seed12 yet |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `52.1k/600k`; 50k eval `294.65 +/- 212.90`, rollout reward about `229` | `WAIT`; warm-start path remains healthy, still early in 4-waypoint budget |
| `pilot_hard_s11` | running on OUC GPU 2 | around `146.9k/800k`; 140k eval `1577.16 +/- 781.12`, rollout reward about `407`; 130k/140k eval length both `4000.00 +/- 0.00` | `WAIT`; high reward with max-length eval is a future eval-consistency/failure-mode checkpoint, not enough alone to edit reward now |

Notes:

- No active run reached `exit=0`; no eval20, plots, rsync, or aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` remains idle for short eval/sanity.
- The active set remains all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- When `hard_s11` finishes, inspect `episodes.tsv` termination reasons before deciding reward changes; do not trust high shaped reward alone.

### 2026-07-05 04:42 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `90k/300k`; 90k eval `-292.78 +/- 482.77`, length `3000.00 +/- 0.00`; prior best remains 70k `-142.50 +/- 376.44` | `WAIT`; no runtime failure, but max-length eval suggests weak/timeout-prone confirmation seed |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | latest visible remains around `55.9k/300k`; 50k eval `-488.96 +/- 765.26`, rollout reward about `-261` | `WAIT`; still below useful confirmation evidence |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `52.1k/600k`; 50k eval `294.65 +/- 212.90`, rollout reward about `229` | `WAIT`; four-waypoint warm-start remains stable but early |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains around `146.9k/800k`; 140k eval `1577.16 +/- 781.12`, rollout reward about `407`; 130k/140k eval length both `4000.00 +/- 0.00` | `WAIT`; high reward is not sufficient evidence because success/termination is unknown |

Notes:

- No active run reached `exit=0`; no eval20, visual plots, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no tmux sessions and stays reserved for short eval/sanity.
- Do not launch or promote `n_waypoints=2` diagnostics. Current active set remains multi-waypoint only.
- For both `medium_fast_s12` and `hard_s11`, final `episodes.tsv` termination reasons are mandatory before any reward iteration decision.

### 2026-07-05 04:43 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `96.7k/300k`; latest eval remains 90k `-292.78 +/- 482.77`, length `3000.00 +/- 0.00`; rollout reward about `-328` | `WAIT`; alive but timeout-prone, wait for more budget and final episode evidence |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `61.5k/300k`; 60k eval improved to `408.48 +/- 483.36`, length `1868.50 +/- 979.39`; best model refreshed | `WAIT`; seed13 recovered with a useful positive signal, continue |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `60.2k/600k`; 60k eval improved to `506.90 +/- 563.12`, length `3303.80 +/- 888.60`; best model refreshed | `WAIT`; four-waypoint confirmation is improving, still early |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains around `146.9k/800k`; 140k eval `1577.16 +/- 781.12`, rollout reward about `407`; 130k/140k eval length both `4000.00 +/- 0.00` | `WAIT`; high shaped reward remains suspect until success/termination evidence exists |

Notes:

- No active run reached `exit=0`; no eval20, visual plots, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active set remains all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- `medium_fast_s13` and `chain_long_s12` now show positive eval signals; `medium_fast_s12` and `hard_s11` still need termination-level evidence before any reward iteration decision.

### 2026-07-05 04:50 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `110k/300k`; 100k eval improved to `-50.62 +/- 786.73` and refreshed best, 110k eval `-165.05 +/- 634.82`; rollout around 105.5k has reward about `-292` | `WAIT`; no runtime failure, but this seed is still weak and timeout-prone |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `80k/300k`; 60k eval best `408.48 +/- 483.36`, 70k `219.52 +/- 560.06`, 80k `321.44 +/- 646.73`; rollout around 77k has reward about `-168` | `WAIT`; positive confirmation signal persists, continue |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `80k/600k`; 80k eval `785.14 +/- 780.45`, length `3600.00 +/- 0.00`; best model refreshed | `WAIT`; reward signal improved, but max-length eval requires final success/termination evidence |
| `pilot_hard_s11` | running on OUC GPU 2 | around `162.9k/800k`; 150k eval `1519.74 +/- 1041.79`, 160k eval `1519.83 +/- 1281.70`; rollout reward around `538` | `WAIT`; high shaped reward remains promising but suspect until eval20 `success_source` and termination distribution are available |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active tmux sessions remain all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- `medium_fast_s13` is currently stronger than `medium_fast_s12`; do not decide reward iteration until the final `episodes.tsv` confirms success/termination reasons.
- `chain_long_s12` and `hard_s11` both have high-reward/max-length checkpoints; final evaluation must distinguish true completion from shaped-reward timeout behavior.

### 2026-07-05 04:52 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `116.1k/300k`; 100k eval remains best visible `-50.62 +/- 786.73`, 110k eval `-165.05 +/- 634.82`; rollout reward around `-293` | `WAIT`; still alive, but confirmation quality is weak and not yet comparable to seed11 |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `87.5k/300k`; 80k eval `321.44 +/- 646.73`, rollout reward improved to about `-126` | `WAIT`; positive signal persists and is stronger than seed12 so far |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `89.0k/600k`; 80k eval `785.14 +/- 780.45`, length `3600.00 +/- 0.00`; rollout reward about `395` | `WAIT`; improving four-waypoint warm-start, but max-length eval remains a success/timeout ambiguity |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains around `162.9k/800k`; 160k eval `1519.83 +/- 1281.70`, rollout reward about `538` | `WAIT`; no evidence yet to separate true task completion from shaped-reward timeout behavior |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active tmux sessions remain all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- Do not modify reward or success/evaluator until final `episodes.tsv` shows success source, termination reasons, and per-episode failure modes.

### 2026-07-05 04:53 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `120k/300k`; 120k eval `-105.07 +/- 476.75`, length `2707.40 +/- 877.80`; best visible still 100k `-50.62 +/- 786.73` | `WAIT`; alive but weak confirmation seed, continue until final eval evidence |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `90k/300k`; 90k eval jumped to `773.29 +/- 383.49`, length `2773.70 +/- 678.90`; best model refreshed | `WAIT`; strong positive signal, continue and later compare against seed11/seed12 via eval20 |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `90k/600k`; 90k eval improved to `946.32 +/- 586.03`, length `2601.60 +/- 1257.46`; best model refreshed | `WAIT`; four-waypoint warm-start is improving, final success/termination evidence still required |
| `pilot_hard_s11` | running on OUC GPU 2 | around `170k/800k`; 170k eval `2212.03 +/- 1112.84`, length `3758.10 +/- 551.83`; best model refreshed | `WAIT`; reward signal is strong, but high reward with long episodes remains an eval-consistency checkpoint |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active tmux sessions remain all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- `medium_fast_s13`, `chain_long_s12`, and `hard_s11` all show improved eval reward; do not turn these into claims until eval20 records `success_source`, termination distribution, VecNormalize loading, and episode evidence.

### 2026-07-05 04:55 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `127.5k/300k`; 120k eval `-105.07 +/- 476.75`, rollout reward about `-245` | `WAIT`; no runtime failure, but this remains the weakest medium-fast confirmation seed |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `97.0k/300k`; 90k eval `773.29 +/- 383.49`, rollout reward about `-71.7`; best model refreshed | `WAIT`; strong positive signal persists, continue |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `98.2k/600k`; 90k eval `946.32 +/- 586.03`, rollout reward about `486`; best model refreshed at 90k | `WAIT`; four-waypoint confirmation keeps improving, final eval20 still needed |
| `pilot_hard_s11` | running on OUC GPU 2 | around `176.7k/800k`; 170k eval `2212.03 +/- 1112.84`, rollout reward about `560`; best model refreshed at 170k | `WAIT`; promising hard-task reward, but long episodes mean success/termination evidence is mandatory |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active tmux sessions remain all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- Continue to wait rather than edit reward: current reward improvements may still be shaped-reward progress rather than verified task success.

### 2026-07-05 04:56 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `130k/300k`; 130k eval improved to `283.43 +/- 442.96`, length `2906.40 +/- 280.80`; best model refreshed | `WAIT`; seed12 has turned positive, but still needs full-budget eval20 before comparison |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `97.0k/300k`; latest visible eval remains 90k `773.29 +/- 383.49`, rollout reward about `-71.7` | `WAIT`; strong positive signal, continue |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `100k/600k`; 100k eval jumped to `2866.40 +/- 1364.42`, length `2231.60 +/- 864.97`; best model refreshed | `WAIT`; major reward improvement, but final success/termination evidence is still required |
| `pilot_hard_s11` | running on OUC GPU 2 | around `176.7k/800k`; latest visible eval remains 170k `2212.03 +/- 1112.84`, rollout reward about `560` | `WAIT`; promising hard-task signal, no eval-consistency evidence yet |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, or seed aggregation was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains reserved for short eval/sanity.
- Active tmux sessions remain all multi-waypoint; no `n_waypoints=2` diagnostic was launched or promoted.
- `chain_long_s12` now shows a very large reward jump; treat it as a hypothesis of learned behavior until `episodes.tsv` proves success source and termination distribution.

### 2026-07-05 05:02 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `140k/300k`; 140k eval improved to `523.08 +/- 730.50`, length `2976.50 +/- 70.50`; best model refreshed | `WAIT`; seed12 is now positive but still near max-length, so final eval20 is required before comparing with seed11/seed13 |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `117.3k/300k`; 110k eval improved to `901.84 +/- 751.87`, length `2774.80 +/- 498.94`; rollout reward reached about `11.1` | `WAIT`; strongest medium-fast confirmation signal so far, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `110.9k/600k`; 100k eval best remains `2866.40 +/- 1364.42`, 110k eval `2305.06 +/- 412.24`, length `3260.00 +/- 528.62` | `WAIT`; strong four-waypoint reward signal, but long episodes still require termination evidence |
| `pilot_hard_s11` | running on OUC GPU 2 | around `190k/800k`; 180k eval best `2331.41 +/- 971.74`, 190k eval `1675.41 +/- 1145.69`, length `3624.60 +/- 1126.20` | `WAIT`; hard task is learning shaped reward, but success/timeout ambiguity remains |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002.
- `2080ti` has no active tmux sessions. Its old metadata still lists `wpn_precision_tight_sac_s11` as running, but tmux is authoritative and that two-waypoint diagnostic is not active.
- Active OUC tmux sessions are all multi-waypoint mainline jobs: `medium_fast` seed12/13, `chain_long` seed12, and `hard` seed11.
- Continue to wait rather than edit reward. Current evidence is promising, but final `episodes.tsv` must prove `success_source`, termination distribution, and VecNormalize consistency.

### 2026-07-05 05:05 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `151.5k/300k`; 150k eval improved to `837.56 +/- 904.98`, length `2753.30 +/- 509.65`; best model refreshed | `WAIT`; confirmation seed is improving, but high variance and long episodes still require final eval20 |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `120k/300k`; latest eval `738.84 +/- 656.21`, length `2881.40 +/- 355.80`; best visible remains 110k `901.84 +/- 751.87` | `WAIT`; strong positive signal persists, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `121.1k/600k`; 120k eval `1836.78 +/- 1371.87`, length `3136.10 +/- 676.32`; best visible remains 100k `2866.40 +/- 1364.42` | `WAIT`; four-waypoint reward is clearly positive, but long episodes still make success/timeout ambiguous |
| `pilot_hard_s11` | running on OUC GPU 2 | around `190k/800k`; latest eval `1675.41 +/- 1145.69`, length `3624.60 +/- 1126.20`; best visible remains 180k `2331.41 +/- 971.74` | `WAIT`; hard-task learning signal remains promising but not verified as task success |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; do not schedule new work there.
- `2080ti` has no active tmux sessions; old `exit=running` metadata is stale and not treated as active work.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs.
- Do not edit reward yet. The next decision point is post-training eval20 with `success_source`, termination distribution, VecNormalize loading, and representative visual evidence.

### 2026-07-05 05:07 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `159.3k/300k`; 150k eval best `837.56 +/- 904.98`, length `2753.30 +/- 509.65`; rollout reward improved to about `-77.3` | `WAIT`; seed12 is still improving and no runtime failure is visible |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `124.7k/300k`; 120k eval `738.84 +/- 656.21`, length `2881.40 +/- 355.80`; rollout reward improved to about `61.1` | `WAIT`; positive confirmation signal persists, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `130k/600k`; 130k eval `1452.77 +/- 872.73`, length `2537.10 +/- 1146.89`; best visible remains 100k `2866.40 +/- 1364.42` | `WAIT`; reward remains positive, but final success/termination evidence is still missing |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains around `190k/800k`; 190k eval `1675.41 +/- 1145.69`, length `3624.60 +/- 1126.20`; best visible remains 180k `2331.41 +/- 971.74` | `WAIT`; hard task still needs more budget and final eval evidence |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- No inspected tail shows Traceback/OOM/NaN.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` rows are ignored.
- All active OUC sessions remain multi-waypoint mainline runs. Do not promote or relaunch `n_waypoints=2` diagnostics.
- Continue waiting. Reward signals are encouraging, but usable-model status requires eval20 with `success_source`, termination distribution, VecNormalize loading, and selected visual evidence.

### 2026-07-05 05:13 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `174.6k/300k`; 170k eval improved to `1265.97 +/- 1056.27`, length `1768.50 +/- 1117.34`; rollout reward reached about `111`; best model refreshed | `WAIT`; seed12 has moved from weak to promising, but variance remains high and final eval20 is required |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `140.4k/300k`; 140k eval `691.92 +/- 407.31`, length `2857.60 +/- 378.07`; rollout reward about `172`; best visible remains 110k `901.84 +/- 751.87` | `WAIT`; positive confirmation signal persists, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `151.0k/600k`; 150k eval `2137.96 +/- 1095.15`, length `1688.00 +/- 935.74`; best visible remains 100k `2866.40 +/- 1364.42` | `WAIT`; four-waypoint warm-start remains strong, but success/termination evidence is still missing |
| `pilot_hard_s11` | running on OUC GPU 2 | around `217.6k/800k`; 210k eval `2023.71 +/- 2156.03`, length `2432.60 +/- 1501.98`; best visible remains 180k `2331.41 +/- 971.74` | `WAIT`; hard-task shaped reward is promising, but high variance and long episodes require final eval evidence before reward edits |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` metadata is ignored.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs: `medium_fast` seed12/13, `chain_long` seed12, and `hard` seed11.
- Continue waiting. The next automatic action is eval20 with plots after any run exits cleanly, then result rsync and seed aggregation where applicable.

### 2026-07-05 05:16 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `183.8k/300k`; 180k eval improved to `1636.72 +/- 705.90`, length `2262.60 +/- 925.51`; rollout reward about `184`; best model refreshed | `WAIT`; seed12 now has a strong positive signal, but still needs clean completion and eval20 before confirmation |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | latest visible remains around `140.4k/300k`; 140k eval `691.92 +/- 407.31`, length `2857.60 +/- 378.07`; rollout reward about `172` | `WAIT`; alive and positive, but no new eval checkpoint since last monitor |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `158.6k/600k`; latest eval remains 150k `2137.96 +/- 1095.15`, length `1688.00 +/- 935.74`; rollout reward improved to about `1.21e3` | `WAIT`; four-waypoint signal remains strong, final success/termination evidence still required |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains around `217.6k/800k`; 210k eval `2023.71 +/- 2156.03`, length `2432.60 +/- 1501.98`; rollout reward about `852` | `WAIT`; hard task is still promising but too ambiguous for reward editing without eval20 episode reasons |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` metadata is ignored.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs. Continue waiting until a run exits cleanly, then submit eval20 with plots and pull standardized result artifacts.

### 2026-07-05 05:17 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | latest visible remains around `183.8k/300k`; 180k eval `1636.72 +/- 705.90`, length `2262.60 +/- 925.51`; rollout reward about `184` | `WAIT`; strong signal, but confirmation still depends on clean completion + eval20 |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `151.1k/300k`; 150k eval improved to `1159.99 +/- 737.02`, length `2310.00 +/- 955.02`; rollout reward about `229`; best model refreshed | `WAIT`; seed13 has caught up with a stronger positive signal, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `162.8k/600k`; 160k eval `999.16 +/- 806.55`, length `1724.00 +/- 1414.27`; rollout reward about `1.23e3`; best visible remains 100k `2866.40 +/- 1364.42` | `WAIT`; four-waypoint reward remains healthy, but final success/termination evidence is still required |
| `pilot_hard_s11` | running on OUC GPU 2 | around `220k/800k`; 220k eval jumped to `3487.61 +/- 828.47`, length `3615.60 +/- 530.33`; best model refreshed | `WAIT`; hard reward signal is very strong, but length near max keeps it in success/timeout ambiguity until eval20 episodes |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` metadata is ignored.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs. `medium_fast` confirmation now has two improving confirmation seeds; `hard_s11` must still prove real success via `success_source` and termination distribution before any reward iteration decision.

### 2026-07-05 05:19 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `194.9k/300k`; 190k eval improved to `2143.51 +/- 788.41`, length `1618.20 +/- 987.14`; rollout reward about `453`; best model refreshed | `WAIT`; seed12 is now a strong confirmation candidate, but still needs clean completion and eval20 evidence |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | latest visible around `151.1k/300k`; 150k eval `1159.99 +/- 737.02`, length `2310.00 +/- 955.02`; rollout reward about `229` | `WAIT`; seed13 remains positive and should continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `170k/600k`; 170k eval `1513.41 +/- 994.86`, length `2154.00 +/- 1352.48`; rollout reward remains positive | `WAIT`; four-waypoint signal is alive, but still too early for final success/timeout judgment |
| `pilot_hard_s11` | running on OUC GPU 2 | around `226.3k/800k`; 220k eval remains best visible `3487.61 +/- 828.47`, length `3615.60 +/- 530.33`; rollout reward about `924` | `WAIT`; high reward with long eval length remains an eval-consistency checkpoint, not reward-edit evidence yet |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` metadata is ignored.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs. Continue waiting; once `medium_fast_s12/s13` complete, run eval20 with plots and aggregate fast seeds against dense confirmation.

### 2026-07-05 05:20 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `200k/300k`; 200k eval `2094.79 +/- 739.50`, length `1328.10 +/- 1021.77`; best visible remains 190k `2143.51 +/- 788.41` | `WAIT`; seed12 remains very strong and episode length is improving, but final eval20 is still required |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `162.5k/300k`; 160k eval `1010.50 +/- 1054.36`, length `2437.30 +/- 687.33`; rollout reward about `265` | `WAIT`; positive but still variable, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `175.8k/600k`; 170k eval `1513.41 +/- 994.86`, length `2154.00 +/- 1352.48`; rollout reward about `1.3e3` | `WAIT`; four-waypoint training remains alive, but final success/termination evidence is not available yet |
| `pilot_hard_s11` | running on OUC GPU 2 | around `226.3k/800k`; 220k eval remains best visible `3487.61 +/- 828.47`, length `3615.60 +/- 530.33`; rollout reward about `924` | `WAIT`; high shaped reward remains promising but ambiguous until eval20 reports `success_source` and termination distribution |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` metadata is ignored.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs. Continue waiting; do not edit reward from interim shaped reward alone.

### 2026-07-05 05:27 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `220k/300k`; 220k eval improved to `2568.38 +/- 385.58`, length `961.60 +/- 417.42`; best model refreshed | `WAIT`; seed12 is very strong and episode length is now much shorter, but confirmation still requires clean completion and eval20 |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `180k/300k`; 170k eval improved to `1481.33 +/- 934.92`, length `989.70 +/- 688.42`, then 180k eval `1149.61 +/- 443.19`, length `2503.80 +/- 944.54` | `WAIT`; seed13 has a real positive signal but remains variable, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `190k/600k`; 180k eval improved to `3207.27 +/- 587.94`, length `2305.60 +/- 728.31`; 190k eval `2577.47 +/- 1317.17`, length `1984.00 +/- 1069.48` | `WAIT`; four-waypoint warm-start is promising, but final success/termination evidence is still mandatory |
| `pilot_hard_s11` | running on OUC GPU 2 | around `240k/800k`; 220k eval remains best visible `3487.61 +/- 828.47`, length `3615.60 +/- 530.33`; 240k eval `3042.26 +/- 1169.05`, length `3412.80 +/- 834.29` | `WAIT`; high reward remains promising but long episodes keep it in success/timeout ambiguity until eval20 |

Notes:

- No active run reached `exit=0`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs; log mtimes are fresh.
- `5090` still closes SSH on port 6002; keep it out of the scheduling pool.
- `2080ti` has no active tmux sessions; stale `exit=running` metadata is ignored.
- Active OUC tmux sessions remain all multi-waypoint mainline jobs. Continue waiting; do not relaunch or promote `n_waypoints=2` diagnostics.

### 2026-07-05 05:28 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `225.8k/300k`; latest eval remains 220k `2568.38 +/- 385.58`, length `961.60 +/- 417.42`; rollout reward about `932` | `WAIT`; strong confirmation trajectory, but no clean exit/eval20 yet |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `184.6k/300k`; latest eval remains 180k `1149.61 +/- 443.19`, length `2503.80 +/- 944.54`; rollout reward about `472` | `WAIT`; positive but still variable, continue to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `198.1k/600k`; latest eval remains 190k `2577.47 +/- 1317.17`, length `1984.00 +/- 1069.48`; rollout reward about `1.42e3` | `WAIT`; four-waypoint signal remains healthy, final success/termination evidence still required |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains 240k eval `3042.26 +/- 1169.05`, length `3412.80 +/- 834.29`; tmux still active | `WAIT`; no new failure evidence, but high reward remains ambiguous until final eval20 episode reasons |

Notes:

- No active run has written `exit_code`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the four active run logs.
- `5090` remains unavailable; `2080ti` has no active tmux sessions.
- Continue waiting; the next action is still eval20 + plots immediately after any active run exits cleanly.

### 2026-07-05 05:29 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | latest visible remains around `225.8k/300k`; 220k eval `2568.38 +/- 385.58`, length `961.60 +/- 417.42`; rollout reward about `932` | `WAIT`; strong seed12 confirmation trajectory, no clean exit/eval20 yet |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `190k/300k`; 190k eval improved to `2014.82 +/- 789.98`, length `1924.70 +/- 924.84`; best model refreshed | `WAIT`; seed13 is catching up and now has a stronger confirmation signal, continue full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `200k/600k`; 200k eval `2393.07 +/- 897.97`, length `2671.60 +/- 940.79`; best visible remains 180k `3207.27 +/- 587.94` | `WAIT`; four-waypoint signal remains healthy, but final success/termination evidence is still missing |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains 240k eval `3042.26 +/- 1169.05`, length `3412.80 +/- 834.29`; process still active | `WAIT`; no failure evidence, but success/timeout ambiguity remains until eval20 |

Notes:

- No active run has written `exit_code`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf. `ps` shows all four `train.py` processes alive with CPU activity; GPU util is low but nonzero on all OUC cards.
- `5090` remains unavailable; `2080ti` has no active tmux sessions.
- Continue waiting; do not relaunch or promote `n_waypoints=2` diagnostics, and do not edit reward from interim shaped reward alone.

### 2026-07-05 05:31 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `237.8k/300k`; 230k eval `1893.00 +/- 1169.43`, length `1695.60 +/- 908.95`; best visible remains 220k `2568.38 +/- 385.58`; rollout reward about `1.26e3` | `WAIT`; strong seed12 confirmation trajectory, but no clean exit/eval20 yet |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `198.8k/300k`; latest eval remains 190k `2014.82 +/- 789.98`, length `1924.70 +/- 924.84`; rollout reward about `671` | `WAIT`; seed13 signal is improving, continue full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `207.9k/600k`; 200k eval `2393.07 +/- 897.97`, length `2671.60 +/- 940.79`; rollout reward about `1.46e3` | `WAIT`; four-waypoint signal remains healthy, final success/termination evidence is still missing |
| `pilot_hard_s11` | running on OUC GPU 2 | around `253.2k/800k`; 250k eval `2379.08 +/- 1394.34`, length `2898.90 +/- 1346.64`; rollout reward about `1.19e3`; best visible remains 220k `3487.61 +/- 828.47` | `WAIT`; high reward remains promising but success/timeout ambiguity remains until eval20 |

Notes:

- No active run has written `exit_code`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf. `ps` shows all four `train.py` processes alive with CPU activity; log mtimes are fresh.
- `5090` remains unavailable; `2080ti` has no active tmux sessions.
- Continue waiting; the next action remains eval20 + plots immediately after any active run exits cleanly.

### 2026-07-05 05:33 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `240k/300k`; 240k eval `2508.75 +/- 568.36`, length `992.50 +/- 410.30`; best visible remains 220k `2568.38 +/- 385.58` | `WAIT`; seed12 remains strong and close to completion, but no clean exit/eval20 yet |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `200k/300k`; 200k eval improved to `2456.91 +/- 879.51`, length `1551.40 +/- 786.55`; best model refreshed | `WAIT`; seed13 now has a strong confirmation signal, continue full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `215.9k/600k`; 210k eval `2673.31 +/- 882.35`, length `2307.40 +/- 878.45`; rollout reward about `1.53e3` | `WAIT`; four-waypoint signal remains healthy, final success/termination evidence is still missing |
| `pilot_hard_s11` | running on OUC GPU 2 | latest visible remains 250k eval `2379.08 +/- 1394.34`, length `2898.90 +/- 1346.64`; process still active with CPU activity | `WAIT`; no failure evidence, but log has no newer metric yet and success/timeout ambiguity remains until eval20 |

Notes:

- No active run has written `exit_code`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf. `ps` shows all four `train.py` processes alive with CPU activity; OUC GPU util is low but nonzero.
- `5090` remains unavailable; `2080ti` has no active tmux sessions.
- Continue waiting; do not stop `hard_s11` solely because the latest visible eval is old while its process is active.

### 2026-07-05 05:34 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | running on OUC GPU 0 | around `246.9k/300k`; latest eval remains 240k `2508.75 +/- 568.36`, length `992.50 +/- 410.30`; rollout reward about `1.48e3`; best visible remains 220k `2568.38 +/- 385.58` | `WAIT`; seed12 remains strong and close to completion, but no clean exit/eval20 yet |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | around `205.1k/300k`; latest eval remains 200k `2456.91 +/- 879.51`, length `1551.40 +/- 786.55`; rollout reward about `770`; best model refreshed at 200k | `WAIT`; seed13 now has a strong confirmation signal, continue full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | latest visible remains around `215.9k/600k`; 210k eval `2673.31 +/- 882.35`, length `2307.40 +/- 878.45`; rollout reward about `1.53e3` | `WAIT`; four-waypoint signal remains healthy, final success/termination evidence is still missing |
| `pilot_hard_s11` | running on OUC GPU 2 | around `260k/800k`; 260k eval `2796.52 +/- 1046.58`, length `3123.20 +/- 1190.39`; best visible remains 220k `3487.61 +/- 828.47` | `WAIT`; high reward remains promising but success/timeout ambiguity remains until eval20 |

Notes:

- No active run has written `exit_code`; no eval20, visual examples, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf. `ps` shows all four `train.py` processes alive with CPU activity; log mtimes are fresh.
- `5090` remains unavailable; `2080ti` has no active tmux sessions.
- Continue waiting; do not edit reward from interim shaped reward alone.

### 2026-07-05 05:54 +0800

Decision: `COMPLETED` for `confirm_medium_fast_s12`; `CONTINUE` for active training set

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s12` | completed on OUC GPU 0, run `go_20260705_041012_ouc-server_wpn_medium_fast_confirm_s12_sac` | clean `exit_code=0`; 300k training eval `2447.37 +/- 253.62`, length `511.30 +/- 114.59`; post-run eval20 success rate `1.0`, mean reward `2681.69 +/- 413.43`, mean length `802.2`; `success_source=termination.success`; VecNormalize loaded | `COMPLETED`; result pulled locally and visual examples generated |
| `confirm_medium_fast_s13` | running on OUC GPU 1 | latest visible around `244.9k/300k`; 240k eval `2476.62 +/- 297.53`, length `733.80 +/- 385.06`; best model refreshed | `CONTINUE`; seed13 remains strong and should run to full budget |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `250k/600k`; 250k eval `2740.35 +/- 1107.18`, length `2331.20 +/- 891.41`; best visible 230k `3384.73 +/- 1043.83` | `CONTINUE`; four-waypoint confirmation remains healthy, final eval20 still required |
| `pilot_hard_s11` | running on OUC GPU 2 | around `285k/800k`; 280k eval `3255.07 +/- 946.53`, length `3251.00 +/- 949.00`; best visible 270k `3900.82 +/- 579.45` | `WAIT`; hard task has strong shaped reward, but success/timeout ambiguity remains until eval20 episode reasons |
| `confirm_chain_long_s13` | launched on OUC GPU 0, run `go_20260705_055214_ouc-server_wpn_chain_long_confirm_s13_sac` | command started with `--scenario waypoint_nav/robustness/chain_long`, seed 13, 600k, same no-FLS medium-dense pretrained model and `--pretrained-lr 0.0001`; startup log shows SAC 21-dim actor/critic and VecNormalize enabled | `CONTINUE`; third no-FLS four-waypoint seed is now running |

Artifacts:

- Pulled local result: `algorithms/baseline/result/waypoint_nav/trainability/medium_reward_fast_v1_sac_seed12_20260705_041017/`.
- Evaluation evidence: `evaluation.json`, `episodes.tsv`, `metrics/results_summary.json`.
- Visual evidence: `evaluations/media/visual_examples/visual_manifest.json` and `VISUAL_EVIDENCE.md`.
- Selected visual examples: typical success episode 20, fastest success episode 1, longest success episode 10.

Notes:

- `medium_fast_s12` confirms the three-waypoint fast reward preset on seed 12; do not aggregate fast preset until seed 13 has eval20.
- No reward edit was made. `hard_s11` is still waiting for final termination evidence before any reward iteration.
- `5090` remains unavailable. `2080ti` has no active tmux and is still reserved for sanity/eval only.

### 2026-07-05 06:04 +0800

Decision: `COMPLETED` for `medium_reward_fast_v1` 3-seed confirmation

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_fast_s13` | completed on OUC GPU 1, run `go_20260705_042322_ouc-server_wpn_medium_fast_confirm_s13_sac` | clean `exit_code=0`; 300k training eval `2741.42 +/- 242.29`, length `689.10 +/- 271.94`; post-run eval20 success rate `1.0`, mean reward `2673.63 +/- 467.24`, mean length `620.9`; `success_source=termination.success`; VecNormalize loaded | `COMPLETED`; result pulled locally and visual examples generated |
| `medium_reward_fast_v1` aggregate | local aggregation `medium_reward_fast_v1_seeds_summary_s11_s12_s13.json` | `n_seeds=3`; success rate `1.000 +/- 0.000`; mean reward `2690.09 +/- 21.91`; mean length `687.57 +/- 99.71`; all seeds included, no warnings | `COMPLETED`; this is now the strongest confirmed three-waypoint no-FLS SAC baseline |
| `confirm_chain_long_s12` | running on OUC GPU 3 | latest visible around `290k/600k`; 290k eval `2991.96 +/- 1114.03`, length `2176.50 +/- 949.13`; best visible 280k `3407.56 +/- 1203.86` | `CONTINUE`; four-waypoint confirmation remains healthy |
| `confirm_chain_long_s13` | running on OUC GPU 0 | around `20k/600k`; 20k eval `386.72 +/- 329.19`, length `705.30 +/- 1008.98`; best model refreshed | `CONTINUE`; early startup healthy |
| `pilot_hard_s11` | running on OUC GPU 2 | around `315k/800k`; 310k eval `3921.80 +/- 830.44`, length `2662.50 +/- 1004.76`; best model refreshed | `WAIT`; promising hard-task signal, but no reward edit until final eval20 termination evidence |

Artifacts:

- Seed13 result: `algorithms/baseline/result/waypoint_nav/trainability/medium_reward_fast_v1_sac_seed13_20260705_042326/`.
- Seed13 visual evidence: `evaluations/media/visual_examples/visual_manifest.json` and `VISUAL_EVIDENCE.md`.
- Fast preset visual evidence is now indexed for all three seeds: seed11/seed12/seed13 each has typical, fastest, and longest successful episode examples.
- Aggregate: `algorithms/baseline/result/waypoint_nav/trainability/medium_reward_fast_v1_seeds_summary_s11_s12_s13.json`.

Notes:

- `medium_reward_fast_v1` has now surpassed the earlier dense preset on robustness of success rate: fast 3-seed success `1.00 +/- 0.00` vs dense 3-seed success `0.95 +/- 0.05`.
- Keep `chain_long_s12/s13` running to complete four-waypoint no-FLS confirmation. Do not launch new two-waypoint diagnostics.
- No reward edit was made.

### 2026-07-05 06:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `320k/600k`; 320k eval `3443.06 +/- 690.04`, length `1636.70 +/- 512.21`; best model refreshed | `CONTINUE`; four-waypoint confirmation is improving and should complete full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0 | around `56k/600k`; 50k eval `1007.22 +/- 487.41`, length `964.90 +/- 874.02`; best model refreshed | `CONTINUE`; early seed13 chain-long signal is healthy |
| `pilot_hard_s11` | running on OUC GPU 2 | around `340k/800k`; 340k eval `3300.46 +/- 1519.29`, length `2455.20 +/- 891.86`; best visible 310k `3921.80 +/- 830.44` | `WAIT`; high reward remains promising, but final eval20 termination distribution is required before reward edits |

Notes:

- No active run has written `exit_code`; no eval20 or rsync was triggered in this monitor pass.
- Remote log scan found no Traceback/OOM/NaN/Inf.
- `5090` still closes SSH on port 6002; `2080ti` has no active tmux sessions and remains sanity/eval only.
- Continue waiting. The next concrete action is eval20 + plots for `chain_long_s12`, `chain_long_s13`, or `hard_s11` immediately after a clean `exit_code=0`.

### 2026-07-05 06:10 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `330k/600k`; 330k eval `3686.35 +/- 600.13`, length `1653.20 +/- 538.36`; best model refreshed | `CONTINUE`; four-waypoint confirmation keeps improving and should complete full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0 | around `60k/600k`; 60k eval `1090.83 +/- 381.24`, length `2059.50 +/- 726.67`; best model refreshed | `CONTINUE`; seed13 is early but learning signal is healthy |
| `pilot_hard_s11` | running on OUC GPU 2 | around `342k/800k`; 340k eval `3300.46 +/- 1519.29`, length `2455.20 +/- 891.86`; best visible 310k `3921.80 +/- 830.44` | `WAIT`; hard reward remains promising, but reward edits wait for final eval20 termination distribution |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf.
- Active OUC sessions are all multi-waypoint mainline runs. No two-waypoint diagnostic was launched or promoted.
- `5090` still closes SSH; `2080ti` remains idle and reserved for sanity/eval only.

### 2026-07-05 06:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `360k/600k`; 350k eval `3349.48 +/- 768.31`, length `1247.40 +/- 426.72`; 360k eval `3325.62 +/- 825.87`, length `2028.70 +/- 943.37`; best remains 330k `3686.35 +/- 600.13` | `CONTINUE`; four-waypoint confirmation remains healthy, no stop signal |
| `confirm_chain_long_s13` | running on OUC GPU 0 | around `84.8k/600k`; 80k eval `991.14 +/- 815.37`, length `1497.20 +/- 1142.69`; best remains 60k `1090.83 +/- 381.24` | `CONTINUE`; seed13 is still early and learning signal is positive |
| `pilot_hard_s11` | running on OUC GPU 2 | around `363.6k/800k`; 360k eval `3805.37 +/- 1002.61`, length `1963.20 +/- 913.92`; best remains 310k `3921.80 +/- 830.44` | `WAIT`; hard task remains promising, but success/timeout evidence still requires final eval20 |

Notes:

- No active run has written `exit_code`; no eval20, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf, and all three authoritative tmux sessions are alive.
- `remote_experiment.py status` still shows stale `exit=running` rows for stopped two-waypoint FLS diagnostics, but those rows have no active tmux session and remain ignored.
- At this checkpoint, active mainline runs used config-selected multi-waypoint scenarios: `waypoint_nav/robustness/chain_long` (`n_waypoints=4`) and `waypoint_nav/trainability/hard` (`n_waypoints=4`). Two-waypoint configs remained diagnostic only.

### 2026-07-05 06:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3 | around `365.5k/600k`; 360k eval `3325.62 +/- 825.87`, length `2028.70 +/- 943.37`; rollout reward about `3.08e3`; best remains 330k `3686.35 +/- 600.13` | `CONTINUE`; no-FLS four-waypoint confirmation remains healthy |
| `confirm_chain_long_s13` | running on OUC GPU 0 | around `90.7k/600k`; 90k eval `850.98 +/- 406.24`, length `1825.80 +/- 1272.71`; best remains 60k `1090.83 +/- 381.24`; rollout reward about `483` | `CONTINUE`; early seed13 progress is positive but still far from full-budget evidence |
| `pilot_hard_s11` | running on OUC GPU 2 | around `375.1k/800k`; 370k eval `3260.48 +/- 1450.77`, length `1972.10 +/- 1206.69`; rollout reward about `2.94e3`; best remains 310k `3921.80 +/- 830.44` | `WAIT`; high reward signal persists, but reward edits remain blocked on final eval20 termination distribution |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Authoritative tmux sessions are alive for the three multi-waypoint runs. GPU memory is low because these SB3 runs are CPU/env-step bound enough that `nvidia-smi` is not a reliable completion signal.
- `remote_experiment.py status` still contains stale `exit=running` rows from older stopped or orphaned runs; active tmux sessions remain the authority.
- GPU 1 is idle, but no new two-waypoint diagnostic or hard seed is launched before the current hard pilot has final eval evidence.

### 2026-07-05 06:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `370.2k/600k`; 370k eval `3173.70 +/- 1269.75`, length `1319.50 +/- 470.73`; best remains 330k `3686.35 +/- 600.13`; process at ~100% CPU | `CONTINUE`; four-waypoint confirmation is still active and useful |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `99.8k/600k`; latest eval remains 90k `850.98 +/- 406.24`, length `1825.80 +/- 1272.71`; rollout reward about `472`; process at ~100% CPU | `CONTINUE`; seed13 is early and should keep running |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `375.1k/800k`; latest eval remains 370k `3260.48 +/- 1450.77`, length `1972.10 +/- 1206.69`; process at ~100% CPU though log mtime did not advance in this minute | `WAIT`; not a stop signal yet, final eval20 still required before reward edits |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the active run tails.
- Stale `remote_experiment.py status` rows from old dense seed5/6 and stopped two-waypoint/FLS diagnostics remain ignored because they are not backed by active authoritative tmux sessions for this campaign.
- Do not launch new two-waypoint training. Do not launch `hard` seed12/13 before seed11 has completed eval20 and termination-reason inspection.

### 2026-07-05 06:23 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `375.2k/600k`; latest eval remains 370k `3173.70 +/- 1269.75`, length `1319.50 +/- 470.73`; rollout reward about `3.15e3`; process at ~100% CPU | `CONTINUE`; four-waypoint no-FLS confirmation is progressing |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `100k/600k`; 100k eval `1257.42 +/- 638.77`, length `2812.40 +/- 1117.69`; best model refreshed | `CONTINUE`; seed13 improved and should continue full budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `380k/800k`; 380k eval `3669.29 +/- 644.73`, length `2844.80 +/- 942.54`; best remains 310k `3921.80 +/- 830.44`; process at ~100% CPU | `WAIT`; strong but still ambiguous until eval20 confirms success and termination reasons |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- Stale `remote_experiment.py status` rows are still present for old/orphaned runs; active tmux sessions and live PIDs are the authority.
- Keep GPU 1 idle rather than filling it with diagnostic two-waypoint work; next launch should be driven by clean completion evidence or a clear reward-iteration plan.

### 2026-07-05 06:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `382.3k/600k`; 380k eval `3926.00 +/- 355.91`, length `1758.60 +/- 490.92`; best model refreshed; process at ~100% CPU | `CONTINUE`; four-waypoint no-FLS confirmation improved again |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `109.7k/600k`; latest eval remains 100k `1257.42 +/- 638.77`, length `2812.40 +/- 1117.69`; rollout reward about `560`; process at ~100% CPU | `CONTINUE`; seed13 is progressing and should continue full budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `381.9k/800k`; latest eval remains 380k `3669.29 +/- 644.73`, length `2844.80 +/- 942.54`; rollout reward about `3.06e3`; process at ~100% CPU | `WAIT`; promising but still needs final eval20 success/termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- `chain_long_s12` refreshed best model at 380k, so stopping early would discard useful confirmation evidence.
- Continue ignoring stale `remote_experiment.py status` rows that are not backed by current tmux sessions.

### 2026-07-05 06:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `389.4k/600k`; latest eval remains 380k `3926.00 +/- 355.91`, length `1758.60 +/- 490.92`; rollout reward about `3.25e3`; process at ~100% CPU | `CONTINUE`; confirmation remains healthy after the 380k best refresh |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `110k/600k`; 110k eval `1271.02 +/- 619.88`, length `2023.20 +/- 875.60`; best model refreshed again | `CONTINUE`; seed13 is catching up and should continue |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `389.7k/800k`; latest eval remains 380k `3669.29 +/- 644.73`, length `2844.80 +/- 942.54`; rollout reward about `3.13e3`; process at ~100% CPU | `WAIT`; still promising, still no final success/termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- `chain_long_s13` refreshed best model at 110k, so the third chain-long seed is producing useful confirmation signal.
- Continue waiting for clean completion before eval/visual evidence; no two-waypoint training was launched.

### 2026-07-05 06:27 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `390k/600k`; 390k eval `3324.15 +/- 978.32`, length `1670.30 +/- 702.47`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; still healthy, no completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | latest visible remains 110k eval `1271.02 +/- 619.88`, length `2023.20 +/- 875.60`; best remains 110k; process at ~100% CPU | `CONTINUE`; log did not expose a newer eval in this poll, but process is live |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `390k/800k`; 390k eval `2864.63 +/- 1674.57`, length `1799.20 +/- 1064.84`; best remains 310k `3921.80 +/- 830.44`; process at ~100% CPU | `WAIT`; no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- Active tmux sessions and live PIDs remain the authority; stale `remote_experiment.py status` rows remain ignored.
- Continue full-budget training for `chain_long_s12/s13` and `hard_s11`.

### 2026-07-05 06:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `410k/600k`; 400k eval `3507.15 +/- 1159.79`, length `1840.70 +/- 788.92`; 410k eval `2964.49 +/- 1407.33`, length `2174.70 +/- 954.08`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; four-waypoint confirmation remains healthy and has not reached full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `136k/600k`; 130k eval `2937.91 +/- 1152.40`, length `2151.90 +/- 895.88`; best model refreshed at 130k; process at ~100% CPU | `CONTINUE`; seed13 has started catching up and should continue |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `410k/800k`; 410k eval `4136.42 +/- 298.94`, length `1672.30 +/- 265.17`; best model refreshed at 410k; process at ~100% CPU | `CONTINUE`; hard task signal improved, but reward edits still wait for final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, visual evidence, rsync, aggregation, or reward edit was triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- Active tmux sessions remain all multi-waypoint mainline runs selected by `--scenario` from `gym_ocean/config/waypoint_nav`.
- Do not relaunch or promote `n_waypoints=2` diagnostics. The next concrete action remains eval20 + plots immediately after a clean training `exit_code=0`.

### 2026-07-05 06:37 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `423k/600k`; 420k eval `3662.84 +/- 348.05`, length `1191.20 +/- 235.13`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; confirmation is healthy and still below full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `140k/600k`; 140k eval `1945.30 +/- 699.98`, length `2246.90 +/- 1088.00`; best remains 130k `2937.91 +/- 1152.40`; process at ~100% CPU | `CONTINUE`; seed13 is still early but has a clear learning signal |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `419k/800k`; latest eval remains 410k `4136.42 +/- 298.94`, length `1672.30 +/- 265.17`; best was refreshed at 410k; process at ~100% CPU | `CONTINUE`; hard task continues improving, but final eval20 is still required before any reward edit |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in the active run tails.
- `remote_experiment.py status` still reports stale `exit=running` rows from older stopped/orphaned runs; the three active tmux sessions above remain authoritative.
- Queue TSV remains unchanged because `confirm_chain_long_s12`, `confirm_chain_long_s13`, and `pilot_hard_s11` are still correctly `running_remote`.

### 2026-07-05 06:39 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `428k/600k`; latest eval remains 420k `3662.84 +/- 348.05`, length `1191.20 +/- 235.13`; rollout reward around `3.32e3`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `144k/600k`; latest eval remains 140k `1945.30 +/- 699.98`, length `2246.90 +/- 1088.00`; rollout reward around `839`; best remains 130k `2937.91 +/- 1152.40`; process at ~100% CPU | `CONTINUE`; still early but progressing |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `419k/800k`; latest eval remains 410k `4136.42 +/- 298.94`, length `1672.30 +/- 265.17`; best was refreshed at 410k; process at ~100% CPU | `CONTINUE`; no stop signal, and no reward edit before final eval20 |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- `hard_s11` log did not expose a newer eval in this poll, but the PID is alive at ~100% CPU, so this is not treated as stale.
- Queue TSV remains unchanged; the active training set is still the three multi-waypoint mainline runs.

### 2026-07-05 06:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `432k/600k`; 430k eval `3308.61 +/- 921.16`, length `1614.90 +/- 912.39`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `144k/600k`; latest visible eval remains 140k `1945.30 +/- 699.98`, length `2246.90 +/- 1088.00`; best remains 130k `2937.91 +/- 1152.40`; process at ~100% CPU | `CONTINUE`; seed13 remains early, keep running |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `420k/800k`; 420k eval `4125.23 +/- 1054.33`, length `2296.30 +/- 794.84`; best remains 410k `4136.42 +/- 298.94`; process at ~100% CPU | `CONTINUE`; hard task remains promising but still needs final eval20 before reward decisions |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- Active tmux sessions remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `438k/600k`; latest eval remains 430k `3308.61 +/- 921.16`, length `1614.90 +/- 912.39`; rollout reward around `3.31e3`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `150k/600k`; 150k eval `2054.81 +/- 601.23`, length `3388.00 +/- 585.54`; best remains 130k `2937.91 +/- 1152.40`; process at ~100% CPU | `CONTINUE`; still early but producing regular eval evidence |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `426k/800k`; latest eval remains 420k `4125.23 +/- 1054.33`, length `2296.30 +/- 794.84`; rollout reward around `3.52e3`; best remains 410k `4136.42 +/- 298.94`; process at ~100% CPU | `CONTINUE`; promising, but final eval20 termination evidence is still required before reward edits |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- `remote_experiment.py status` still includes stale `exit=running` rows from older runs; active tmux sessions and live PIDs remain authoritative.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:43 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `442k/600k`; 440k eval `3784.00 +/- 325.35`, length `1141.00 +/- 264.04`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `154k/600k`; 150k eval `2054.81 +/- 601.23`, length `3388.00 +/- 585.54`; best remains 130k `2937.91 +/- 1152.40`; process at ~100% CPU | `CONTINUE`; still early, regular eval evidence continues |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `432k/800k`; 430k eval `3794.97 +/- 647.67`, length `1911.60 +/- 1078.95`; best remains 410k `4136.42 +/- 298.94`; process at ~100% CPU | `CONTINUE`; promising but final eval20 termination evidence is still required before reward edits |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- Active tmux sessions and live PIDs remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `461k/600k`; 460k eval `3729.74 +/- 621.61`, length `1508.90 +/- 726.79`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `170k/600k`; 170k eval `3199.82 +/- 1178.48`, length `1996.60 +/- 888.70`; best refreshed at 170k; process at ~100% CPU | `CONTINUE`; seed13 is improving and still far below full budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `445k/800k`; 440k eval `3651.07 +/- 1515.73`, length `2202.10 +/- 984.11`; best remains 410k `4136.42 +/- 298.94`; process at ~100% CPU | `CONTINUE`; no reward edit before final eval20 and termination evidence |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- Active tmux sessions remain the three multi-waypoint mainline runs selected by `--scenario` from `gym_ocean/config/waypoint_nav`.
- Queue TSV remains unchanged because `confirm_chain_long_s12`, `confirm_chain_long_s13`, and `pilot_hard_s11` are still correctly `running_remote`.

### 2026-07-05 06:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `466k/600k`; latest eval remains 460k `3729.74 +/- 621.61`, length `1508.90 +/- 726.79`; rollout reward around `3.45e3`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `174k/600k`; latest eval remains 170k `3199.82 +/- 1178.48`, length `1996.60 +/- 888.70`; rollout reward around `1.13e3`; best remains 170k; process at ~100% CPU | `CONTINUE`; improving but still early in the confirmation budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `450k/800k`; 450k eval `4248.65 +/- 433.52`, length `1531.90 +/- 390.23`; best refreshed at 450k; process at ~100% CPU | `CONTINUE`; strong signal, but final eval20 termination evidence is still required before reward or seed-confirmation decisions |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Remote log scan found no Traceback/OOM/NaN/Inf in active tails.
- `hard_s11` now has a stronger interim best, but reward changes remain deferred until final `episodes.tsv` termination reasons are available.
- Active tmux sessions and live PIDs remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.

### 2026-07-05 06:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `477k/600k`; 470k eval `3756.91 +/- 434.64`, length `1543.10 +/- 726.39`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; confirmation still healthy and below full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `183k/600k`; 180k eval `2670.07 +/- 1373.21`, length `1988.80 +/- 921.45`; best remains 170k `3199.82 +/- 1178.48`; process at ~100% CPU | `CONTINUE`; seed13 is progressing but still early |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `453k/800k`; latest eval remains 450k `4248.65 +/- 433.52`, length `1531.90 +/- 390.23`; best remains 450k; process at ~100% CPU | `CONTINUE`; promising, but no reward edit or seed-confirmation launch before final eval20 |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- Active tmux sessions remain the three multi-waypoint mainline runs selected by `--scenario` from `gym_ocean/config/waypoint_nav`.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:53 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `480k/600k`; 480k eval `3531.70 +/- 941.13`, length `1486.60 +/- 769.94`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `183k/600k`; latest eval remains 180k `2670.07 +/- 1373.21`, length `1988.80 +/- 921.45`; best remains 170k `3199.82 +/- 1178.48`; process at ~100% CPU | `CONTINUE`; still early, continue collecting confirmation evidence |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `460k/800k`; 460k eval `4103.24 +/- 808.25`, length `1805.70 +/- 775.43`; best remains 450k `4248.65 +/- 433.52`; process at ~100% CPU | `CONTINUE`; strong but not final, no reward edit before eval20 termination evidence |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- Active tmux sessions and live Python processes remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:55 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `482k/600k`; latest eval remains 480k `3531.70 +/- 941.13`, length `1486.60 +/- 769.94`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `191k/600k`; 190k eval `3369.58 +/- 932.01`, length `2158.30 +/- 785.99`; process at ~100% CPU | `CONTINUE`; seed13 signal is strengthening, keep running to budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `466k/800k`; latest eval remains 460k `4103.24 +/- 808.25`, length `1805.70 +/- 775.43`; best remains 450k `4248.65 +/- 433.52`; process at ~100% CPU | `CONTINUE`; promising, but final eval20 termination evidence is still required before reward decisions |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- Active tmux sessions remain the three multi-waypoint mainline runs selected by `--scenario` from `gym_ocean/config/waypoint_nav`.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:57 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `493k/600k`; 490k eval `3642.67 +/- 865.30`, length `1260.60 +/- 352.71`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, still below full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `197k/600k`; latest eval remains 190k `3369.58 +/- 932.01`, length `2158.30 +/- 785.99`; process at ~100% CPU | `CONTINUE`; seed13 signal remains promising and needs full-budget evidence |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `466k/800k`; latest eval remains 460k `4103.24 +/- 808.25`, length `1805.70 +/- 775.43`; best remains 450k `4248.65 +/- 433.52`; process at ~100% CPU | `CONTINUE`; no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- Active tmux sessions and live Python processes remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 06:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `498k/600k`; latest eval remains 490k `3642.67 +/- 865.30`, length `1260.60 +/- 352.71`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, approaching full-budget completion |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `200k/600k`; 200k eval `2841.47 +/- 1211.03`, length `2412.30 +/- 1243.15`; process at ~100% CPU | `CONTINUE`; signal remains positive but still early in budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `473k/800k`; 470k eval `3848.46 +/- 829.17`, length `1632.00 +/- 839.91`; best remains 450k `4248.65 +/- 433.52`; process at ~100% CPU | `CONTINUE`; no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- Active tmux sessions and live Python processes remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 07:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `508k/600k`; 500k eval `3898.11 +/- 356.99`, length `1739.60 +/- 789.68`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; very close to prior best, keep running to full budget |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `204k/600k`; latest eval remains 200k `2841.47 +/- 1211.03`, length `2412.30 +/- 1243.15`; process at ~100% CPU | `CONTINUE`; still early in confirmation budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `480k/800k`; 480k eval `3925.35 +/- 1133.55`, length `1974.80 +/- 1071.20`; best remains 450k `4248.65 +/- 433.52`; process at ~100% CPU | `CONTINUE`; no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- Active tmux sessions and live Python processes remain authoritative; stale `exit=running` rows from older orphaned runs remain ignored.
- Queue TSV remains unchanged because all three active jobs are still correctly `running_remote`.

### 2026-07-05 07:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | running on OUC GPU 3, PID `2761706` | around `532k/600k`; 530k eval `3749.22 +/- 286.20`, length `1200.90 +/- 178.37`; best remains 380k `3926.00 +/- 355.91`; process at ~100% CPU | `CONTINUE`; healthy and close to full-budget completion, wait for exit before eval20 |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `231k/600k`; 230k eval `2628.89 +/- 1499.76`, length `1828.30 +/- 847.24`; best remains 210k `3443.98 +/- 952.47`; process at ~100% CPU | `CONTINUE`; still early in confirmation budget |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `505k/800k`; 500k eval `3674.10 +/- 1124.02`, length `1878.30 +/- 780.36`; best remains 450k `4248.65 +/- 433.52`; process at ~100% CPU | `CONTINUE`; strong interim signal but reward/edit decisions remain blocked until final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; eval20, result rsync, visual examples, seed aggregation, and reward changes were not triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` still closes SSH on port `6002`; do not schedule high-budget follow-up there yet.
- `2080ti` has no active tmux but remains a light eval/sanity node only; do not move `hard` long-training confirmation there.
- Queue TSV remains unchanged because `confirm_chain_long_s12`, `confirm_chain_long_s13`, and `pilot_hard_s11` are still correctly `running_remote`.

### 2026-07-05 07:31 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s12` | training completed on OUC GPU 3, exit `0`; eval run `go_20260705_072816_ouc-server_eval_wpn_chain_long_confirm_s12_sac` completed exit `0` | eval20: `20/20` success, mean reward `3778.75 +/- 597.41`, mean length `1243.85`; termination reasons all `success`; success source `termination.success`; VecNormalize loaded from `vec_normalize.pkl`; visual evidence written under `evaluations/media/visual_examples/` | `COMPLETED`; queue row upgraded to `eval_completed_confirmation_pass` |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `314k/600k`; 310k eval `3229.61 +/- 1219.47`, length `1573.60 +/- 767.11`; no Traceback/OOM/NaN/Inf | `CONTINUE`; wait for full budget before chain-long aggregation |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `570k/800k`; 570k eval `3417.53 +/- 997.52`, length `2080.00 +/- 1273.34`; best remains 550k `4240.61 +/- 396.62` from recent monitor window; no Traceback/OOM/NaN/Inf | `CONTINUE`; no reward edit or seed confirmation before final eval20 termination evidence |

Notes:

- Local result sync completed for `algorithms/baseline/result/waypoint_nav/robustness/chain_long_sac_seed12_20260705_042333/`.
- Visual examples selected from `episodes.tsv`: typical success episode `12`, fastest success episode `15`, longest success episode `8`; no failure example because all 20 evaluation episodes succeeded.
- Single-run artifact verifier: `python3 .agents/skills/artifact-layout/scripts/verify_research_artifacts.py --mode pilot` returned `WARN` with no failures; only warning is the expected train-script placeholder `validation_verdict`, which must be upgraded before final confirmation/claim.
- Do not aggregate `chain_long` yet: seed13 is still running.
- GPU 1 and GPU 3 are free, but no new `hard` confirmation seed is launched until `pilot_hard_s11` has final eval20 evidence.

### 2026-07-05 07:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `327k/600k`; 320k eval `2963.43 +/- 1569.17`, length `1453.00 +/- 644.73`; best remains 270k `3457.96 +/- 986.30`; process at ~100% CPU | `CONTINUE`; still mid-budget, no eval20 or aggregation yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `580k/800k`; 580k eval `3950.52 +/- 945.15`, length `1271.40 +/- 558.03`; best remains 540k `4322.75 +/- 414.98`; process at ~100% CPU | `CONTINUE`; healthy high-difficulty pilot, no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no new eval20 or result sync was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- OUC GPU 1 and GPU 3 are idle, but follow-up `hard` confirmation seeds remain gated on `pilot_hard_s11` final evaluation.
- Stale `.remote_runs` rows from older orphaned jobs remain ignored because no corresponding tmux session exists.

### 2026-07-05 07:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `340k/600k`; 340k eval `3220.33 +/- 1378.87`, length `1628.10 +/- 1014.53`; best remains 270k `3457.96 +/- 986.30`; process at ~100% CPU | `CONTINUE`; healthy but not complete, wait for full-budget eval20 |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `590k/800k`; 590k eval `4280.21 +/- 487.62`, length `1647.00 +/- 513.40`; best remains 540k `4322.75 +/- 414.98`; process at ~100% CPU | `CONTINUE`; strong high-difficulty signal, but reward/edit/confirmation decisions still wait for final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- OUC GPU 1 and GPU 3 are idle, but reserved for upcoming eval or evidence-driven follow-up rather than premature `hard` confirmation.
- Stale `.remote_runs` rows such as stopped FLS diagnostic jobs remain ignored because active tmux sessions are authoritative.

### 2026-07-05 07:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `348k/600k`; latest eval remains 340k `3220.33 +/- 1378.87`, length `1628.10 +/- 1014.53`; best remains 270k `3457.96 +/- 986.30`; process at ~100% CPU | `CONTINUE`; no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `592k/800k`; latest eval remains 590k `4280.21 +/- 487.62`, length `1647.00 +/- 513.40`; best remains 540k `4322.75 +/- 414.98`; process at ~100% CPU | `CONTINUE`; promising but no reward edit or seed confirmation before final eval20 |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 07:43 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `353k/600k`; 350k eval `3728.23 +/- 741.05`, length `1356.90 +/- 331.58`; this is the current seed13 best; process at ~100% CPU | `CONTINUE`; signal improved, still no full-budget completion |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `597k/800k`; latest eval remains 590k `4280.21 +/- 487.62`, length `1647.00 +/- 513.40`; best remains 540k `4322.75 +/- 414.98`; process at ~100% CPU | `CONTINUE`; no reward edit or seed confirmation before final eval20 |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- OUC GPU 1 and GPU 3 remain idle; they are intentionally held for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 07:45 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `360k/600k`; 360k eval `3528.52 +/- 699.32`, length `1473.50 +/- 460.03`; best remains 350k `3728.23 +/- 741.05`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `605k/800k`; 600k eval `4124.88 +/- 653.05`, length `1577.00 +/- 640.88`; best remains 540k `4322.75 +/- 414.98`; process at ~100% CPU | `CONTINUE`; high-difficulty signal remains strong, still wait for final eval20 before reward/seed decisions |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 07:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `363k/600k`; latest eval remains 360k `3528.52 +/- 699.32`, length `1473.50 +/- 460.03`; best remains 350k `3728.23 +/- 741.05`; process at ~100% CPU | `CONTINUE`; healthy confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `605k/800k`; latest eval remains 600k `4124.88 +/- 653.05`, length `1577.00 +/- 640.88`; best remains 540k `4322.75 +/- 414.98`; process at ~100% CPU | `CONTINUE`; wait for final eval20 before reward/seed decisions |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 07:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `390k/600k`; 390k eval `3925.90 +/- 535.28`, length `1269.90 +/- 254.96`; this is the current seed13 best; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `624k/800k`; 620k eval `4532.85 +/- 552.82`, length `1693.20 +/- 521.89`; this is the current hard pilot best; process at ~100% CPU | `CONTINUE`; high-difficulty FLS signal improved, but reward edits and seed12/13 confirmation remain gated on final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up instead of launching premature `hard` confirmation seeds.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 07:57 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `402k/600k`; 400k eval `3631.70 +/- 847.55`, length `1506.00 +/- 731.01`; best remains 390k `3925.90 +/- 535.28`; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `636k/800k`; 630k eval `3925.90 +/- 1341.91`, length `1486.80 +/- 648.65`; best remains 620k `4532.85 +/- 552.82`; process at ~100% CPU | `CONTINUE`; high-difficulty FLS pilot remains healthy, no reward edit or seed12/13 confirmation before final eval20 |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 07:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `410k/600k`; 410k eval `3859.06 +/- 473.78`, length `1244.20 +/- 217.39`; best remains 390k `3925.90 +/- 535.28`; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `642k/800k`; 640k eval `3702.46 +/- 1678.84`, length `1624.50 +/- 839.68`; best remains 620k `4532.85 +/- 552.82`; process at ~100% CPU | `CONTINUE`; hard pilot still healthy despite noisy eval variance, no reward edit before final eval20 |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `418k/600k`; latest eval remains 410k `3859.06 +/- 473.78`, length `1244.20 +/- 217.39`; best remains 390k `3925.90 +/- 535.28`; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `648k/800k`; latest eval remains 640k `3702.46 +/- 1678.84`, length `1624.50 +/- 839.68`; best remains 620k `4532.85 +/- 552.82`; process at ~100% CPU | `CONTINUE`; hard pilot remains healthy, no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:03 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `423k/600k`; 420k eval `3701.61 +/- 969.88`, length `1254.80 +/- 301.56`; best remains 390k `3925.90 +/- 535.28`; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `653k/800k`; 650k eval `4075.44 +/- 329.71`, length `1032.40 +/- 160.20`; best remains 620k `4532.85 +/- 552.82`; process at ~100% CPU | `CONTINUE`; hard pilot remains healthy, no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `439k/600k`; 430k eval `3139.80 +/- 1136.39`, length `1068.20 +/- 206.54`; best remains 390k `3925.90 +/- 535.28`; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `663k/800k`; 660k eval `4376.99 +/- 263.34`, length `1429.10 +/- 324.11`; best remains 620k `4532.85 +/- 552.82`; process at ~100% CPU | `CONTINUE`; hard pilot remains strong, no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0, PID `2971991` | around `450k/600k`; 450k eval `3490.10 +/- 1188.26`, length `1453.90 +/- 744.93`; best remains 390k `3925.90 +/- 535.28`; process at ~100% CPU | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2, PID `2662183` | around `670k/800k`; 670k eval `4376.06 +/- 600.92`, length `1421.80 +/- 624.56`; best remains 620k `4532.85 +/- 552.82`; process at ~100% CPU | `CONTINUE`; hard pilot remains strong, no reward edit before final eval20 termination evidence |

Notes:

- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Tail scan found no Traceback/OOM/NaN/Inf in active logs.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:14 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `470k/600k`; 460k eval `3511.67 +/- 365.26`, length `1152.50 +/- 246.88`; 470k eval `3399.37 +/- 970.66`, length `1198.50 +/- 602.61`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `686k/800k`; 680k eval `4286.24 +/- 295.00`, length `1297.40 +/- 335.66`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains strong, no reward edit before final eval20 termination evidence |

Notes:

- Active tmux sessions are only `confirm_chain_long_s13` and `pilot_hard_s11`; older `.remote_runs` rows for stopped diagnostic FLS jobs are ignored because no tmux session exists.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:16 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `478k/600k`; latest eval remains 470k `3399.37 +/- 970.66`, length `1198.50 +/- 602.61`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `692k/800k`; 690k eval `4056.59 +/- 458.21`, length `1225.80 +/- 390.15`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains strong, no reward edit before final eval20 termination evidence |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `482k/600k`; 480k eval `3399.01 +/- 1013.67`, length `1182.30 +/- 428.61`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `692k/800k`; latest eval remains 690k `4056.59 +/- 458.21`, length `1225.80 +/- 390.15`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains strong, no reward edit before final eval20 termination evidence |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `486k/600k`; latest eval remains 480k `3399.01 +/- 1013.67`, length `1182.30 +/- 428.61`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `698k/800k`; latest eval remains 690k `4056.59 +/- 458.21`, length `1225.80 +/- 390.15`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains strong, no reward edit before final eval20 termination evidence |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `491k/600k`; 490k eval `3854.58 +/- 346.13`, length `1420.90 +/- 588.62`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `704k/800k`; 700k eval `3213.39 +/- 1575.84`, length `975.40 +/- 447.55`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains alive but high-variance, wait for full-budget eval20 termination evidence before reward edits |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `496k/600k`; latest eval remains 490k `3854.58 +/- 346.13`, length `1420.90 +/- 588.62`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `707k/800k`; latest eval remains 700k `3213.39 +/- 1575.84`, length `975.40 +/- 447.55`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains alive but high-variance, wait for full-budget eval20 termination evidence before reward edits |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:24 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `505k/600k`; 500k eval `3314.70 +/- 850.06`, length `1579.80 +/- 838.32`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `714k/800k`; 710k eval `3535.57 +/- 1259.37`, length `976.20 +/- 440.21`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains alive but high-variance, wait for full-budget eval20 termination evidence before reward edits |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `511k/600k`; 510k eval `3339.03 +/- 1142.99`, length `1005.70 +/- 412.27`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `718k/800k`; latest eval remains 710k `3535.57 +/- 1259.37`, length `976.20 +/- 440.21`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains alive but high-variance, wait for full-budget eval20 termination evidence before reward edits |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `514k/600k`; latest eval remains 510k `3339.03 +/- 1142.99`, length `1005.70 +/- 412.27`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; healthy four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `720k/800k`; 720k eval `4292.43 +/- 531.31`, length `1333.90 +/- 453.63`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot recovered from prior high-variance eval, still wait for full-budget eval20 termination evidence before reward edits |

Notes:

- Active tmux sessions are still `confirm_chain_long_s13` and `pilot_hard_s11`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, or reward edit was triggered.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- OUC GPU 1 and GPU 3 remain idle; keep them available for upcoming eval20 or evidence-driven follow-up.
- Queue TSV remains unchanged because both active jobs are still correctly `running_remote`.

### 2026-07-05 08:32 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `530k/600k`; 520k eval `3693.98 +/- 431.89`, length `1161.40 +/- 200.40`; 530k eval `3458.81 +/- 987.98`, length `1157.00 +/- 302.68`; best remains 390k `3925.90 +/- 535.28` | `CONTINUE`; active four-waypoint confirmation run, no full-budget completion yet |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `731k/800k`; 730k eval `3996.00 +/- 393.20`, length `1056.60 +/- 245.14`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; active four-waypoint FLS hard pilot, wait for full-budget eval20 termination evidence before reward edits or seed12/13 confirmation |

Config-source audit:

- At this checkpoint, active mainline runs were config-selected multi-waypoint scenarios: `waypoint_nav/robustness/chain_long` (`n_waypoints=4`, no-FLS, `max_steps=3600`) and `waypoint_nav/trainability/hard` (`n_waypoints=4`, FLS, `max_steps=4000`).
- Training/evaluation environments are selected by `--scenario waypoint_nav/...`; `train.py` instantiates `gym_ocean.make(scenario)` and snapshots `config/env_preset.yaml` plus `config/resolved_env.yaml`.
- `--config algorithms/baseline/drl/configs/sac.yaml` is the SAC algorithm config only. Environment difficulty is not encoded in the algorithm YAML or ad hoc remote command parameters.
- `n_waypoints=2` configs remain diagnostic only because `WaypointNavEnv` treats `waypoints[0]` as spawn, leaving only one target leg. Do not launch, promote, or aggregate two-waypoint runs as main model evidence.
- Current queue statuses remain unchanged: `confirm_chain_long_s13` and `pilot_hard_s11` are still `running_remote`; no eval20, result sync, seed aggregation, or reward edit was triggered in this check.

### 2026-07-05 08:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `548k/600k`; 540k eval `4013.87 +/- 437.08`, length `1224.20 +/- 254.45`, and saved a new best VecNormalize snapshot; latest rollout around 548685 steps with reward mean about `3.65e+03` | `CONTINUE`; strong four-waypoint confirmation signal, wait for full budget before eval20 and chain-long aggregation |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `746k/800k`; 740k eval `3672.91 +/- 1276.92`, length `1007.20 +/- 413.64`; rollout reward mean about `4.03e+03`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains healthy but noisy, no reward edit or seed12/13 launch before final eval20 termination evidence |

Notes:

- Active tmux sessions are still only `confirm_chain_long_s13` and `pilot_hard_s11`; stale `.remote_runs` rows for two-waypoint FLS diagnostics remain ignored because no matching tmux session exists.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`), so active work stays on `ouc-server`.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, reward edit, or new training submission was triggered.

### 2026-07-05 08:37 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `552k/600k`; 550k eval `3524.85 +/- 800.98`, length `1402.10 +/- 773.33`; best remains 540k `4013.87 +/- 437.08` with VecNormalize snapshot saved | `CONTINUE`; four-waypoint confirmation remains healthy, wait for full budget before eval20 and aggregation |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `750k/800k`; 750k eval `3699.34 +/- 1973.90`, length `1681.70 +/- 812.37`; rollout reward mean about `4.03e+03`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; hard pilot remains noisy but alive, wait for final eval20 termination evidence before reward edits or seed12/13 confirmation |

Notes:

- Active tmux sessions are still only `confirm_chain_long_s13` and `pilot_hard_s11`; stale two-waypoint `.remote_runs` rows are ignored because no matching tmux session exists.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`).
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, reward edit, or new training submission was triggered.

### 2026-07-05 08:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `557k/600k`; latest visible eval remains 550k `3524.85 +/- 800.98`, length `1402.10 +/- 773.33`; best remains 540k `4013.87 +/- 437.08` with VecNormalize snapshot saved | `CONTINUE`; wait for full budget before eval20 and chain-long aggregation |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `752k/800k`; latest visible eval remains 750k `3699.34 +/- 1973.90`, length `1681.70 +/- 812.37`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; high variance but no runtime failure, wait for final eval20 termination evidence before reward edits or seed12/13 confirmation |

Notes:

- Active tmux sessions are still only `confirm_chain_long_s13` and `pilot_hard_s11`; stale two-waypoint `.remote_runs` rows are ignored because no matching tmux session exists.
- Latest tails show no Traceback/OOM/NaN/Inf.
- `5090` remains unavailable (`Connection closed by 111.228.32.202 port 6002`).
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, reward edit, or new training submission was triggered.

### 2026-07-05 08:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | running on OUC GPU 0; tmux session present | around `570k/600k`; 560k eval `3851.26 +/- 301.24`, length `1287.10 +/- 288.11`; 570k eval `3756.03 +/- 473.09`, length `1144.70 +/- 299.34`; best remains 540k `4013.87 +/- 437.08` | `CONTINUE`; near full budget, wait for completion before eval20 and chain-long seed aggregation |
| `pilot_hard_s11` | running on OUC GPU 2; tmux session present | around `761k/800k`; 760k eval `3899.12 +/- 1332.82`, length `1168.50 +/- 470.19`; rollout reward mean about `4.0e+03`; best remains 620k `4532.85 +/- 552.82` | `CONTINUE`; noisy but healthy hard pilot, no reward edit or seed12/13 launch before final eval20 |

Notes:

- Short 30s polling from 08:39 to 08:41 still showed both active tmux sessions present.
- Latest tails show no Traceback/OOM/NaN/Inf.
- No active run has written `exit_code`; no eval20, result sync, visual example generation, seed aggregation, reward edit, or new training submission was triggered.

### 2026-07-05 09:08 +0800

Decision: `INSPECT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_chain_long_s13` | training completed on OUC GPU 0, exit `0`; eval run completed exit `0` | eval20: `19/20` success, mean reward `3616.81`, mean length `1167.55`; only failure is episode 5 `attitude_exceeded`; visual examples written under `evaluations/media/visual_examples/` | `COMPLETED`; chain_long 3-seed aggregate finished with success rate `0.983 +/- 0.029` |
| `pilot_hard_s11` | training completed on OUC GPU 2, exit `0`; eval run completed exit `0` | eval20: `15/20` success, mean reward `3675.70`, mean length `1870.15`; failures: 3 `max_steps_exceeded`, 2 `attitude_exceeded`; visual examples written under `evaluations/media/visual_examples/` | `INSPECT`; original hard pilot failed the `success_rate>=0.8_eval20` gate, so do not launch hard seed12/13 confirmation |
| `pilot_hard_reward_stability_s11` | planned only | new config `waypoint_nav/trainability/hard_reward_stability_v1` loads as 4-waypoint FLS hard task and passed local 20-episode env validation | `BLOCKED_BY_SYNC`; Git-only remote discipline requires committing/pushing the new preset before remote submit |

Config-source audit:

- Training commands for completed mainline runs used `--scenario waypoint_nav/...`; environment settings were loaded from `gym_ocean/config/waypoint_nav/` and snapshotted into each run's `config/env_preset.yaml` / `config/resolved_env.yaml`.
- `--config algorithms/baseline/drl/configs/sac.yaml` is algorithm config only. It does not carry waypoint count, current, terrain, FLS, obstacle, reward, or success semantics.
- Current `gym_ocean.config.list_configs()` sees 17 waypoint_nav configs: 10 diagnostic one-target-leg presets and 7 mainline/reward-iteration presets with `n_waypoints>=3`.
- `n_waypoints=2` configs remain diagnostic only; do not launch, promote, aggregate, or compare them as evidence that the main WaypointNav task is solved.
- Queue TSV was updated: `chain_long` is `eval_completed_confirmation_pass`, original `hard` is `eval_completed_pilot_fail`, and `hard_reward_stability_v1` is `planned_needs_git_sync`.

### 2026-07-05 09:16 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | submitted to OUC GPU 0, run id `go_20260705_091617_ouc-server_wpn_hard_reward_stability_s11` | remote sync reset OUC worktree to commit `209127d`; command uses `--scenario waypoint_nav/trainability/hard_reward_stability_v1`, SAC config, seed 11, 400k steps, and warm-start from original hard seed11 best model with lr `0.00008` | `CONTINUE`; initial tail shows scenario loaded, 45-dim FLS SAC architecture matched, pretrained model loaded, TensorBoard logging started |

Notes:

- Commit `209127d` was pushed to `origin/main` before submit so the Git-only remote sync discipline is satisfied.
- The new preset passed local `validate_env.py --config waypoint_nav/trainability/hard_reward_stability_v1 --episodes 20 --verbose` before remote launch.
- Queue TSV was updated from `planned_needs_git_sync` to `running_remote`.
- Next action: monitor for first eval checkpoint; after exit `0`, run eval20 with plots and compare failure distribution against original hard (`3 max_steps`, `2 attitude`, success rate `0.75`).

### 2026-07-05 09:18 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | process CPU about `108%`, GPU0 util about `9%`, TensorBoard event file exists, run layout has `RUN_CONTEXT.json`, `metrics.json`, config snapshots, `RUN_NOTE.md`, and `commands.sh`; stdout still at SB3 startup/model-architecture block | `WAIT`; process and artifacts are alive, but no rollout/eval checkpoint has printed yet |

Notes:

- `RUN_CONTEXT.json` records scenario `waypoint_nav/trainability/hard_reward_stability_v1`, seed 11, `formal_candidate`, `total_timesteps=400000`, and VecNormalize enabled with best/final stats contract.
- No Traceback/OOM/NaN/Inf is visible in the remote run log.
- Do not judge reward quality yet; wait for at least the first eval checkpoint or completion.

### 2026-07-05 09:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | first eval at 10k steps: mean reward `291.04 +/- 383.66`, mean length `1988.80 +/- 1780.10`; `evaluations.npz`, `best_model.zip`, and `vec_normalize.pkl` written at 09:20; rollout around 10,150 steps, FPS about 46 | `CONTINUE`; runtime healthy, first checkpoint produced comparable VecNormalize-aligned artifacts |

Notes:

- The 10 eval episode lengths were mixed (`47`, `53`, `53`, `446`, `743`, `2546`, and four `4000`-step episodes), so timeout behavior still needs later checkpoints and final eval20.
- No Traceback/OOM/NaN/Inf is visible. This is too early for reward iteration; continue to budget unless later checkpoints show persistent failure or runtime faults.

### 2026-07-05 09:24 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | 20k eval: mean reward `550.24 +/- 509.67`, mean length `1300.60 +/- 1241.16`; checkpoint improved from 10k reward `291.04` and length `1988.80`; new `best_model.zip` and aligned `vec_normalize.pkl` saved | `CONTINUE`; learning signal improved and timeout count in eval sample dropped, still too early for a gate decision |

Notes:

- 20k eval episode lengths: `930`, `424`, `1905`, `390`, `241`, `3150`, `4000`, `1026`, `569`, `371`; only one episode hit max steps in this checkpoint sample.
- Rollout at about 23,745 steps reports reward mean around `245`, FPS about 50, no Traceback/OOM/NaN/Inf.
- Continue to configured 400k budget; do not launch seed12/13 until eval20 after completion proves the pilot gate.

### 2026-07-05 09:27 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | 30k eval: mean reward `487.93 +/- 498.73`, mean length `813.60 +/- 1131.59`; rollout around 34,193 steps reports reward mean about `429`, FPS about 52 | `CONTINUE`; length keeps improving, reward remains high-variance, no runtime fault |

Notes:

- 30k eval episode lengths: `66`, `154`, `599`, `1076`, `503`, `68`, `1232`, `284`, `4000`, `154`; still one max-steps episode in this 10-episode eval sample.
- 20k remains the current best by mean reward (`550.24`), so `best_model.zip` / `vec_normalize.pkl` remain aligned to that checkpoint unless later eval improves it.
- Do not change reward from this early non-monotonic signal; continue to budget and judge via final eval20 success/termination distribution.

### 2026-07-05 09:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | 40k eval: mean reward `726.69 +/- 665.31`, mean length `563.00 +/- 463.08`; rollout around 44,407 steps reports reward mean about `489`, FPS about 53; new best model and VecNormalize stats saved | `CONTINUE`; early reward iteration is trending in the intended direction, but still needs full-budget and eval20 evidence |

Notes:

- 40k eval episode lengths: `1089`, `509`, `62`, `556`, `410`, `235`, `1300`, `1273`, `137`, `59`; no max-steps episode in this checkpoint sample.
- Compared with original hard eval20 failure pattern (`3 max_steps`, `2 attitude`, success rate `0.75`), this checkpoint is encouraging on timeout reduction, but not enough to launch confirmation seeds.
- Continue to configured 400k budget; final decision requires eval20 success source, termination distribution, VecNormalize consistency, and visual evidence.

### 2026-07-05 09:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | 50k eval: mean reward `839.02 +/- 1297.75`, mean length `1993.40 +/- 1504.39`; this is a new best by reward, with aligned `best_model.zip` / `vec_normalize.pkl` saved | `CONTINUE`; reward potential improved, but timeout instability returned in this checkpoint sample |

Notes:

- 50k eval episode lengths: `458`, `2792`, `571`, `486`, `4000`, `309`, `1976`, `1342`, `4000`, `4000`; 3/10 hit max steps.
- Do not treat the higher reward as a solved-task signal yet: the high std and max-steps tail mean final eval20 termination distribution remains decisive.
- Continue running to budget; next check should watch whether 60k/70k reduce the long-tail timeouts or merely increase shaped reward.

### 2026-07-05 09:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797` | 60k eval: mean reward `924.51 +/- 787.11`, mean length `924.40 +/- 705.41`; new best model and aligned VecNormalize stats saved; process still running with no exit code | `CONTINUE`; reward improved again and max-steps tail is absent in this checkpoint sample |

Notes:

- 60k eval episode lengths: `49`, `417`, `1033`, `1185`, `511`, `518`, `865`, `319`, `2325`, `2022`; no max-steps episode.
- The timeout signal is better than 50k, but high variance remains. Continue to 400k and use final eval20 for the gate.
- Do not start confirmation seeds yet; this is still single-seed pilot evidence.

### 2026-07-05 09:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 70k eval: mean reward `1143.90 +/- 583.83`, mean length `1429.60 +/- 1335.85`; new best model and aligned VecNormalize stats saved | `CONTINUE`; reward trend is positive, but timeout tail remains visible |

Notes:

- 70k eval episode lengths: `957`, `4000`, `112`, `901`, `1592`, `4000`, `820`, `826`, `369`, `719`; 2/10 hit max steps.
- This checkpoint improves shaped reward relative to original hard, but it is not sufficient to declare the hard task solved because final eval20 success source and termination distribution are still missing.
- Continue to the configured 400k budget. Do not launch seed12/13 and do not edit reward until the completed pilot has eval20 evidence.

### 2026-07-05 09:43 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 80k eval: mean reward `1556.21 +/- 1303.10`, mean length `1609.70 +/- 1307.48`; new best model and aligned VecNormalize stats saved | `CONTINUE`; reward signal is stronger, but high variance and one timeout remain |

Notes:

- 80k eval episode lengths: `1760`, `510`, `71`, `3146`, `2768`, `2133`, `459`, `104`, `4000`, `1146`; 1/10 hit max steps.
- The increasing reward is promising but not enough for a pilot pass because reward variance remains large and final eval20 success/termination evidence is still absent.
- Continue toward 400k. Keep queue status `running_remote`; no confirmation seeds and no reward edit before final eval20.

### 2026-07-05 09:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | no new eval checkpoint after 80k; rollout tail advanced to about `85,164` timesteps, `ep_rew_mean` about `722`, FPS about `51` | `CONTINUE`; process and logs are alive, no Traceback/OOM/NaN visible |

Notes:

- `evaluations.npz` still ends at 80k, so do not update pilot gate yet.
- Next decisive checkpoint should be 90k; continue monitoring. No queue change, no confirmation seeds, no reward edit.

### 2026-07-05 09:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 90k eval: mean reward `2123.70`, mean length `1368.10`; `evaluations.npz` updated at 09:46 | `CONTINUE`; reward signal improved sharply, but one timeout remains |

Notes:

- 90k eval episode lengths: `51`, `4000`, `1490`, `1159`, `1696`, `1919`, `571`, `1006`, `818`, `971`; 1/10 hit max steps.
- Checkpoint curve now shows reward growth from `1556.21` at 80k to `2123.70` at 90k, while max-step count remains nonzero.
- Continue to the configured 400k budget. Keep queue status `running_remote`; final eval20 remains the decision gate before confirmation seeds or any further reward edit.

### 2026-07-05 09:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | no new eval checkpoint after 90k; rollout tail advanced to about `95,315` timesteps, `ep_rew_mean` about `865`, FPS about `51` | `CONTINUE`; runtime is healthy and logs continue to advance |

Notes:

- `evaluations.npz` still ends at 90k. The next expected eval checkpoint is 100k.
- No Traceback/OOM/NaN is visible in the tail. Keep queue status `running_remote`; do not launch confirmation seeds or edit reward before completed eval20.

### 2026-07-05 09:49 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | no new eval checkpoint after 90k; rollout tail advanced to about `98,969` timesteps, `ep_rew_mean` about `928`, FPS about `51` | `CONTINUE`; process remains healthy and is close to the 100k eval checkpoint |

Notes:

- `evaluations.npz` still ends at 90k. Wait for the 100k checkpoint before updating training-quality judgment.
- No Traceback/OOM/NaN is visible in the tail. Queue remains `running_remote`.

### 2026-07-05 09:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 100k eval: mean reward `1743.53 +/- 832.66`, mean length `1163.80 +/- 618.19`; rollout tail advanced to about `102,685` timesteps | `CONTINUE`; reward dipped from 90k, but timeout tail disappeared in this checkpoint |

Notes:

- 100k eval episode lengths: `1510`, `763`, `1183`, `54`, `856`, `2558`, `1473`, `1037`, `1377`, `827`; 0/10 hit max steps.
- Compared with original hard eval20 (`3 max_steps`, `2 attitude`, success rate `0.75`), the no-timeout checkpoint is promising, but final eval20 is still required before a pilot pass.
- Continue to 400k. Keep queue status `running_remote`; do not launch seed12/13 or edit reward before completion and eval20.

### 2026-07-05 09:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | no new eval checkpoint after 100k; rollout tail advanced to about `107,657` timesteps, `ep_rew_mean` about `1020`, FPS about `51` | `CONTINUE`; runtime remains healthy and reward rollout keeps improving |

Notes:

- `evaluations.npz` still ends at 100k. The next expected eval checkpoint is 110k.
- No Traceback/OOM/NaN is visible in the tail. Queue remains `running_remote`; no confirmation seeds or reward edits before completed eval20.

### 2026-07-05 09:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 110k eval: mean reward `2475.61 +/- 1534.74`, mean length `1988.40 +/- 1114.49`; new best model and aligned VecNormalize stats saved | `CONTINUE`; reward reached a new high, but timeout tail returned |

Notes:

- 110k eval episode lengths: `1290`, `2759`, `1421`, `1635`, `716`, `1164`, `4000`, `3454`, `660`, `2785`; 1/10 hit max steps.
- Compared with 100k, reward improved (`1743.53` -> `2475.61`) but mean length worsened and timeout tail returned. This is not a pilot pass yet.
- Continue to 400k. Final eval20 remains the decision gate before confirmation seeds or any further reward edit.

### 2026-07-05 09:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | no new eval checkpoint after 110k; rollout tail remains around `117,437` timesteps, `ep_rew_mean` about `1060`, FPS about `50` | `CONTINUE`; no runtime fault visible, waiting for 120k eval |

Notes:

- `evaluations.npz` still ends at 110k. The next expected eval checkpoint is 120k.
- Queue remains `running_remote`; no confirmation seeds or reward edits before completed eval20.

### 2026-07-05 09:58 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 120k eval: mean reward `2027.75 +/- 1615.23`, mean length `1654.20 +/- 1333.97`; rollout tail advanced to about `122,936` timesteps | `CONTINUE`; runtime is healthy, but timeout tail remains unstable |

Notes:

- 120k eval episode lengths: `1513`, `128`, `4000`, `624`, `4000`, `1686`, `928`, `1467`, `2146`, `50`; 2/10 hit max steps.
- Reward remains high, but max-step count worsened from 110k (1/10) to 120k (2/10). This run still needs the full 400k and final eval20 before any gate decision.
- Queue remains `running_remote`; no confirmation seeds or reward edits before completed eval20.

### 2026-07-05 10:00 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | no new eval checkpoint after 120k; rollout tail advanced to about `129,667` timesteps, `ep_rew_mean` about `1270`, FPS about `50` | `CONTINUE`; process remains healthy and is near the 130k eval checkpoint |

Notes:

- `evaluations.npz` still ends at 120k. Wait for the 130k checkpoint before updating training-quality judgment.
- Queue remains `running_remote`; no confirmation seeds or reward edits before completed eval20.

### 2026-07-05 10:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 130k eval: mean reward `2765.54 +/- 1113.95`, mean length `1748.70 +/- 526.77`; new best model and aligned VecNormalize stats saved | `CONTINUE`; strongest checkpoint so far and no max-step episode in this eval sample |

Notes:

- 130k eval episode lengths: `2234`, `2366`, `1600`, `2541`, `1604`, `1839`, `1806`, `670`, `1204`, `1623`; 0/10 hit max steps.
- This is the best intermediate signal so far: reward improved from 120k (`2027.75`) to 130k (`2765.54`) and max-step count dropped from 2/10 to 0/10.
- Continue to 400k. Final eval20 remains the decision gate before confirmation seeds.

### 2026-07-05 10:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 140k eval: mean reward `2614.33 +/- 1829.18`, mean length `2731.50 +/- 1151.34`; `RUN_CONTEXT.scenario` is `waypoint_nav/trainability/hard_reward_stability_v1` | `CONTINUE`; runtime is healthy, but max-step episodes returned |

Notes:

- Current experiment setting is selected through `--scenario waypoint_nav/trainability/hard_reward_stability_v1` from `gym_ocean/config/waypoint_nav/trainability/hard_reward_stability_v1.yaml`, not from an ad-hoc remote command.
- The source env preset records `task_config.n_waypoints: 4`, `enable_fls: true`, and `max_steps: 4000`; with `WaypointNavEnv` using `waypoints[0]` as spawn, this is a three-target-leg task.
- 140k eval episode lengths: `3000`, `4000`, `1679`, `4000`, `1507`, `2488`, `4000`, `1098`, `1543`, `4000`; 4/10 hit max steps.
- Reward remains high, but the timeout tail worsened relative to 130k. Do not launch confirmation seeds or edit reward until the 400k run finishes and eval20 termination reasons are available.

### 2026-07-05 10:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 150k eval: mean reward `2287.88 +/- 2248.92`, mean length `1432.60`; best checkpoint remains 130k with mean reward `2765.54` | `CONTINUE`; timeout count improved from 140k but reward variance remains large |

Notes:

- 150k eval episode lengths: `1559`, `1362`, `1193`, `859`, `4000`, `116`, `2777`, `1473`, `59`, `928`; 1/10 hit max steps.
- Compared with 140k, max-step count improved from 4/10 to 1/10, but mean reward dropped from `2614.33` to `2287.88` and std rose to `2248.92`.
- Continue to 400k. Queue remains `running_remote`; final eval20 termination reasons are still the decision gate before confirmation seeds or reward edits.

### 2026-07-05 10:11 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 160k eval: mean reward `2987.57 +/- 1480.16`, mean length `1373.60`; new best checkpoint at 160k | `CONTINUE`; learning signal improved, but timeout still appears in eval sample |

Notes:

- 160k eval episode lengths: `584`, `1456`, `1344`, `1055`, `1969`, `687`, `4000`, `1170`, `1152`, `319`; 1/10 hit max steps.
- This is the strongest intermediate checkpoint so far: mean reward improved over the previous best at 130k (`2765.54` -> `2987.57`) while keeping max-step count at 1/10.
- Continue to 400k. This is still a single-seed pilot observation; confirmation seeds wait for completed training plus eval20.

### 2026-07-05 10:14 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`; no exit code yet | 170k eval: mean reward `2186.80 +/- 1829.70`, mean length `1071.30`; best checkpoint remains 160k | `CONTINUE`; process is healthy, but reward remains volatile |

Notes:

- 170k eval episode lengths: `984`, `593`, `1631`, `382`, `52`, `728`, `803`, `42`, `4000`, `1498`; 1/10 hit max steps.
- Reward dropped from 160k (`2987.57`) to 170k (`2186.80`) while max-step count stayed at 1/10. This reinforces that intermediate reward alone is not a reliable pass criterion.
- Continue to 400k and wait for final eval20 before confirmation seeds or reward edits.

### 2026-07-05 10:17 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`, CPU about 100%; no exit code yet | `evaluations.npz` still ends at 170k; log tail advanced to rollout `173,773` timesteps after the 170k eval | `WAIT`; runtime is healthy, but no new eval checkpoint is available yet |

Notes:

- No Traceback/OOM/NaN is visible in the tail, and the training process is still active.
- Wait for the 180k eval checkpoint before changing the quality judgment. Queue remains `running_remote`.

### 2026-07-05 10:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 180k eval: mean reward `3962.45 +/- 1183.83`, mean length `2146.60`; new best checkpoint at 180k | `CONTINUE`; strongest learning signal so far, but still one timeout episode |

Notes:

- 180k eval episode lengths: `1582`, `1330`, `3642`, `2561`, `1025`, `1423`, `1413`, `4000`, `2754`, `1736`; 1/10 hit max steps.
- Mean reward jumped from 170k (`2186.80`) to 180k (`3962.45`), and `best_model.zip` / `vec_normalize.pkl` were updated together at this checkpoint.
- Continue to 400k. This is promising, but still single-seed intermediate evidence; final eval20 remains the gate before seed12/13.

### 2026-07-05 10:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 190k eval: mean reward `3156.03 +/- 1413.71`, mean length `1239.60`; best checkpoint remains 180k | `CONTINUE`; reward dipped, but no max-step episodes in this eval sample |

Notes:

- 190k eval episode lengths: `1087`, `2058`, `1233`, `459`, `1241`, `1624`, `618`, `1247`, `1204`, `1625`; 0/10 hit max steps.
- Compared with 180k, reward dropped (`3962.45` -> `3156.03`), but timeout count improved from 1/10 to 0/10. This is a useful stability signal.
- Continue to 400k. Do not launch seed12/13 until the completed run has final eval20 evidence.

### 2026-07-05 10:24 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`, CPU about 100%; no exit code yet | `evaluations.npz` still ends at 190k; log tail advanced to rollout `194,724` timesteps after the 190k eval | `WAIT`; runtime is healthy, but the 200k eval checkpoint is not readable yet |

Notes:

- No Traceback/OOM/NaN is visible in the tail, and the training process is still active.
- Wait for 200k eval before updating the quality judgment. Queue remains `running_remote`.

### 2026-07-05 10:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 200k eval: mean reward `2672.78 +/- 2212.50`, mean length `1768.40`; best checkpoint remains 180k | `CONTINUE`; reward is volatile, but timeout stayed at zero |

Notes:

- 200k eval episode lengths: `3723`, `989`, `1378`, `1025`, `450`, `1356`, `2097`, `1158`, `3858`, `1650`; 0/10 hit max steps.
- Compared with 190k, mean reward dropped (`3156.03` -> `2672.78`) and variance rose, but max-step count stayed 0/10 for the second eval in a row.
- Continue to 400k. Final eval20 remains required before confirmation seeds.

### 2026-07-05 10:28 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0, PID `3438797`, CPU about 100%; no exit code yet | `evaluations.npz` still ends at 200k; log tail advanced to rollout `206,973` timesteps after the 200k eval | `WAIT`; runtime is healthy, but the 210k eval checkpoint is not readable yet |

Notes:

- No Traceback/OOM/NaN is visible in the tail, and the training process remains active.
- Wait for 210k eval before changing the quality judgment. Queue remains `running_remote`.

### 2026-07-05 10:29 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 210k eval: mean reward `4097.14 +/- 1136.77`, mean length `1818.20`; new best checkpoint at 210k | `CONTINUE`; strongest reward signal so far, but one timeout returned |

Notes:

- 210k eval episode lengths: `929`, `1506`, `2054`, `1803`, `995`, `2465`, `4000`, `1948`, `1219`, `1263`; 1/10 hit max steps.
- Mean reward improved beyond the previous best at 180k (`3962.45` -> `4097.14`), and `best_model.zip` / `vec_normalize.pkl` were updated together at this checkpoint.
- Continue to 400k. The 1/10 max-step episode means final eval20 is still required before confirmation seeds.

### 2026-07-05 10:31 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | `evaluations.npz` still ends at 210k; log tail advanced to rollout `214,590` timesteps after the 210k eval | `WAIT`; runtime is healthy, but the 220k eval checkpoint is not readable yet |

Notes:

- No completion marker or final model exists yet; the training process remains active.
- Wait for 220k eval before changing the quality judgment. Queue remains `running_remote`.

### 2026-07-05 10:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 220k eval: mean reward `2932.20 +/- 1580.10`, mean length `1846.00`; best checkpoint remains 210k | `CONTINUE`; quality regressed from 210k and timeout count rose to 2/10, but runtime is healthy |

Notes:

- 220k eval episode lengths: `1474`, `1726`, `252`, `1744`, `670`, `4000`, `1580`, `2164`, `850`, `4000`; 2/10 hit max steps.
- `best_model.zip` and `vec_normalize.pkl` still point to the 210k best checkpoint; no `final_model.zip` / `vec_normalize_final.pkl` exists yet.
- Continue to 400k. Do not launch seed12/13 until final eval20 confirms success rate and failure-mode distribution.

### 2026-07-05 10:37 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; tmux exists; no exit code yet; commit `209127d` on `main` | 230k eval: mean reward `3400.30 +/- 1516.11`, mean length `1657.00`; best checkpoint remains 210k | `CONTINUE`; reward recovered from 220k and max-step count improved to 1/10, but final eval20 is still required |

Notes:

- 230k eval episode lengths: `4000`, `1373`, `1104`, `1311`, `1251`, `1485`, `1244`, `855`, `2544`, `1403`; 1/10 hit max steps.
- Current best remains 210k with mean reward `4097.14`; `best_model.zip` and `vec_normalize.pkl` are present, while final model files are not yet written.
- Queue remains `running_remote`; wait for later checkpoints or completion before any confirmation seeds.

### 2026-07-05 10:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 240k eval: mean reward `3082.28 +/- 1786.98`, mean length `1102.00`; best checkpoint remains 210k | `CONTINUE`; reward is below best, but max-step failures dropped to 0/10 in this eval sample |

Notes:

- 240k eval episode lengths: `57`, `1012`, `914`, `1226`, `1979`, `75`, `868`, `1239`, `1559`, `2091`; 0/10 hit max steps.
- Two very short episodes (`57`, `75`) need final eval20 termination reasons before interpreting whether they are fast successes or early failures.
- Continue to 400k. Do not modify reward again from checkpoint-only evidence.

### 2026-07-05 10:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 250k eval: mean reward `4326.94 +/- 911.67`, mean length `1658.30`; new best checkpoint at 250k | `CONTINUE`; strongest reward so far and 0/10 max-step failures in this eval sample |

Notes:

- 250k eval episode lengths: `2010`, `1436`, `1453`, `1744`, `1336`, `2292`, `869`, `3344`, `535`, `1564`; 0/10 hit max steps.
- `best_model.zip` and `vec_normalize.pkl` were refreshed at this checkpoint; `final_model.zip` is still absent because training is not complete.
- Continue to 400k. Final eval20 must still verify success source and termination distribution before confirmation seeds.

### 2026-07-05 10:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 260k eval: mean reward `1828.39 +/- 2518.39`, mean length `1868.10`; best checkpoint remains 250k | `CONTINUE`; reward is volatile and max-step failures returned, but runtime is healthy |

Notes:

- 260k eval episode lengths: `43`, `4000`, `4000`, `1133`, `4000`, `988`, `1886`, `729`, `658`, `1244`; 3/10 hit max steps.
- The very short episode (`43`) and three max-step episodes make this checkpoint unsuitable for confirmation decisions.
- Keep training to 400k and evaluate the saved best checkpoint, not the latest checkpoint, with eval20 after completion.

### 2026-07-05 10:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 270k eval: mean reward `4330.40 +/- 689.06`, mean length `1368.40`; new best checkpoint at 270k | `CONTINUE`; reward recovered, variance narrowed, and max-step failures dropped to 0/10 |

Notes:

- 270k eval episode lengths: `784`, `1527`, `1211`, `1474`, `1248`, `1440`, `2393`, `1662`, `883`, `1062`; 0/10 hit max steps.
- `best_model.zip` and `vec_normalize.pkl` were refreshed again at this checkpoint.
- Continue to 400k; final eval20 remains the decision point for seed12/13 confirmation.

### 2026-07-05 10:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 280k eval: mean reward `2594.53 +/- 2178.32`, mean length `2013.20`; best checkpoint remains 270k | `CONTINUE`; reward dipped and max-step failures returned in 2/10 episodes, but runtime remains healthy |

Notes:

- 280k eval episode lengths: `631`, `1063`, `855`, `4000`, `3822`, `1050`, `4000`, `1291`, `2000`, `1420`; 2/10 hit max steps.
- This repeats the volatile pattern seen at 260k; do not stop or change reward from checkpoint-only evidence.
- Keep training to 400k and use final eval20 on the saved best checkpoint to decide confirmation.

### 2026-07-05 10:58 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 290k eval: mean reward `3542.04 +/- 1668.83`, mean length `1424.40`; best checkpoint remains 270k | `CONTINUE`; max-step failures dropped back to 0/10, but reward remains below best and variance is still high |

Notes:

- 290k eval episode lengths: `1303`, `1293`, `1670`, `907`, `1142`, `2323`, `850`, `1400`, `1397`, `1959`; 0/10 hit max steps.
- Timeout behavior looks better than 280k, but performance is still volatile across checkpoints.
- Continue to 400k. No confirmation or reward edit before eval20.

### 2026-07-05 11:02 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 300k eval: mean reward `3450.52 +/- 1415.74`, mean length `1476.10`; best checkpoint remains 270k | `CONTINUE`; one max-step episode returned, but reward stays in the mid/high band and runtime is healthy |

Notes:

- 300k eval episode lengths: `1269`, `1826`, `4000`, `1096`, `711`, `1290`, `762`, `1504`, `1198`, `1105`; 1/10 hit max steps.
- Best checkpoint remains 270k; `best_model.zip` and `vec_normalize.pkl` still point to that saved best.
- Continue to 400k; eval20 on saved best remains the gate for confirmation.

### 2026-07-05 11:05 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 310k eval: mean reward `4030.00 +/- 1036.35`, mean length `1887.90`; best checkpoint remains 270k | `CONTINUE`; reward recovered close to best, with one max-step episode |

Notes:

- 310k eval episode lengths: `1445`, `1165`, `1460`, `1935`, `765`, `1772`, `4000`, `1085`, `3505`, `1747`; 1/10 hit max steps.
- This is a healthier checkpoint than 280k/300k, but still below the 270k saved best.
- Continue to 400k; no confirmation or reward edit before final eval20.

### 2026-07-05 11:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 320k eval: mean reward `4209.95 +/- 956.56`, mean length `1402.00`; best checkpoint remains 270k | `CONTINUE`; near-best reward, narrower variance, and 0/10 max-step failures |

Notes:

- 320k eval episode lengths: `1010`, `1181`, `977`, `1243`, `1044`, `2593`, `1207`, `1168`, `1549`, `2048`; 0/10 hit max steps.
- This is one of the strongest stability samples after the 270k best checkpoint.
- Continue to 400k; saved best plus final eval20 decides whether to launch seed12/13.

### 2026-07-05 11:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 330k eval: mean reward `3581.60 +/- 1621.19`, mean length `1684.90`; best checkpoint remains 270k | `CONTINUE`; reward dipped from 320k and one max-step episode returned, but no runtime failure |

Notes:

- 330k eval episode lengths: `4000`, `2346`, `991`, `577`, `2323`, `1627`, `1343`, `963`, `1001`, `1678`; 1/10 hit max steps.
- The high variance confirms checkpoint-to-checkpoint volatility; saved best remains the correct evaluation target after training completes.
- Continue to 400k; do not change reward before eval20.

### 2026-07-05 11:17 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 340k eval: mean reward `3786.74 +/- 1908.21`, mean length `2131.50`; best checkpoint remains 270k | `CONTINUE`; one max-step episode and high variance, but tmux/log/model artifacts are healthy |

Notes:

- 340k eval episode lengths: `2021`, `2517`, `4000`, `3868`, `1542`, `1581`, `1450`, `2064`, `1298`, `974`; 1/10 hit max steps.
- `best_model.zip` and `vec_normalize.pkl` exist; `final_model.zip` and `vec_normalize_final.pkl` are still absent because training has not completed.
- Continue to 400k. After `exit_code=0`, run eval20 with plots on the saved best checkpoint and compare termination reasons against original `hard` (`15/20` success, 3 max-step, 2 attitude failures).

### 2026-07-05 11:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 350k eval: mean reward `3493.30 +/- 1458.42`, mean length `1082.30`; best checkpoint remains 270k | `CONTINUE`; reward is below best, but 0/10 max-step episodes and runtime is healthy |

Notes:

- 350k eval episode lengths: `695`, `728`, `786`, `1130`, `1758`, `1551`, `796`, `1603`, `788`, `988`; 0/10 hit max steps.
- This checkpoint is fast and non-timeout, but reward remains below the saved 270k best.
- Continue to 400k; final eval20 on saved `best_model.zip` remains the only gate for confirmation or reward iteration.

### 2026-07-05 11:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 360k eval: mean reward `4170.19 +/- 1094.55`, mean length `1478.90`; best checkpoint remains 270k | `CONTINUE`; near-best reward with 0/10 max-step episodes |

Notes:

- 360k eval episode lengths: `842`, `1876`, `988`, `2201`, `1938`, `1102`, `1512`, `2000`, `1473`, `857`; 0/10 hit max steps.
- This is the strongest post-320k recovery point, but still below the saved 270k best (`4330.40`).
- Continue to 400k; use eval20 on saved best after `exit_code=0`.

### 2026-07-05 11:28 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 370k eval: mean reward `3775.33 +/- 1181.02`, mean length `1520.50`; best checkpoint remains 270k | `CONTINUE`; below best but still 0/10 max-step episodes |

Notes:

- 370k eval episode lengths: `1866`, `1405`, `1559`, `1261`, `1053`, `1673`, `1376`, `466`, `2824`, `1722`; 0/10 hit max steps.
- Timeout behavior remains improved compared with original `hard`; final eval20 must still verify success rate and failure reasons.
- Continue to 400k. No reward edit before final evaluation evidence.

### 2026-07-05 11:32 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 380k eval: mean reward `3768.85 +/- 1627.49`, mean length `1429.80`; best checkpoint remains 270k | `CONTINUE`; no max-step failures, but variance remains high |

Notes:

- 380k eval episode lengths: `1227`, `1503`, `3845`, `1039`, `1259`, `683`, `1501`, `1122`, `1150`, `969`; 0/10 hit max steps.
- The long `3845` episode is close to max but did not truncate; final eval20 should inspect whether this becomes residual timeout or successful late completion.
- Continue to 400k, then evaluate saved best checkpoint.

### 2026-07-05 11:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | running on OUC GPU 0; no exit code yet | 390k eval: mean reward `4047.31 +/- 1215.24`, mean length `1705.20`; best checkpoint remains 270k | `CONTINUE`; close to completion, no max-step failures |

Notes:

- 390k eval episode lengths: `2138`, `1284`, `2038`, `1077`, `1621`, `965`, `2215`, `815`, `1296`, `3603`; 0/10 hit max steps.
- Late checkpoints from 350k through 390k have 0/10 max-step failures, which is a promising signal versus original `hard`.
- Wait for `exit_code=0`, then run eval20 with plots on saved best before launching confirmation seeds.

### 2026-07-05 11:38 +0800

Decision: `COMPLETED`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | remote training finished on OUC GPU 0, `exit_code=0` at `2026-07-05T11:35:25+08:00` | 400k eval: mean reward `4330.51`, mean length from eval sample approximately mid-chain; best checkpoint refreshed at 400k | training completed cleanly; expected model and VecNormalize artifacts exist |

Notes:

- Final training checkpoint files exist: `best_model.zip`, `final_model.zip`, `vec_normalize.pkl`, `vec_normalize_final.pkl`.
- 400k eval episode lengths: `1256`, `2363`, `1194`, `1058`, `1549`, `666`, `1546`, `1268`, `1285`, `1561`; 0/10 hit max steps.
- Next action: run eval20 with `--save-plots` on `best_model.zip` and scenario `waypoint_nav/trainability/hard_reward_stability_v1`.

### 2026-07-05 11:48 +0800

Decision: `COMPLETED`

| Job | Runtime | Eval20 result | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_stability_s11` | evaluation finished on OUC GPU 0, `exit_code=0` | success `18/20` (`0.90`), mean reward `4156.60 +/- 767.64`, mean length `1531.60` | pilot gate passed; residual failures are `attitude_exceeded` |

Notes:

- Evaluation run: `go_20260705_113919_ouc-server_eval_wpn_hard_reward_stability_s11`.
- Result synced locally to `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_stability_v1_sac_seed11_20260705_091621/`.
- Success source is `termination.success` for all episodes; VecNormalize loaded `vec_normalize.pkl`.
- Termination distribution: `success=18`, `attitude_exceeded=2`, `max_steps_exceeded=0`, collision/depth/boundary failures `0`.
- Visual evidence generated under `evaluations/media/` with `visual_manifest.json` and `VISUAL_EVIDENCE.md`.
- Compared with original `hard` eval20 (`15/20`, 3 max-step, 2 attitude), this reward iteration removes max-step failures in the sample and improves success to `18/20`; confirmation seeds are required before calling it stable.

### 2026-07-05 11:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Command invariant | Next |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | submitted to OUC GPU 0 as `go_20260705_115139_ouc-server_wpn_hard_reward_stability_confirm_s12_sac` | same scenario/config/pretrained/lr/timesteps; seed changed to 12 | monitor to 400k, then eval20 |
| `confirm_hard_reward_stability_s13` | submitted to OUC GPU 2 as `go_20260705_115151_ouc-server_wpn_hard_reward_stability_confirm_s13_sac` | same scenario/config/pretrained/lr/timesteps; seed changed to 13 | monitor to 400k, then eval20 |

Notes:

- Confirmation uses the same warm-start source as seed11: `algorithms/baseline/output/waypoint_nav/trainability/hard_sac_seed11_20260705_033735/best_model.zip`, `--pretrained-lr 0.00008`.
- GPU1 was busy; GPU0 and GPU2 were free at submission.
- Do not aggregate or claim until seed12/13 have eval20 evidence.

### 2026-07-05 11:55 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | training started from hard seed11 warm-start; rollout around 5.8k steps; no eval checkpoint yet | healthy startup; too early for quality decision |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | training started from hard seed11 warm-start; rollout around 5.8k steps; no eval checkpoint yet | healthy startup; too early for quality decision |

Notes:

- Both runs are on `main` commit `209127d` and use the same scenario/config/pretrained/lr/timesteps as seed11; only `--seed` differs.
- `RUN_CONTEXT.json` and `metrics.json` exist for both result dirs; model artifacts are not expected before first eval/best save.
- Wait for first 10k eval checkpoint before interpreting learning quality.

### 2026-07-05 11:59 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 10k eval: mean reward `-2209.50 +/- 1830.19`, mean length `3653.60`, max-step `7/10` | very early weak checkpoint; keep running |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 10k eval: mean reward `26.97 +/- 604.39`, mean length `2690.10`, max-step `5/10` | very early weak checkpoint; keep running |

Notes:

- This is only the first eval checkpoint; seed11 also needed substantial post-10k training before reward/timeout stabilized.
- Do not change reward or stop from 10k evidence. Next useful read is 20k/30k trend.

### 2026-07-05 12:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 30k eval: mean reward `-869.51 +/- 1155.33`, mean length `1653.60`, max-step `0/10`; best so far at 20k `43.62` | timeout improved sharply, reward still volatile |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 20k eval: mean reward `622.62 +/- 718.51`, mean length `2197.30`, max-step `4/10` | improving from 10k, still early |

Notes:

- Seed12 max-step count improved from `7/10` at 10k to `0/10` at 30k, but several very short episodes keep reward unstable.
- Seed13 reward improved from `26.97` to `622.62`; max-step count is still high but trending slightly down.
- Continue both runs. No reward change before confirmation eval20.

### 2026-07-05 12:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 40k eval: mean reward `-23.91 +/- 312.16`, mean length `607.50`, max-step `0/10`; best so far at 20k `43.62` | timeout no longer dominant, reward remains low |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 40k eval: mean reward `560.43 +/- 596.62`, mean length `1108.30`, max-step `0/10`; best so far at 30k `828.49` | improving timeout behavior, reward still early |

Notes:

- Both confirmation runs now show `0/10` max-step episodes at 40k.
- This matches the desired shift away from timeout, but reward and success must wait for later checkpoints and eval20.
- Continue to full 400k; no reward edit or confirmation conclusion yet.

### 2026-07-05 12:10 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 50k eval: mean reward `-114.28 +/- 212.49`, mean length `647.40`, max-step `1/10`; best so far at 20k `43.62` | weak and volatile, but runtime healthy |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 40k eval: mean reward `560.43 +/- 596.62`, mean length `1108.30`, max-step `0/10`; best so far at 30k `828.49` | early but healthier than seed12 |

Notes:

- Both runs continue without OOM/NaN/Traceback; `best_model.zip` and `vec_normalize.pkl` already exist for both.
- Seed12 needs later checkpoints before interpretation; one 50k timeout and low reward are not enough to stop.
- Keep both confirmation runs to 400k, then eval20. Reward edits wait for completed multi-seed evidence.

### 2026-07-05 12:15 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 60k eval: mean reward `-33.62 +/- 206.41`, mean length `847.90`, max-step `1/10`; best so far at 20k `43.62` | weak but not worsening catastrophically |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 50k eval: mean reward `543.87 +/- 465.39`, mean length `3495.60`, max-step `8/10`; best so far at 30k `828.49` | timeout regression at this checkpoint; watch next checkpoints |

Notes:

- Seed13 regressed on timeout at 50k after a healthier 40k sample. This is a watch item, not a stop condition.
- Seed12 still has low reward and one timeout, but no runtime failure and no NaN/OOM.
- Continue both to later checkpoints. Do not edit reward from early confirmation volatility.

### 2026-07-05 12:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 70k eval: mean reward `-323.51 +/- 592.24`, mean length `3363.90`, max-step `8/10`; best remains 20k `43.62` | weak seed; timeout regression is a risk item |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 70k eval: mean reward `873.16 +/- 1053.68`, mean length `911.80`, max-step `0/10`; new best at 70k | recovered after 50k timeout spike |

Notes:

- Seed13's 50k timeout spike did not persist; 70k refreshed best reward with 0/10 max-step.
- Seed12 remains the weak seed so far, with 70k returning to 8/10 max-step. Keep monitoring but do not stop from early volatility alone.
- If seed12 remains timeout-dominated past mid-training, classify as seed-specific risk and inspect before any reward edit.

### 2026-07-05 12:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 80k eval: mean reward `-30.74 +/- 940.26`, mean length `2658.00`, max-step `4/10`; best remains 20k `43.62` | still weak; timeout improved from 70k but remains a risk |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest eval still 70k: mean reward `873.16 +/- 1053.68`, mean length `911.80`, max-step `0/10`; best at 70k | healthy so far, waiting for next checkpoint |

Notes:

- Seed12 recovered from 70k's `8/10` max-step spike to `4/10`, but reward remains near zero and unstable.
- Seed13 still looks like the stronger confirmation seed so far.
- Both runs are healthy at runtime; continue to 400k and judge with eval20.

### 2026-07-05 12:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 90k eval: mean reward `-287.70 +/- 1176.66`, mean length `2605.70`, max-step `5/10`; best remains 20k `43.62` | persistent weak seed; timeout remains a risk |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 90k eval: mean reward `1880.44 +/- 1409.30`, mean length `1118.60`, max-step `0/10`; new best at 90k | strong recovery and improving |

Notes:

- Seed13 is now clearly improving: 90k refreshed best reward and kept max-step at `0/10`.
- Seed12 has not recovered yet; repeated low reward plus max-step counts make it the main confirmation risk.
- Continue both. If seed12 remains weak beyond mid-training, classify failure mode before changing reward.

### 2026-07-05 12:32 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 100k eval: mean reward `214.30 +/- 628.28`, mean length `1857.50`, max-step `3/10`; new best at 100k | weak seed is improving from 90k, but still far below seed11/seed13 signal |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 110k eval: mean reward `1725.79 +/- 1412.51`, mean length `1927.00`, max-step `3/10`; best remains 100k `2159.31` with `0/10` max-step | healthy overall; 110k regressed from 100k but remains high-signal |

Notes:

- Both jobs still have active tmux sessions, no `exit_code`, and no visible OOM/Traceback/NaN in log tails.
- `best_model.zip` and `vec_normalize.pkl` exist for both confirmation runs and are being updated with new best checkpoints.
- Continue to 400k before eval20. Do not edit reward from this partial evidence; final judgment needs `episodes.tsv` termination reasons and seed aggregation.

### 2026-07-05 12:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 110k eval: mean reward `350.32 +/- 507.97`, mean length `1718.40`, max-step `3/10`; new best at 110k | still weak relative to seed11/seed13, but recovering across 100k -> 110k |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest readable checkpoint remains 110k: mean reward `1725.79 +/- 1412.51`, mean length `1927.00`, max-step `3/10`; best remains 100k `2159.31` | healthy enough to continue; waiting for next checkpoint |

Notes:

- Both runs are still active tmux sessions; final model and `vec_normalize_final.pkl` are not expected until training exits.
- Seed12's repeated low reward is still the main confirmation risk, but it is no longer monotonically worsening.
- Keep both runs to 400k, then evaluate `best_model.zip` with the same `waypoint_nav/trainability/hard_reward_stability_v1` scenario and aggregate seeds 11/12/13.

### 2026-07-05 12:37 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 120k eval: mean reward `-392.97 +/- 2401.95`, mean length `1520.20`, max-step `1/10`; best remains 110k `350.32` | volatile and still weak; timeout is less dominant, but reward variance is very high |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest readable checkpoint remains 110k: mean reward `1725.79 +/- 1412.51`, mean length `1927.00`, max-step `3/10`; best remains 100k `2159.31` | still the stronger confirmation seed; waiting for 120k checkpoint |

Notes:

- Seed12's 120k sample regressed in reward but improved max-step count to `1/10`; this points to unstable trajectory quality rather than a pure timeout collapse.
- Both runs remain active and have `best_model.zip` plus `vec_normalize.pkl`; final artifacts are still pending training completion.
- Continue to 400k. Reward iteration stays deferred until eval20 termination reasons and the 3-seed aggregate are available.

### 2026-07-05 12:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest readable checkpoint remains 120k: mean reward `-392.97 +/- 2401.95`, mean length `1520.20`, max-step `1/10`; best remains 110k `350.32` | weak and high variance; timeout is not currently the dominant failure mode |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 120k eval: mean reward `1729.80 +/- 1978.92`, mean length `3188.30`, max-step `7/10`; best remains 100k `2159.31` | high reward but timeout spike returned; watch next checkpoints |

Notes:

- Seed13's 120k checkpoint is a warning: reward remains high, but `7/10` max-step episodes means the policy can still collect shaping without reliably finishing.
- This is still a single checkpoint regression, not a STOP condition; both runs have active tmux sessions and best-model VecNormalize stats.
- Continue training to later checkpoints. Any reward change should wait for completed eval20 termination reasons and seed aggregation.

### 2026-07-05 12:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest readable checkpoint remains 120k: mean reward `-392.97 +/- 2401.95`, mean length `1520.20`, max-step `1/10`; best remains 110k `350.32` | still the weak confirmation seed; waiting for 130k |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 130k eval: mean reward `2952.16 +/- 1526.04`, mean length `1636.90`, max-step `1/10`; new best at 130k | strong recovery from 120k timeout spike |

Notes:

- Seed13's 130k checkpoint resolves the immediate 120k warning: reward improved and max-step dropped from `7/10` to `1/10`.
- Seed12 remains the main risk and still needs later checkpoints before diagnosis.
- Continue both runs to 400k; no reward edit before eval20 termination evidence and 3-seed aggregation.

### 2026-07-05 12:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 130k eval: mean reward `457.97 +/- 691.46`, mean length `2841.70`, max-step `4/10`; new best at 130k | reward improved, but completion remains unstable |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest readable checkpoint remains 130k: mean reward `2952.16 +/- 1526.04`, mean length `1636.90`, max-step `1/10`; best remains 130k | strong current signal |

Notes:

- Seed12 finally refreshed best reward, but the `4/10` max-step count means it is still not reliable enough for any conclusion.
- Seed13 continues to be the healthy confirmation seed after recovering from the 120k timeout spike.
- Keep both to full 400k. Formal judgment waits for eval20 and seed aggregation.

### 2026-07-05 12:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 140k eval: mean reward `462.34 +/- 952.95`, mean length `1984.00`, max-step `3/10`; new best at 140k | slight reward improvement, but still weak and completion-unstable |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 140k eval: mean reward `1964.70 +/- 1609.68`, mean length `2141.00`, max-step `4/10`; best remains 130k `2952.16` | regressed from 130k but still useful signal |

Notes:

- Seed12's 140k checkpoint is only a marginal best refresh; it remains the weaker confirmation seed.
- Seed13 gave back part of the 130k gain and max-step rose to `4/10`, so success reliability still needs final eval20.
- Continue both to 400k. Do not edit reward until final termination reasons and seed aggregation are available.

### 2026-07-05 12:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 150k eval: mean reward `415.72 +/- 558.97`, mean length `1907.10`, max-step `2/10`; best remains 140k `462.34` | still weak, but max-step count improved from `3/10` to `2/10`; no runtime issue |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 150k eval: mean reward `3865.34 +/- 1388.14`, mean length `2080.40`, max-step `2/10`; new best at 150k | strong recovery and current best, though timeout risk is not fully gone |

Notes:

- Both runs still have active tmux sessions; `final_model.zip` and `vec_normalize_final.pkl` are pending normal completion.
- Seed12 remains the confirmation risk, but the latest checkpoint does not justify stopping or editing reward.
- Seed13's 150k checkpoint is the best confirmation signal so far. Continue both runs to 400k, then run eval20 on `best_model.zip` with matching `vec_normalize.pkl`.

### 2026-07-05 12:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 160k eval: mean reward `1185.20 +/- 632.05`, mean length `2463.30`, max-step `4/10`; new best at 160k | reward signal improved substantially, but timeout/completion instability remains |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 160k eval: mean reward `3470.31 +/- 1191.07`, mean length `2425.60`, max-step `3/10`; best remains 150k `3865.34` | still a strong confirmation seed, with mild regression in completion stability |

Notes:

- Runtime is healthy: both tmux sessions are active, run logs refreshed at 160k, and commands still point to `waypoint_nav/trainability/hard_reward_stability_v1`.
- Seed12's 160k reward jump is useful, but the `4/10` max-step count means it is not yet reliable enough for a pass/fail conclusion.
- Continue both runs to 400k. Defer reward changes until eval20 termination reasons and seed11/12/13 aggregation are available.

### 2026-07-05 12:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 170k eval: mean reward `1552.74 +/- 943.64`, mean length `2672.90`, max-step `5/10`; new best at 170k | reward continues improving, but timeout/completion instability worsened |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 170k eval: mean reward `4318.51 +/- 559.34`, mean length `1978.20`, max-step `0/10`; new best at 170k | strongest confirmation signal so far; no max-step episodes in this eval window |

Notes:

- Both runs remain active; `final_model.zip` and `vec_normalize_final.pkl` are still pending normal training completion.
- Seed13 now shows the target pattern: high reward, lower variance, and `0/10` max-step episodes at 170k.
- Seed12 is improving in reward but still not reliable enough to judge. Continue to 400k and defer reward/environment edits until eval20 termination evidence is available.

### 2026-07-05 13:03 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 170k: mean reward `1552.74 +/- 943.64`, mean length `2672.90`, max-step `5/10`; best remains 170k | training log has advanced to 178k; waiting for 180k eval |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 180k eval: mean reward `2869.84 +/- 1881.50`, mean length `2102.60`, max-step `3/10`; best remains 170k `4318.51` | regressed from the clean 170k checkpoint; still useful but completion stability is variable |

Notes:

- Seed13's 180k checkpoint shows why final eval20 and seed aggregation are necessary: the 170k `0/10` max-step window did not persist at the next eval.
- Seed12 has not yet emitted a 180k eval point; do not infer from training rollout reward.
- Continue both runs to 400k. No reward edit before completed eval20 termination reasons.

### 2026-07-05 13:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 180k eval: mean reward `814.48 +/- 1246.27`, mean length `3201.60`, max-step `5/10`; best remains 170k `1552.74` | regressed after the 170k best; long episodes and timeout pressure remain high |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 180k eval: mean reward `2869.84 +/- 1881.50`, mean length `2102.60`, max-step `3/10`; best remains 170k `4318.51` | still useful, but the clean 170k completion window did not persist |

Notes:

- Both confirmation seeds show substantial 170k→180k volatility; this is a training-quality warning, not a runtime failure.
- The best checkpoints and `vec_normalize.pkl` are being updated correctly, but final artifacts are still pending because training has not exited.
- Continue to 400k. Final judgment depends on eval20 of `best_model.zip` and seed aggregation, not on a single intermediate eval window.

### 2026-07-05 13:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 180k: mean reward `814.48 +/- 1246.27`, mean length `3201.60`, max-step `5/10`; best remains 170k `1552.74` | training log has advanced to 188k; waiting for 190k eval |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 190k eval: mean reward `3857.44 +/- 1529.91`, mean length `1563.40`, max-step `0/10`; best remains 170k `4318.51` | recovered from 180k regression; second clean `0/10` max-step window |

Notes:

- Seed13 now has clean `0/10` max-step eval windows at both 170k and 190k, but variance remains high enough that eval20 is still required.
- Seed12 remains the weak confirmation seed and has not emitted a 190k eval yet.
- Continue both runs to 400k. Do not launch eval20 until training exits and `best_model.zip`/`vec_normalize.pkl` are final for the run.

### 2026-07-05 13:10 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 190k eval: mean reward `1122.94 +/- 767.64`, mean length `2767.20`, max-step `4/10`; best remains 170k `1552.74` | slightly recovered from 180k, but still weak and timeout-prone |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 200k eval: mean reward `3840.08 +/- 1613.87`, mean length `2388.20`, max-step `2/10`; best remains 170k `4318.51` | high reward persists, but completion stability remains variable |

Notes:

- Seed13 continues to look like the viable candidate seed, but 200k reintroduces max-step episodes after the clean 190k window.
- Seed12 remains the weak confirmation seed; its best checkpoint is still far below seed13 and includes `5/10` max-step episodes.
- Continue both runs to 400k. The next useful gate is whether seed12 improves and whether seed13 keeps high reward with fewer timeout windows.

### 2026-07-05 13:15 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 200k eval: mean reward `1361.82 +/- 718.73`, mean length `3352.30`, max-step `5/10`; best remains 170k `1552.74` | reward improved from 190k but still long and timeout-prone |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 210k eval: mean reward `3061.06 +/- 2072.73`, mean length `2808.70`, max-step `4/10`; best remains 170k `4318.51` | high variance and timeout pressure returned after stronger 190k/200k windows |

Notes:

- Seed12 remains the limiting confirmation seed; even its best checkpoint includes substantial max-step exposure.
- Seed13 is still stronger overall, but the 210k checkpoint confirms the policy is not monotonically stabilizing.
- Continue to 400k. Do not edit reward from intermediate oscillations; wait for completed eval20 termination reasons and seed aggregation.

### 2026-07-05 13:23 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 210k eval: mean reward `1158.42 +/- 1290.47`, mean length `2499.70`, max-step `2/10`; best remains 170k `1552.74` | max-step exposure improved at this checkpoint, but reward/variance remain weak and non-monotonic |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 220k eval: mean reward `3719.56 +/- 1242.24`, mean length `2502.20`, max-step `3/10`; best remains 170k `4318.51` | stronger than seed12 but still has timeout pressure after the clean 170k/190k windows |

Notes:

- Both tmux sessions are alive on remote `main@209127d`; no `exit_code` or `finished_at` exists yet.
- `best_model.zip` and `vec_normalize.pkl` exist for both seeds; `final_model.zip` and `vec_normalize_final.pkl` are still pending normal training completion.
- Keep running to 400k. Eval20 and visual evidence should be launched only after training exits successfully, using the final `best_model.zip` + matching `vec_normalize.pkl` pair.

### 2026-07-05 13:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 220k eval: mean reward `1264.01 +/- 796.65`, mean length `3662.40`, max-step `8/10`; best remains 170k `1552.74` | regression: long episodes and timeout pressure dominate this checkpoint |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 230k eval: mean reward `3798.29 +/- 1153.12`, mean length `1743.60`, max-step `1/10`; best remains 170k `4318.51` | recovered again; seed13 is the stronger confirmation seed so far |

Notes:

- Seed12 remains the limiting seed and is not yet reliable enough to support the hard reward iteration by itself.
- Seed13 continues to alternate between strong and weaker windows, but the 230k checkpoint is close to the desired completion pattern.
- Continue to planned 400k; no reward or environment edit before completed eval20 termination reasons across all three seeds.

### 2026-07-05 13:27 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 220k: mean reward `1264.01 +/- 796.65`, mean length `3662.40`, max-step `8/10`; best remains 170k `1552.74` | waiting for the next eval point; current best and latest both remain timeout-prone |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 240k eval: mean reward `4056.67 +/- 1431.20`, mean length `1240.60`, max-step `0/10`; best remains 170k `4318.51` | strong recovery with another clean no-timeout window |

Notes:

- Seed13 now has clean `0/10` max-step windows at 170k, 190k, and 240k, but confirmation still depends on final eval20 and seed aggregation.
- Seed12 has not emitted a post-220k eval point yet and remains the campaign's reliability risk.
- Keep both runs to 400k; do not replace seed12 or edit reward until completed eval20 explains the failure modes.

### 2026-07-05 13:29 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 230k eval: mean reward `1555.71 +/- 893.04`, mean length `3700.30`, max-step `8/10`; best is now 230k | reward narrowly improved, but the checkpoint is still dominated by timeout exposure |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest eval remains 240k: mean reward `4056.67 +/- 1431.20`, mean length `1240.60`, max-step `0/10`; best remains 170k `4318.51` | strong seed with multiple clean no-timeout windows |

Notes:

- Seed12 updating best at 230k is not enough: `8/10` max-step episodes means reward improvement is still poorly aligned with reliable completion.
- Seed13 remains promising, but the hard preset cannot be called robust until seed12/13 finish and eval20 confirms success sources and termination reasons.
- Continue both runs to 400k; no reward change yet.

### 2026-07-05 13:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 230k: mean reward `1555.71 +/- 893.04`, mean length `3700.30`, max-step `8/10`; best is 230k | still timeout-dominated; waiting for 240k eval |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 250k eval: mean reward `3859.99 +/- 1372.57`, mean length `1155.10`, max-step `0/10`; best remains 170k `4318.51` | second consecutive clean no-timeout window after 240k, with short episodes |

Notes:

- Seed13 is now showing a more stable completion pattern at 240k and 250k, but it is only one seed.
- Seed12 remains the gating risk; its best checkpoint has higher reward than before but still unreliable completion.
- Continue both runs to 400k. Eval20 remains blocked until normal training exit produces final artifacts.

### 2026-07-05 13:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 240k eval: mean reward `1249.39 +/- 645.07`, mean length `2940.50`, max-step `7/10`; best remains 230k `1555.71` | still timeout-prone; slight length improvement but unreliable completion persists |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest eval remains 250k: mean reward `3859.99 +/- 1372.57`, mean length `1155.10`, max-step `0/10`; best remains 170k `4318.51` | continues to look viable, but only one confirmation seed is clean so far |

Notes:

- Seed12 has now shown `8/10`, `8/10`, then `7/10` max-step windows from 220k-240k; this is a persistent training-quality warning.
- Seed13's recent windows remain encouraging, but the campaign cannot pass confirmation unless seed12's eval20 is acceptable or a justified follow-up seed/reward iteration is run.
- Continue to 400k and defer any reward change until completed eval20 provides termination reasons.

### 2026-07-05 13:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 240k: mean reward `1249.39 +/- 645.07`, mean length `2940.50`, max-step `7/10`; best remains 230k `1555.71` | still the limiting seed; waiting for 250k eval |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 260k eval: mean reward `4490.28 +/- 462.13`, mean length `1426.10`, max-step `0/10`; best is now 260k | new best with low variance and no max-step episodes |

Notes:

- Seed13 is now strongly promising: 240k, 250k, and 260k are all `0/10` max-step, and 260k is the best reward so far.
- Seed12 remains unresolved and still prevents claiming a robust hard-task model.
- Continue both runs to 400k. The likely branch point after eval20 is either accept if seed12 surprisingly passes, or inspect seed12 termination reasons and decide between an extra seed and a reward/control stability iteration.

### 2026-07-05 13:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 250k eval: mean reward `1645.03 +/- 718.42`, mean length `2865.20`, max-step `6/10`; best is now 250k | improving slowly but still timeout-prone |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 270k eval: mean reward `4663.19 +/- 623.92`, mean length `1756.70`, max-step `0/10`; best is now 270k | very strong; fourth consecutive clean no-timeout window from 240k onward |

Notes:

- Seed12 has improved from `8/10` to `7/10` to `6/10` max-step across 230k-250k, but this is still not reliable enough.
- Seed13 is now highly convincing as a single seed, with best reward increasing and no max-step episodes at 240k/250k/260k/270k.
- Continue to 400k; final decision still waits for eval20 and seed aggregation.

### 2026-07-05 13:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 260k eval: mean reward `2107.16 +/- 525.18`, mean length `2987.00`, max-step `5/10`; best is now 260k | still timeout-prone, but reward and timeout rate are both improving |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 280k eval: mean reward `4447.01 +/- 748.57`, mean length `1953.40`, max-step `1/10`; best remains 270k `4663.19` | strong seed; one max-step episode appeared at 280k but recent trend remains viable |

Notes:

- Both confirmation jobs are still using `--scenario waypoint_nav/trainability/hard_reward_stability_v1`, i.e. the four-waypoint config preset under `gym_ocean/config/waypoint_nav/`.
- Seed12 remains the reliability bottleneck, but its max-step count has improved from `8/10` at 220k-230k to `5/10` at 260k.
- Seed13 remains strong, though the 280k `1/10` max-step point is worth checking in final eval20.
- Continue to 400k; do not change reward or promote the run until training exits and eval20 produces success sources and termination reasons.

### 2026-07-05 13:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 260k: mean reward `2107.16 +/- 525.18`, mean length `2987.00`, max-step `5/10`; best remains 260k | improving but still the reliability bottleneck |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 290k eval: mean reward `4644.46 +/- 414.12`, mean length `1440.80`, max-step `0/10`; best remains 270k `4663.19` | strong and stable again after the 280k one-time max-step episode |

Notes:

- No confirmation job has written `exit_code`, `finished_at`, `final_model.zip`, or `vec_normalize_final.pkl`; eval20 remains pending.
- Seed13 now has clean `0/10` max-step windows at 240k, 250k, 260k, 270k, and 290k, with only 280k showing `1/10`.
- Seed12 must not be replaced or judged from interim checkpoint curves; wait for completed eval20 and inspect termination reasons before deciding between accept, extra seed, or reward/control iteration.

### 2026-07-05 13:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 270k eval: mean reward `1570.13 +/- 728.09`, mean length `3168.50`, max-step `7/10`; best remains 260k `2107.16` | regressed from the 260k best and remains timeout-prone |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest eval remains 290k: mean reward `4644.46 +/- 414.12`, mean length `1440.80`, max-step `0/10`; best remains 270k `4663.19` | strong seed; no new evidence since 13:46 |

Notes:

- Seed12 still blocks confirmation reliability; the 270k checkpoint moved back to `7/10` max-step after the 260k `5/10` improvement.
- Seed13 continues to look usable as a single seed, but multi-seed confirmation cannot pass on s13 alone.
- Continue to 400k. Do not start eval20, change reward, or update queue status until the training processes write normal completion artifacts.

### 2026-07-05 13:51 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 270k: mean reward `1570.13 +/- 728.09`, mean length `3168.50`, max-step `7/10`; best remains 260k `2107.16` | still timeout-prone and unresolved |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 300k eval: mean reward `3131.43 +/- 2495.46`, mean length `1937.70`, max-step `2/10`; best remains 270k `4663.19` | latest checkpoint regressed, but best checkpoint still has clean `0/10` max-step |

Notes:

- Neither confirmation job has written `exit_code`, `finished_at`, `final_model.zip`, or `vec_normalize_final.pkl`; eval20 is still blocked.
- Seed13's latest checkpoint is noisier than 270k-290k, so final eval20 should use the saved best model and matching `vec_normalize.pkl`, not the raw latest checkpoint.
- Seed12 remains the dominant failure risk. Wait for normal completion and final eval20 before deciding whether the hard reward iteration needs an extra seed, longer training, or a reward/control stability follow-up.

### 2026-07-05 13:53 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 280k eval: mean reward `2330.23 +/- 629.42`, mean length `3622.70`, max-step `8/10`; best is now 280k by reward | reward-best is poorly aligned with completion; timeout exposure worsened |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest eval remains 300k: mean reward `3131.43 +/- 2495.46`, mean length `1937.70`, max-step `2/10`; best remains 270k `4663.19` | no new evidence since 13:51 |

Notes:

- Seed12 now illustrates the key hard-task risk: a higher reward checkpoint can still be dominated by max-step failures (`8/10`), so confirmation must rely on eval20 success and termination reasons, not reward alone.
- Neither run has final artifacts; keep waiting to 400k.
- Do not update queue state or submit eval20 until normal completion writes `exit_code` and final model/stat files.

### 2026-07-05 13:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 280k: mean reward `2330.23 +/- 629.42`, mean length `3622.70`, max-step `8/10`; best remains 280k by reward | reward-best remains timeout-dominated |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 310k eval: mean reward `4758.73 +/- 452.70`, mean length `1853.90`, max-step `0/10`; best is now 310k | strong seed recovered after 300k regression and set a new clean best |

Notes:

- Seed13 is again highly promising as a single seed: 310k is both reward-best and `0/10` max-step.
- Seed12 remains the blocking seed; its reward-best checkpoint is still dominated by max-step failures.
- Continue both jobs to 400k. Final decision still requires eval20 on saved best models with matching `vec_normalize.pkl`.

### 2026-07-05 13:57 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 290k eval: mean reward `2220.45 +/- 1005.76`, mean length `3506.30`, max-step `7/10`; best remains 280k `2330.23` with `8/10` max-step | persistent timeout-dominated seed |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 320k eval: mean reward `4356.99 +/- 726.47`, mean length `1675.90`, max-step `0/10`; best remains 310k `4758.73` | still strong and clean, though below 310k best |

Notes:

- Seed12 has not recovered: 280k and 290k remain dominated by max-step failures despite high reward.
- Seed13 continues to provide a usable single-seed signal with repeated `0/10` max-step checkpoints.
- Continue to 400k. Final decision depends on eval20 termination reasons, especially whether seed12 can pass success gate despite timeout-heavy eval checkpoints.

### 2026-07-05 14:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 290k: mean reward `2220.45 +/- 1005.76`, mean length `3506.30`, max-step `7/10`; best remains 280k `2330.23` with `8/10` max-step | persistent timeout-dominated seed |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 330k eval: mean reward `4360.71 +/- 1058.14`, mean length `1487.00`, max-step `0/10`; best remains 310k `4758.73` | still clean and usable as a single-seed signal |

Notes:

- Seed13 continues to show reliable completion after 310k: 320k and 330k are both `0/10` max-step.
- Seed12 remains the blocking confirmation seed and still needs final eval20 termination evidence before any reward/control change is justified.
- Keep both jobs running to 400k; do not update queue status until normal completion artifacts are present.

### 2026-07-05 14:03 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 300k eval: mean reward `1704.81 +/- 932.98`, mean length `3645.10`, max-step `8/10`; best remains 280k `2330.23` with `8/10` max-step | persistent timeout-dominated seed, no recovery yet |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | latest eval remains 330k: mean reward `4360.71 +/- 1058.14`, mean length `1487.00`, max-step `0/10`; best remains 310k `4758.73` | clean single-seed signal continues |

Notes:

- Seed12 has now shown timeout-heavy checkpoints at 280k, 290k, and 300k; final eval20 is likely to determine whether this reward preset is insufficient for robust hard confirmation.
- Seed13 remains strong, but confirmation cannot pass on one clean seed.
- Continue to 400k and wait for normal completion artifacts before eval20 or reward changes.

### 2026-07-05 14:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 300k: mean reward `1704.81 +/- 932.98`, mean length `3645.10`, max-step `8/10`; best remains 280k `2330.23` with `8/10` max-step | persistent timeout-dominated seed |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 340k eval: mean reward `4003.31 +/- 1282.16`, mean length `1568.10`, max-step `1/10`; best remains 310k `4758.73` | still mostly clean, but one max-step reappeared |

Notes:

- Seed13 remains viable, but 340k shows that even the strong seed is not perfectly monotonic; final eval20 must use the saved best model and inspect terminations.
- Seed12 remains the main blocker and has not produced a clean checkpoint after 260k.
- Continue to 400k. No eval20 or queue status transition until final artifacts are present.

### 2026-07-05 14:12 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 310k eval: mean reward `2807.75 +/- 1342.34`, mean length `3384.10`, max-step `6/10`; best is now 310k | reward improved and max-step exposure eased from 8/10 to 6/10, but this seed remains timeout-prone |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 350k eval: mean reward `3848.08 +/- 1380.41`, mean length `1642.90`, max-step `1/10`; best remains 310k `4758.73` with `0/10` max-step | still a strong seed, though latest remains below the clean best checkpoint |

Notes:

- Both active runs are still using `--scenario waypoint_nav/trainability/hard_reward_stability_v1`, whose effective `task_config.n_waypoints` is `4`; this is not a two-waypoint diagnostic run.
- Seed12 improved at 310k, but the current best still has `6/10` max-step episodes, so final eval20 termination evidence remains mandatory before deciding whether to keep this reward preset or iterate it again.
- Seed13 remains viable as a clean single-seed signal; confirmation still cannot pass or fail until both runs complete normally and saved best models are evaluated with matching `vec_normalize.pkl`.

### 2026-07-05 14:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 320k eval: mean reward `2851.17 +/- 923.61`, mean length `2757.70`, max-step `4/10`; best is now 320k | improving after the 280k-300k timeout-heavy window, but still not clean enough for confirmation |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 360k eval: mean reward `4340.92 +/- 725.43`, mean length `1658.10`, max-step `1/10`; best remains 310k `4758.73` with `0/10` max-step | strong and stable enough to continue; latest still has one timeout |

Notes:

- Seed12 is no longer flatly stuck: 310k and 320k improved both reward and max-step exposure. Do not stop it before 400k.
- Seed13 remains a likely pass candidate, but saved-best eval20 is still required because recent checkpoints alternate between `0/10` and `1/10` max-step.
- No run has `exit_code`, `final_model.zip`, or `vec_normalize_final.pkl`; evaluation and queue state transition remain pending.

### 2026-07-05 14:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 330k eval: mean reward `2725.74 +/- 398.50`, mean length `3772.80`, max-step `9/10`; best remains 320k `2851.17` with `4/10` max-step | regressed again; this seed is still the hard-task reliability bottleneck |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 370k eval: mean reward `4486.34 +/- 345.15`, mean length `1809.00`, max-step `0/10`; best remains 310k `4758.73` with `0/10` max-step | strong and clean; repeated no-timeout evidence |

Notes:

- Seed13 looks usable as a single seed, but confirmation still cannot pass without seed12 and seed11 aggregate evidence.
- Seed12 has now alternated between partial recovery at 320k and severe timeout exposure at 330k. If eval20 on the saved best model also shows timeout-heavy failures, the next iteration should target hard reward/control reliability rather than treating reward-best as solved.
- Continue both jobs to normal 400k completion. Do not submit eval20 until `exit_code` and final artifacts are present.

### 2026-07-05 14:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | latest eval remains 330k: mean reward `2725.74 +/- 398.50`, mean length `3772.80`, max-step `9/10`; best remains 320k `2851.17` with `4/10` max-step | still the hard-task reliability bottleneck |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 380k eval: mean reward `3541.86 +/- 2001.90`, mean length `2123.20`, max-step `2/10`; best remains 310k `4758.73` with `0/10` max-step | latest checkpoint regressed, but saved-best remains clean |

Notes:

- Neither run has written `exit_code`, `final_model.zip`, or `vec_normalize_final.pkl`; eval20 is still pending.
- Seed13's 380k regression reinforces that final checkpoint reward is not the decision metric; use saved best with matching `vec_normalize.pkl` for eval20.
- Seed12 remains the gating seed. If saved-best eval20 cannot clear the success gate, treat this as a hard reward/control reliability problem and iterate the preset rather than extending the same run blindly.

### 2026-07-05 14:27 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 340k eval: mean reward `2841.76 +/- 967.89`, mean length `3623.50`, max-step `8/10`; best remains 320k `2851.17` with `4/10` max-step | timeout-heavy again; seed12 remains the gating seed |
| `confirm_hard_reward_stability_s13` | running on OUC GPU 2; no exit code yet | 390k eval: mean reward `3582.12 +/- 1517.80`, mean length `1797.30`, max-step `1/10`; best remains 310k `4758.73` with `0/10` max-step | near completion; saved-best remains clean despite latest variability |

Notes:

- Both runs are still healthy at runtime: tmux sessions exist, no exit code is written, and no OOM/NaN evidence was observed.
- Do not submit eval20 yet: `final_model.zip` and `vec_normalize_final.pkl` are still absent for both runs.
- Seed12's 330k/340k behavior suggests that if saved-best eval20 fails, the next reward iteration should directly reduce timeout-prone behavior rather than increasing generic reward magnitude.

### 2026-07-05 14:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 380k eval: mean reward `2732.34 +/- 802.10`, mean length `3135.50`, max-step `7/10`; best remains 320k `2851.17` with `4/10` max-step | persistent timeout-heavy confirmation seed |
| `confirm_hard_reward_stability_s13` | train completed; eval20 completed on OUC GPU 2 | eval20 success_rate `0.95` (`19/20`), mean reward `4230.34 +/- 1311.90`, mean length `1857.40`; failures: `max_steps_exceeded=1`; success_source: `termination.success`; VecNormalize loaded: `true` | confirmation pass for this seed; visual evidence generated |

Notes:

- Seed13 training finished normally at `2026-07-05T14:26:54+08:00`; eval run `go_20260705_142928_ouc-server_eval_wpn_hard_reward_stability_confirm_s13_sac` finished with exit `0`.
- Seed13 visual evidence is indexed at `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_stability_v1_sac_seed13_20260705_115155/evaluations/media/visual_manifest.json` and `VISUAL_EVIDENCE.md`.
- Queue row `confirm_hard_reward_stability_s13` is now `eval_completed_confirmation_pass`; do not aggregate hard_reward_stability until seed12 completes and gets eval20.

### 2026-07-05 14:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | running on OUC GPU 0; no exit code yet | 390k eval: mean reward `2468.10 +/- 1343.86`, mean length `3411.30`, max-step `8/10`; best remains 320k `2851.17` with `4/10` max-step | still timeout-heavy near the end of training |

Notes:

- Seed12 has not written `final_model.zip` or `vec_normalize_final.pkl`; eval20 is still pending.
- Because seed13 passed eval20 and seed11 already passed pilot eval20, seed12 is now the only remaining gate before hard_reward_stability can be aggregated.
- If seed12 saved-best eval20 mirrors the training eval timeout pattern, the next work item should be a new hard reward/control reliability preset, focused on reducing `max_steps_exceeded`.

### 2026-07-05 15:10 +0800

Decision: `INSPECT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_hard_reward_stability_s12` | train completed; eval20 completed on OUC GPU 0 | eval20 success_rate `0.30` (`6/20`), mean reward `3116.87 +/- 1020.98`, mean length `3148.95`; failures: `max_steps_exceeded=12`, `attitude_exceeded=2`; success_source: `termination.success`; VecNormalize loaded: `true` | confirmation fail for this seed |
| `hard_reward_stability_v1_s11_s12_s13` | aggregate complete | success_rate mean `0.717 +/- 0.362`; per seed: s11 `0.90`, s12 `0.30`, s13 `0.95` | aggregate fails hard confirmation gate |

Notes:

- `hard_reward_stability_v1` is not reliable enough for the hard 4-waypoint FLS task. It fixed many max-step failures for s11/s13, but s12 exposes severe seed sensitivity.
- Failure mode is mostly timeout/slow-progress: across eval20, s12 has `12/20` `max_steps_exceeded` and only `6/20` success. Attitude still appears in `2/20`.
- Next step: create a new hard reward/control reliability preset that specifically reduces timeout-prone behavior while keeping task semantics, success thresholds, FLS, obstacle, terrain, and current settings unchanged.

### 2026-07-05 15:25 +0800

Decision: `INSPECT`

Config-source check:

- Current WaypointNav training settings are selected by `--scenario waypoint_nav/...` from `gym_ocean/config/waypoint_nav/`; `matrix.yaml` and `matrix.md` remain index/semantics documents, not training inputs.
- `gym_ocean.config.list_configs()` now exposes 18 `waypoint_nav/*` scenarios.
- Main evidence-bearing scenarios are still only `n_waypoints >= 3`: the `medium*` trainability/reward presets, `chain_long`, `hard`, `hard_reward_stability_v1`, and the new `hard_reward_reliability_v2`.
- `n_waypoints=2` scenarios are too simple because `waypoints[0]` is the spawn point, leaving one target leg. They stay diagnostic-only and must not be launched, promoted, or aggregated as proof that the main WaypointNav task is solved.
- Added queue entry `pilot_hard_reward_reliability_v2_s11` as the next hard-task reward iteration candidate, pending local env validation and Git-only remote sync.
- Local validation for `waypoint_nav/trainability/hard_reward_reliability_v2` passed: config is listed, effective `task_config.n_waypoints=4`, FLS is enabled, `max_steps=4000`, and 20 random-rollout episodes completed without NaN/crash. Queue env validation id updated to `2026-07-05_hard_reward_reliability_v2_validation_pass`.

### 2026-07-05 15:23 +0800

Decision: `CONTINUE`

| Job | Runtime | Evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | submitted to `ouc-server` GPU 0; remote synced to commit `a39e49e` | run id `go_20260705_152300_ouc-server_wpn_hard_reward_reliability_v2_s11_sac`; scenario `waypoint_nav/trainability/hard_reward_reliability_v2`; budget `400000`; seed `11`; warm-start source `hard_reward_stability_v1_sac_seed13_20260705_115155/best_model.zip` | startup healthy: tmux exists, Python env is `auv`, pretrained model and `vec_normalize.pkl` exist, 45-dim FLS SAC model loaded |

Notes:

- This run remains a single-seed pilot, not a claim. Gate is eval20 success_rate `>= 0.80`, clear `success_source`, VecNormalize loaded, and no dominant timeout/attitude failure mode.
- If pilot passes, launch seed 12/13 confirmation; if it fails, inspect termination distribution before further reward or curriculum changes.

### 2026-07-05 15:28 +0800

Decision: `WAIT`

| Job | Runtime | Evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0 | latest visible rollout log at `5313` steps: ep_len_mean `1.33e3`, ep_rew_mean `-685`; process CPU active, tmux exists, no exit code yet | wait for first 10k train eval; low GPU util is expected for CPU-heavy env stepping |
| `confirm_medium_s12` | newly submitted to OUC GPU 1 | run id `go_20260705_152744_ouc-server_wpn_medium_confirm_s12_sac`; output `algorithms/baseline/output/waypoint_nav/trainability/medium_sac_seed12_20260705_152749` | startup healthy: 21-dim no-FLS SAC model, VecNormalize enabled |
| `confirm_medium_s13` | newly submitted to OUC GPU 2 | run id `go_20260705_152745_ouc-server_wpn_medium_confirm_s13_sac`; output `algorithms/baseline/output/waypoint_nav/trainability/medium_sac_seed13_20260705_152749` | startup healthy: 21-dim no-FLS SAC model, VecNormalize enabled |

Notes:

- `medium` seed11 already passed eval20, but single seed is not enough. Seed12/13 confirmation fills the baseline three-waypoint evidence gap while OUC GPUs are idle.
- Do not judge `hard_reward_reliability_v2` from the early negative reward. Its first meaningful gate is completed training eval plus eval20 termination distribution.

### 2026-07-05 15:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; process CPU active | 10k eval reward `-1051.67 +/- 986.57`, length `2947.60 +/- 1435.88`; 20k eval reward `-1406.14 +/- 1104.51`, length `3607.00 +/- 1179.00` | runtime clean, but early hard-task signal is timeout-heavy; wait to full training/eval20 before reward changes |
| `confirm_medium_s12` | running on OUC GPU 1; process CPU active | 10k eval reward `-236.37 +/- 287.28`, length `842.10 +/- 529.63`; latest rollout around `17.3k` steps, ep_len_mean `2.16e3`, ep_rew_mean `-884` | runtime clean; early signal mixed, continue |
| `confirm_medium_s13` | running on OUC GPU 2; process CPU active | 10k eval reward `67.72 +/- 30.69`, length `117.60 +/- 133.79`; 20k eval reward `-670.19 +/- 517.88`, length `2058.70 +/- 1031.44` | runtime clean; early eval is volatile, continue |

Notes:

- No run has completed or written an exit code, so no eval20 is submitted yet.
- `hard_reward_reliability_v2` is not stopped from weak 10k/20k reward because it is a long hard FLS task and early points are noisy. The decision point remains post-training eval20 with termination distribution.
- Do not fill OUC GPU 3 with two-waypoint diagnostics; those remain diagnostic-only and are not main model evidence.

### 2026-07-05 15:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; no exit code | 30k eval reward `-478.09 +/- 917.47`, length `2507.10 +/- 1691.40`; best model refreshed at 30k after weak 10k/20k evals | runtime clean; still long-episode hard-task signal, but improving enough to continue |
| `confirm_medium_s12` | running on OUC GPU 1; no exit code | 30k eval reward `-497.43 +/- 851.37`, length `1863.90 +/- 1392.49`; 40k eval reward `-409.34 +/- 660.11`, length `1344.70 +/- 1189.86` | runtime clean; still weak but improving slowly, continue to full budget |
| `confirm_medium_s13` | running on OUC GPU 2; no exit code | 10k eval reward `67.72 +/- 30.69`, length `117.60 +/- 133.79`; 20k/30k regressed; 40k eval reward `79.51 +/- 136.30`, length `337.90 +/- 289.41`, best model refreshed | runtime clean; recovered to positive short-episode eval, continue |

Notes:

- `best_model.zip` and matching `vec_normalize.pkl` exist for all three runs; `final_model.zip`, `vec_normalize_final.pkl`, and remote `exit_code` are still absent.
- No eval20 is submitted before normal training completion.
- No reward/config modification is made from these early train-eval points.
- OUC GPU 3 remains idle, but it is intentionally not filled with two-waypoint diagnostic work or premature hard-v2 confirmation before the pilot has post-training eval20 evidence.

### 2026-07-05 15:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; no exit code | 40k eval reward `0.71 +/- 155.42`, length `883.40 +/- 1559.14`; best model refreshed at 40k | runtime clean; recovery signal after weak 10k/20k, continue to full budget |
| `confirm_medium_s12` | running on OUC GPU 1; no exit code | 40k eval reward `-409.34 +/- 660.11`, length `1344.70 +/- 1189.86`; latest rollout around `47.5k`, ep_len_mean `1.98e3`, ep_rew_mean `-548` | runtime clean; weak seed so far, continue |
| `confirm_medium_s13` | running on OUC GPU 2; no exit code | 50k eval reward `267.06 +/- 328.56`, length `615.20 +/- 179.84`; best model refreshed at 50k | runtime clean; recovery signal strengthened, continue |

Notes:

- No eval20 is submitted because none of the three runs has written `exit_code`.
- The hard v2 pilot is not yet a pass: its 40k recovery must survive full-budget training and eval20 termination inspection.
- `medium` baseline confirmation remains worth continuing because seed13 is recovering and seed12 can still recover later, as seed11 did in the earlier pilot.

### 2026-07-05 15:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code | 50k eval reward `-45.33 +/- 323.40`, length `2097.90 +/- 1838.12`; saved best remains the 40k checkpoint with matching `vec_normalize.pkl` | runtime clean; hard-task signal remains volatile and not yet pass/fail evidence |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code | 50k eval reward `-82.24 +/- 504.71`, length `2752.80 +/- 741.60`; 60k eval reward `232.41 +/- 392.57`, length `2437.90 +/- 1124.46`; best refreshed at 60k | runtime clean; seed12 has recovered to a positive eval point, continue to full budget |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code | 60k eval reward `197.92 +/- 437.05`, length `1367.80 +/- 968.19`; 70k eval reward `-197.83 +/- 927.03`, length `2818.20 +/- 545.40`; saved best remains 50k | runtime clean; latest point regressed but saved-best evidence is still usable after completion/eval20 |

Notes:

- No eval20 is submitted because all three active 3/4-waypoint runs are still training.
- `remote_experiment status` still lists old `go_20260705_035247_ouc-server_wpn_obstacle_dynamic_sac_s11` as `running`, but it has no tmux session, no live process, no exit code, and a stale log mtime from `2026-07-05 04:22`; it is a two-waypoint diagnostic residue and must not guide current main-task scheduling.
- OUC GPU 3 remains intentionally idle rather than launching new two-waypoint diagnostics or premature hard-v2 confirmation before the pilot has eval20 termination evidence.

### 2026-07-05 15:49 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; Python process active at ~100% CPU; no exit code | 60k eval reward `-341.11 +/- 648.81`, length `3264.80 +/- 1474.34`; saved best still remains the 40k checkpoint | runtime clean; latest point is long-episode/weak again, but hard pilot decision remains post-training eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; Python process active at ~100% CPU; no exit code | latest visible eval remains 60k reward `232.41 +/- 392.57`, length `2437.90 +/- 1124.46`; log mtime has not advanced since `15:46` but process is active | not stale enough for STOP; likely inside long env/eval segment, continue watching |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; Python process active at ~100% CPU; no exit code | latest rollout around `77.3k`; latest eval remains 70k reward `-197.83 +/- 927.03`, length `2818.20 +/- 545.40`; saved best remains 50k | runtime clean; reward volatile, continue to full budget |

Notes:

- No eval20 is submitted: none of the three active 3/4-waypoint runs has `exit_code`.
- No Traceback/OOM/NaN/Inf was found in the monitored log slices.
- No reward/config/evaluator change is justified from these intermediate train-eval points.

### 2026-07-05 15:51 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; Python process active at ~100% CPU; no exit code | latest visible eval remains 60k reward `-341.11 +/- 648.81`, length `3264.80 +/- 1474.34`; saved best still remains the 40k checkpoint | runtime clean; hard task is still too early for reward decisions |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; Python process active at ~100% CPU; no exit code | 70k eval reward `103.17 +/- 499.92`, length `2547.50 +/- 793.76`; saved best remains 60k | runtime clean; s12 remains positive but long-episode/variable, continue to full budget |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; Python process active at ~100% CPU; no exit code | 80k eval reward `2.29 +/- 429.67`, length `1753.60 +/- 1280.60`; saved best remains 50k | runtime clean; latest recovered from 70k regression but remains volatile |

Notes:

- No eval20 is submitted because all three active main-task runs are still training.
- `remote_experiment status` still reports only the same three active 3/4-waypoint tmux sessions plus the stale two-waypoint `obstacle_dynamic` residue.
- No Traceback/OOM/NaN/Inf signal was found in the latest log scan.

### 2026-07-05 15:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; Python process active at ~100% CPU; no exit code | latest visible eval remains 60k reward `-341.11 +/- 648.81`, length `3264.80 +/- 1474.34`; saved best remains 40k | runtime clean; log is quiet but process is active inside a long hard-task segment |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; Python process active at ~100% CPU; no exit code | latest visible rollout around `77.9k`; latest eval remains 70k reward `103.17 +/- 499.92`, length `2547.50 +/- 793.76`; saved best remains 60k | runtime clean; keep full-budget confirmation |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; Python process active at ~100% CPU; no exit code | latest visible eval remains 80k reward `2.29 +/- 429.67`, length `1753.60 +/- 1280.60`; saved best remains 50k | runtime clean; keep full-budget confirmation |

Notes:

- No eval20 is submitted; all three active 3/4-waypoint runs still report `exit=running`.
- No Traceback/OOM/NaN/Inf keyword appears in the latest logs.
- Queue TSV is unchanged because all affected rows remain `running`.

### 2026-07-05 15:53 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code | latest visible eval remains 60k reward `-341.11 +/- 648.81`, length `3264.80 +/- 1474.34`; saved best remains 40k | runtime clean; continue waiting for the next eval/log flush |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code | latest visible rollout around `77.9k`; latest eval remains 70k reward `103.17 +/- 499.92`, length `2547.50 +/- 793.76`; saved best remains 60k | runtime clean; full-budget confirmation still in progress |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code | latest visible rollout around `87.9k`; latest eval remains 80k reward `2.29 +/- 429.67`, length `1753.60 +/- 1280.60`; saved best remains 50k | runtime clean; full-budget confirmation still in progress |

Notes:

- No eval20 is submitted because all active main-task jobs remain `running`.
- `remote_experiment status` matches direct SSH: three active main-task tmux sessions, plus stale two-waypoint `obstacle_dynamic` residue.
- No code/config/reward/evaluator change is made from intermediate train-eval evidence.

### 2026-07-05 15:55 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code | 70k eval reward `-503.19 +/- 405.58`, length `3891.10 +/- 326.70`; latest rollout around `72.5k`; saved best remains 40k | runtime clean but weak; do not change reward until completed training + eval20 termination distribution |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code | 80k eval reward `243.23 +/- 213.04`, length `2431.80 +/- 882.10`; best refreshed at 80k; latest rollout around `85.2k` | runtime clean; seed12 now has the strongest medium confirmation signal so far |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code | 90k eval reward `31.83 +/- 792.42`, length `2823.30 +/- 401.59`; saved best remains 50k | runtime clean; reward remains volatile but confirmation is still in progress |

Notes:

- No eval20 is submitted because no active main-task job has written `exit_code`.
- `medium_s12` improved and refreshed best at 80k, but final evidence still requires completed training and eval20.
- `hard_reward_reliability_v2_s11` is weak at 70k, but it remains a hard FLS pilot; the decision gate is post-training eval20 with termination reasons, not intermediate reward.

### 2026-07-05 15:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code | latest rollout around `78.2k`; latest eval remains 70k reward `-503.19 +/- 405.58`, length `3891.10 +/- 326.70`; saved best remains 40k | runtime clean; hard pilot remains weak but not yet actionable until eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code | latest rollout around `85.2k`; latest eval remains 80k reward `243.23 +/- 213.04`, length `2431.80 +/- 882.10`; saved best refreshed at 80k | runtime clean; medium confirmation signal is improving |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code | latest rollout around `96.2k`; latest eval remains 90k reward `31.83 +/- 792.42`, length `2823.30 +/- 401.59`; saved best remains 50k | runtime clean; medium confirmation remains volatile |

Notes:

- No eval20 is submitted because all active main-task runs remain `running`.
- GPU utilization is low but expected for CPU-heavy env stepping; all three tmux sessions exist.
- Queue TSV is unchanged because no run has completed or failed.

### 2026-07-05 15:58 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code | latest rollout still around `78.2k`; latest eval remains 70k reward `-503.19 +/- 405.58`, length `3891.10 +/- 326.70`; saved best remains 40k | runtime clean; hard pilot continues despite weak intermediate reward |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code | 90k eval reward `25.95 +/- 637.47`, length `2551.80 +/- 388.63`; saved best remains 80k | runtime clean; latest regressed but saved-best still improved versus earlier checkpoints |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code | 100k eval reward `-118.22 +/- 502.33`, length `2624.60 +/- 776.96`; saved best remains 50k | runtime clean; seed13 remains volatile and must be judged by eval20 after completion |

Notes:

- No eval20 is submitted because all three active main-task runs remain `running`.
- `remote_experiment status` matches direct SSH for the active 3/4-waypoint sessions.
- Continue to full budget; do not alter reward/config from intermediate training eval.

### 2026-07-05 15:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code | 80k eval reward `-160.20 +/- 601.59`, length `2402.20 +/- 1459.55`; saved best remains 40k | runtime clean; weaker than desired but improved from 70k, still wait for eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code | latest rollout around `93.7k`; latest eval remains 90k reward `25.95 +/- 637.47`, length `2551.80 +/- 388.63`; saved best remains 80k | runtime clean; continue full-budget confirmation |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code | latest rollout around `106.0k`; latest eval remains 100k reward `-118.22 +/- 502.33`, length `2624.60 +/- 776.96`; saved best remains 50k | runtime clean; continue full-budget confirmation |

Notes:

- No eval20 is submitted because all active main-task runs remain `running`.
- `hard_reward_reliability_v2_s11` remains below pass-like training evidence; final decision still requires eval20 termination reasons.
- Queue TSV remains unchanged.

### 2026-07-05 16:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; log mtime `16:02:32` | 90k eval reward `150.35 +/- 408.89`, length `2420.80 +/- 1438.08`; best refreshed at 90k with `vec_normalize.pkl` saved alongside `best_model.zip` | runtime clean; hard FLS signal recovered from 80k but still needs completed training + eval20 before reward decisions |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; log mtime `16:03:08` | 100k eval reward `317.00 +/- 696.05`, length `2098.60 +/- 1059.21`; best refreshed at 100k; latest 110k eval reward `28.32 +/- 303.41` | runtime clean; saved-best signal is improving but final evidence still waits for eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; log mtime `16:03:36` | 110k eval reward `391.98 +/- 341.34`, length `1491.60 +/- 1099.63`; best refreshed at 110k; latest 120k eval reward `-56.74 +/- 1615.70` | runtime clean; seed13 remains volatile but has a new best checkpoint |

Notes:

- No eval20 is submitted because all three active 3/4-waypoint runs remain `running`.
- Direct SSH and `remote_experiment status` agree on the three active mainline tmux sessions; the old two-waypoint `obstacle_dynamic` row remains stale metadata only.
- No Traceback/OOM/NaN/Inf was found in the monitored log slices.
- No code/config/reward/evaluator change is made from intermediate training eval evidence.

### 2026-07-05 16:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:02:32` | latest visible eval remains 90k reward `150.35 +/- 408.89`, length `2420.80 +/- 1438.08`; best remains 90k | short log quiet period only; process is active, not stale enough for STOP |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:04:42` | latest rollout around `117.0k`; latest eval remains 110k reward `28.32 +/- 303.41`; best remains 100k | runtime clean; continue toward 300k before eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:03:36` | latest visible eval remains 120k reward `-56.74 +/- 1615.70`, length `2189.20 +/- 1183.67`; best remains 110k | short log quiet period only; process is active, keep waiting |

Notes:

- No eval20 is submitted because no active main-task run has completed.
- Direct process inspection confirms all three `train.py` commands still use config-selected `--scenario waypoint_nav/...`.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged because all affected jobs are still `running`.

### 2026-07-05 16:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:07:24` | 100k eval reward `60.32 +/- 389.32`, length `2716.00 +/- 1409.76`; latest rollout around `102.2k`; best remains 90k | runtime clean; hard FLS pilot still needs completed train + eval20 termination distribution before deciding reward/curriculum change |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:07:19` | 120k eval reward `-132.80 +/- 757.39`, length `2426.10 +/- 929.73`; latest rollout around `122.6k`; best remains 100k | runtime clean; current eval regressed but confirmation remains in progress |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Sl+` at ~100% CPU; log mtime `16:07:05` | 130k eval reward `359.86 +/- 542.08`, length `1525.40 +/- 1144.22`; latest rollout around `132.3k`; best remains 110k | runtime clean; seed13 has recovered near its saved best but final evidence waits for eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- All active process commands use `--scenario waypoint_nav/...` and therefore select presets from `gym_ocean/config/waypoint_nav/`.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:07:24` | latest visible eval remains 100k reward `60.32 +/- 389.32`, length `2716.00 +/- 1409.76`; latest rollout around `102.2k`; best remains 90k | process is active; no STOP condition; continue to 400k before eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:07:19` | latest visible eval remains 120k reward `-132.80 +/- 757.39`, length `2426.10 +/- 929.73`; latest rollout around `122.6k`; best remains 100k | process is active; continue full-budget confirmation despite intermediate regression |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:08:49` | latest rollout around `139.7k`; latest eval remains 130k reward `359.86 +/- 542.08`, length `1525.40 +/- 1144.22`; best remains 110k | runtime clean; strongest current medium confirmation trace but still not final evidence |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- `remote_experiment status`, direct tmux, and process inspection agree on the three active 3/4-waypoint runs.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:10 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:07:24` | latest visible eval remains 100k reward `60.32 +/- 389.32`, length `2716.00 +/- 1409.76`; latest rollout around `102.2k`; best remains 90k | process active; short log quiet period only; continue to full 400k |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Sl+` at ~100% CPU; log mtime `16:10:28` | 130k eval reward `75.86 +/- 545.60`, length `2856.60 +/- 347.31`; best remains 100k | runtime clean; latest recovered from 120k regression but still below saved best |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Sl+` at ~100% CPU; log mtime `16:09:38` | 140k eval reward `593.44 +/- 196.85`, length `1534.00 +/- 1205.35`; best refreshed at 140k with `vec_normalize.pkl` saved alongside `best_model.zip` | runtime clean; seed13 now has the strongest medium confirmation checkpoint so far |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Active commands still use `--scenario waypoint_nav/...` from `gym_ocean/config/waypoint_nav/`.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:11 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:11:38` | 110k eval reward `160.63 +/- 620.73`, length `3013.50 +/- 1533.30`; best refreshed at 110k with `vec_normalize.pkl` saved alongside `best_model.zip` | runtime clean; hard FLS pilot improved but still needs completed training + eval20 termination distribution |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:11:03` | latest rollout around `132.6k`; latest eval remains 130k reward `75.86 +/- 545.60`, length `2856.60 +/- 347.31`; best remains 100k | runtime clean; continue full-budget confirmation |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:11:21` | latest rollout around `147.9k`; latest eval remains 140k reward `593.44 +/- 196.85`, length `1534.00 +/- 1205.35`; best remains 140k | runtime clean; strongest current medium confirmation checkpoint remains seed13 140k |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- `remote_experiment status`, direct tmux, and process inspection agree on the three active 3/4-waypoint runs.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:12:45` | latest rollout around `114.3k`; latest eval remains 110k reward `160.63 +/- 620.73`, length `3013.50 +/- 1533.30`; best remains 110k | runtime clean; continue hard FLS pilot to 400k |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:11:03` | latest rollout around `132.6k`; latest eval remains 130k reward `75.86 +/- 545.60`, length `2856.60 +/- 347.31`; best remains 100k | short log quiet period only; process active; continue confirmation |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:13:03` | 150k eval reward `653.73 +/- 255.96`, length `2037.60 +/- 1184.68`; best refreshed at 150k with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout around `151.2k` | runtime clean; medium seed13 continues to strengthen but final evidence still requires eval20 after completion |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Active commands still use `--scenario waypoint_nav/...` from `gym_ocean/config/waypoint_nav/`.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:15 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime still `16:12:45` | latest rollout around `114.3k`; latest eval remains 110k reward `160.63 +/- 620.73`, length `3013.50 +/- 1533.30`; best remains 110k | process active; short log quiet period only; continue to 400k before eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:14:22` | 140k eval reward `231.46 +/- 633.77`, length `2342.00 +/- 1059.79`; latest rollout around `141.7k`; best remains 100k | runtime clean; seed12 recovered versus 120k/130k but still judged after full-budget eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at ~100% CPU; log mtime `16:13:57` | 150k eval reward `653.73 +/- 255.96`, length `2037.60 +/- 1184.68`; latest rollout around `155.4k`; best remains 150k | runtime clean; strongest medium confirmation signal so far, still not final evidence |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- `remote_experiment status`, direct tmux, and process inspection agree on the three active 3/4-waypoint runs.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `58:39`; log mtime `16:18:34` | latest visible eval remains 120k reward `125.27 +/- 687.18`; best remains 110k; latest rollout shows `episodes=56`, `ep_rew_mean=-310` | runtime clean; hard FLS pilot still needs full 400k training plus eval20 termination distribution before any reward/curriculum decision |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `53:55`; log mtime `16:20:51` | 160k eval reward `638.42 +/- 612.53`; best remains 150k reward `836.70 +/- 831.35`; latest rollout `ep_rew_mean=-47.1` | runtime clean; seed12 has recovered strongly but final status waits for completion + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `53:55`; log mtime `16:21:23` | 170k eval reward `1399.99 +/- 940.37`; best refreshed at 170k with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout `ep_rew_mean=257` | runtime clean; strongest current medium confirmation trace, still not final evidence until eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Direct process inspection confirms active commands use config-selected `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` or `--scenario waypoint_nav/trainability/medium`; no waypoint coordinates or environment difficulty are encoded in algorithm config or remote command.
- `remote_experiment status` still lists stale `obstacle_dynamic` metadata, but tmux and process inspection show only the three current 3/4-waypoint mainline runs are active.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:23 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:00:13`; log mtime `16:21:45` | 130k eval reward `239.81 +/- 692.43`; best refreshed at 130k with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout around `126.9k` | runtime clean; reward trend improved but hard FLS pilot still needs full 400k + eval20 termination distribution |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `55:29`; log mtime `16:22:41` | latest eval remains 160k reward `638.42 +/- 612.53`; best remains 150k reward `836.70 +/- 831.35`; latest rollout around `168.0k`, `ep_rew_mean=-33.4` | runtime clean; seed12 continues improving but remains pending final eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `55:29`; log mtime `16:22:35` | 180k eval reward `1278.74 +/- 757.93`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `178.0k`, `ep_rew_mean=257` | runtime clean; strong medium confirmation trace, still not final evidence until completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD is `a39e49e`, matching the committed config/reward preset used for these runs.
- GPU3 is idle, but no new job is launched: two-waypoint scenarios are diagnostic only, and hard v2 seed12/13 wait for seed11 completion + eval20 gate.
- `remote_experiment status` still lists stale `obstacle_dynamic` metadata; tmux and process inspection remain authoritative and show only the three current 3/4-waypoint runs.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:24 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:01:45`; log mtime still `16:21:45` | latest visible eval remains 130k reward `239.81 +/- 692.43`; best remains 130k with `vec_normalize.pkl` saved alongside `best_model.zip` | process active; short log quiet period only; continue to full 400k before eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `57:01`; log mtime `16:24:35` | 170k eval reward `801.51 +/- 804.38`; best remains 150k reward `836.70 +/- 831.35`; latest rollout around `168.0k` | runtime clean; seed12 is close to saved best but still needs full-budget completion + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `57:01`; log mtime `16:23:39` | latest eval remains 180k reward `1278.74 +/- 757.93`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `185.0k`, `ep_rew_mean=313` | runtime clean; strong medium confirmation trace, still not final evidence |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:03:06`; log mtime still `16:21:45` | latest visible eval remains 130k reward `239.81 +/- 692.43`; best remains 130k with `vec_normalize.pkl` saved alongside `best_model.zip` | process active; log quiet period is still below STOP threshold; continue watching hard FLS pilot |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `58:22`; log mtime still `16:24:35` | latest eval remains 170k reward `801.51 +/- 804.38`; best remains 150k reward `836.70 +/- 831.35` | process active; continue toward 300k and eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Sl+` at `58:22`; log mtime `16:25:34` | 190k eval reward `973.29 +/- 491.67`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `190k` | runtime clean; still a strong medium confirmation run, final status waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:27 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:04:31`; log mtime `16:27:18` | 140k eval reward `144.28 +/- 638.96`; best remains 130k reward `239.81 +/- 692.43`; latest rollout around `140.7k`, `ep_rew_mean=-281` | runtime clean; log is growing again; continue hard FLS pilot to 400k before eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `59:47`; log mtime `16:26:36` | latest eval remains 170k reward `801.51 +/- 804.38`; best remains 150k reward `836.70 +/- 831.35`; latest rollout around `179.2k`, `ep_rew_mean=30.4` | runtime clean; reward trend is improving; continue toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `59:47`; log mtime `16:26:23` | latest eval remains 190k reward `973.29 +/- 491.67`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `193.8k`, `ep_rew_mean=348` | runtime clean; strong medium confirmation trace, final status waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:28 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:05:58`; log mtime still `16:27:18` | latest eval remains 140k reward `144.28 +/- 638.96`; best remains 130k reward `239.81 +/- 692.43`; latest rollout around `140.7k` | process active; continue hard FLS pilot to full 400k before eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:01:14`; log mtime `16:27:42` | 180k eval reward `981.92 +/- 726.93`; best refreshed at 180k with `vec_normalize.pkl` saved alongside `best_model.zip` | runtime clean; seed12 has now exceeded its previous 150k best and should continue to 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:01:14`; log mtime `16:28:39` | 200k eval reward `1299.72 +/- 595.11`; best remains 170k reward `1399.99 +/- 940.37` | runtime clean; strong medium confirmation trace, final status waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:07:20`; log mtime still `16:27:18` | latest eval remains 140k reward `144.28 +/- 638.96`; best remains 130k reward `239.81 +/- 692.43`; latest rollout around `140.7k` | process active; short log quiet period only; continue hard FLS pilot |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:02:36`; log mtime still `16:27:42` | latest eval remains 180k reward `981.92 +/- 726.93`; best remains 180k with `vec_normalize.pkl` saved alongside `best_model.zip` | process active; continue toward 300k and eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:02:36`; log mtime `16:29:26` | latest eval remains 200k reward `1299.72 +/- 595.11`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `203.5k`, `ep_rew_mean=402` | runtime clean; strong medium confirmation trace, final status waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:31 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:08:46`; log mtime `16:31:28` | 150k eval reward `711.86 +/- 496.67`; best refreshed at 150k with `vec_normalize.pkl` saved alongside `best_model.zip` | runtime clean; hard v2 pilot has a much stronger checkpoint, still needs full 400k + eval20 before deciding confirmation |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:04:02`; log mtime `16:31:40` | 190k eval reward `1049.99 +/- 432.41`; best refreshed at 190k with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout around `191.2k`, `ep_rew_mean=69.4` | runtime clean; seed12 continues improving toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Sl+` at `01:04:02`; log mtime `16:31:16` | 210k eval reward `1336.78 +/- 848.80`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `210k`, `ep_rew_mean=466` | runtime clean; strong medium confirmation trace, final status waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:10:10`; log mtime `16:33:09` | latest eval remains 150k reward `711.86 +/- 496.67`; best remains 150k with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout around `156.6k`, `ep_rew_mean=-251` | runtime clean; hard v2 pilot remains promising but still requires full 400k + eval20 before confirmation |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:05:26`; log mtime `16:33:02` | latest eval remains 190k reward `1049.99 +/- 432.41`; best remains 190k; latest rollout around `197.3k`, `ep_rew_mean=137` | runtime clean; seed12 continues improving toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:05:26`; log mtime `16:32:52` | latest eval remains 210k reward `1336.78 +/- 848.80`; best remains 170k reward `1399.99 +/- 940.37`; latest rollout around `217.4k`, `ep_rew_mean=592` | runtime clean; strong medium confirmation trace, final status waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:11:42`; log mtime still `16:33:09` | latest eval remains 150k reward `711.86 +/- 496.67`; best remains 150k; latest rollout around `156.6k`, `ep_rew_mean=-251` | process active; continue hard v2 pilot toward 400k + eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:06:58`; log mtime still `16:33:02` | latest eval remains 190k reward `1049.99 +/- 432.41`; best remains 190k; latest rollout around `197.3k`, `ep_rew_mean=137` | process active; continue toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Sl+` at `01:06:58`; log mtime `16:33:57` | 220k eval reward `1635.29 +/- 865.92`; best refreshed at 220k with `vec_normalize.pkl` saved alongside `best_model.zip` | runtime clean; strongest current medium confirmation checkpoint, final status still waits for completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Remote HEAD remains `a39e49e`; all active commands select scenarios from `gym_ocean/config/waypoint_nav/`.
- `remote_experiment status` still lists stale two-waypoint `obstacle_dynamic` metadata; tmux/process evidence remains authoritative.
- Error keyword scan for Traceback/OOM/NaN/Inf/Exception/Error returned empty for all three active logs.
- Queue TSV remains unchanged.

### 2026-07-05 16:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:17:53`; Python uses 342 MiB, while `ollama` also occupies GPU 0 memory | 160k eval reward `641.28 +/- 433.91`, length `3211.50 +/- 1372.85`; best remains 150k reward `711.86 +/- 496.67` with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout around `156.6k`, `ep_rew_mean=-251` | runtime clean; promising but incomplete; continue to 400k before eval20 or seed12/13 confirmation |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:13:09`; Python uses 342 MiB | latest visible rollout around `218.9k`, `ep_rew_mean=328`; latest eval remains 210k reward `892.98 +/- 897.61`; best remains 200k reward `1357.09 +/- 687.08` with aligned VecNormalize stats | runtime clean; continue toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:13:09`; Python uses 342 MiB | 240k eval reward `1698.33 +/- 659.11`; best refreshed at 240k with `vec_normalize.pkl` saved alongside `best_model.zip`; rollout reward trend improved to `ep_rew_mean=893` | runtime clean; strongest current medium confirmation trace, final status waits for 300k completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Active commands use `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` or `--scenario waypoint_nav/trainability/medium`; both are selected from `gym_ocean/config/waypoint_nav/`.
- The active scenarios are 3/4-waypoint main-task configs, not two-waypoint diagnostics.
- GPU3 is not scheduled: `ollama` currently occupies about 17.8 GiB on GPU3, so it is not a clean eval slot.
- Error keyword scan for Traceback/OOM/NaN/Inf/Killed returned empty for all three active logs.
- Standard run artifacts exist on remote for all three active runs: `RUN_CONTEXT.json`, `RUN_NOTE.md`, `metrics.json`, config snapshots, `best_model.zip`, and aligned `vec_normalize.pkl`.
- Queue TSV remains unchanged because statuses are still `running`.

### 2026-07-05 16:45 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:22:40`; Python uses 342 MiB | 170k eval reward `953.42 +/- 1680.63`, length `3718.30 +/- 552.78`; best refreshed at 170k with `vec_normalize.pkl` saved alongside `best_model.zip`; latest rollout around `170.1k`, `ep_rew_mean=-190` | runtime clean; hard v2 is improving but still too incomplete for reward/confirmation decisions before 400k + eval20 |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:17:56`; Python uses 342 MiB | 230k eval reward `1579.10 +/- 625.76`, length `1882.80 +/- 1005.06`; best refreshed at 230k with aligned VecNormalize stats; rollout around `229.4k`, `ep_rew_mean=500` | runtime clean; continue toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:17:56`; Python uses 342 MiB | 260k eval reward `2116.46 +/- 372.46`, length `1043.40 +/- 713.27`; best refreshed at 260k with aligned VecNormalize stats; rollout around `260.5k`, `ep_rew_mean=1350` | runtime clean; strongest current medium confirmation trace, final status waits for 300k completion + eval20 |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Active commands still select 3/4-waypoint scenarios from `gym_ocean/config/waypoint_nav/`.
- GPU3 is now a clean future eval slot, but no eval job is ready yet.
- Error keyword scan for Traceback/OOM/NaN/Inf/Killed returned empty for all three active logs.
- `best_model.zip` and aligned `vec_normalize.pkl` exist for all three active runs; medium seed12/13 best checkpoints refreshed at `16:44`.
- Queue TSV remains unchanged because statuses are still `running`.

### 2026-07-05 16:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:24:33`; Python uses 342 MiB | 180k eval reward `918.99 +/- 820.93`, length `3140.10 +/- 1173.22`; latest rollout around `181.2k`, `ep_rew_mean=-72.6`; best remains 170k by reward | runtime clean; hard v2 continues improving but remains far from the 400k + eval20 decision gate |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Rl+` at `01:19:49`; Python uses 342 MiB | latest rollout around `237.5k`, `ep_rew_mean=593`; latest eval remains 230k reward `1579.10 +/- 625.76`; `best_model.zip` and `vec_normalize.pkl` refreshed at `16:47` | runtime clean; continue toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:19:49`; Python uses 342 MiB | 270k eval reward `2023.90 +/- 291.79`, length `801.70 +/- 266.32`; best remains 260k reward `2116.46 +/- 372.46`; latest rollout around `269.1k`, `ep_rew_mean=1470` | runtime clean; close to 300k completion, eval20 waits for training exit |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Active commands still select 3/4-waypoint scenarios from `gym_ocean/config/waypoint_nav/`.
- GPU3 remains clean and should be reserved for the first completed medium eval20 job.
- Error keyword scan for Traceback/OOM/NaN/Inf/Killed returned empty for all three active logs.
- Queue TSV remains unchanged because statuses are still `running`.

### 2026-07-05 16:49 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; no exit code; process `Rl+` at `01:26:34`; Python uses 342 MiB | latest visible rollout around `181.2k`, `ep_rew_mean=-72.6`; latest eval remains 180k reward `918.99 +/- 820.93`; best remains 170k by reward | runtime clean; continue hard v2 toward 400k before eval20 or any reward decision |
| `confirm_medium_s12` | running on OUC GPU 1; tmux exists; no exit code; process `Sl+` at `01:21:50`; Python uses 342 MiB | 240k eval reward `1721.54 +/- 685.65`, length `1654.70 +/- 953.17`; best refreshed at 240k with aligned VecNormalize stats; rollout around `244.5k`, `ep_rew_mean=696` | runtime clean; continue toward 300k + eval20 |
| `confirm_medium_s13` | running on OUC GPU 2; tmux exists; no exit code; process `Rl+` at `01:21:50`; Python uses 342 MiB | latest rollout around `276.7k`, `ep_rew_mean=1620`; latest eval remains 270k reward `2023.90 +/- 291.79`; best remains 260k reward `2116.46 +/- 372.46` | runtime clean; very close to 300k completion, eval20 waits for training exit |

Notes:

- No eval20 is submitted because all three active main-task jobs remain `running`.
- Active commands still select 3/4-waypoint scenarios from `gym_ocean/config/waypoint_nav/`.
- GPU3 remains clean and should be reserved for the first completed medium eval20 job.
- Error keyword scan for Traceback/OOM/NaN/Inf/Killed returned empty for all three active logs.
- Queue TSV remains unchanged because statuses are still `running`.

### 2026-07-05 16:56 +0800

Decision: `COMPLETED` for `confirm_medium_s13`; `CONTINUE` for remaining active jobs.

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_s13` | training remote run `go_20260705_152745_ouc-server_wpn_medium_confirm_s13_sac` completed with exit code 0 at `2026-07-05T16:54:48+08:00`; eval20 remote run `go_20260705_165542_ouc-server_eval_wpn_medium_confirm_s13_sac` completed with exit code 0 at `2026-07-05T16:56:56+08:00` on GPU 3 | scenario `waypoint_nav/trainability/medium` from `gym_ocean/config/waypoint_nav/trainability/medium.yaml`; config has `n_waypoints=3` / `target_legs=2`; final train eval at 300k reward `2320.01 +/- 182.52`, length `693.30 +/- 149.09`; eval20 success `19/20 = 0.95`, mean reward `2159.49`, mean length `611.15`; termination counts `success=19`, `attitude_exceeded=1`; failure episode 14 seed 55 | eval consistency pass for daily gate: `success_source=termination.success`, `vec_normalize_loaded=true`, `vec_normalize.pkl` loaded from matching output directory; 101 visualization files synced under `evaluations/media`; wait for seed12 eval20 before aggregating medium s11/s12/s13 |
| `confirm_medium_s12` | still running on OUC GPU 1 | scenario `waypoint_nav/trainability/medium` from config; waiting for 300k completion + eval20 | continue |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0 | scenario `waypoint_nav/trainability/hard_reward_reliability_v2` from config; waiting for 400k completion + eval20 | continue; no reward/environment decision before completed eval20 |

Notes:

- Active evidence-bearing jobs are selected with `--scenario waypoint_nav/...` from `gym_ocean/config/waypoint_nav/`.
- Two-waypoint configs remain diagnostic only because `WaypointNavEnv` uses `waypoints[0]` as spawn, leaving one target leg.
- Local result sync for `medium_sac_seed13_20260705_152749` completed; `evaluation.json`, `episodes.tsv`, and visual evidence are present locally.

### 2026-07-05 17:09 +0800

Decision: `COMPLETED` for `waypoint_nav/trainability/medium` three-seed confirmation; `CONTINUE` for hard v2 pilot.

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `confirm_medium_s12` | training remote run `go_20260705_152744_ouc-server_wpn_medium_confirm_s12_sac` completed with exit code 0 at `2026-07-05T17:05:08+08:00`; eval20 remote run `go_20260705_170532_ouc-server_eval_wpn_medium_confirm_s12_sac` completed with exit code 0 at `2026-07-05T17:06:56+08:00` on GPU 1 | scenario `waypoint_nav/trainability/medium` from `gym_ocean/config/waypoint_nav/trainability/medium.yaml`; config has `n_waypoints=3` / `target_legs=2`; final train eval at 300k reward `1976.91 +/- 284.15`, length `602.40 +/- 231.82`; eval20 success `18/20 = 0.90`, mean reward `2036.03`, mean length `890.85`; termination counts `success=18`, `max_steps_exceeded=1`, `attitude_exceeded=1` | eval consistency pass for daily/formal gate: `success_source=termination.success`, `vec_normalize_loaded=true`, visual media synced locally with 101 files |
| `medium_s11_s12_s13` | local aggregation completed with `algorithms/baseline/drl/aggregate_seeds.py` | output `algorithms/baseline/result/waypoint_nav/trainability/medium_seeds_summary_s11_s12_s13.json`; `n_seeds=3`; success rate `0.950 +/- 0.050`; mean reward `2140.25 +/- 96.07`; mean length `700.68 +/- 164.78`; all seeds included, no warnings | `COMPLETED`; this is a confirmed 3-waypoint SAC baseline for plain medium, though `medium_reward_fast_v1` remains the stronger no-FLS reward candidate |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0 | scenario `waypoint_nav/trainability/hard_reward_reliability_v2` from config; waiting for 400k completion + eval20 | continue; no reward/environment decision before completed eval20 |

Notes:

- Current evidence-bearing training remains selected by `--scenario waypoint_nav/...` from `gym_ocean/config/waypoint_nav/`.
- `medium` is not a two-waypoint task: its config sets `n_waypoints=3`, and `WaypointNavEnv` therefore has two target legs after the spawn point.
- Two-waypoint configs remain diagnostic only and were not promoted into the medium aggregate.

### 2026-07-05 17:11 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | running on OUC GPU 0; tmux exists; process `242925` active for `01:48:31`; GPU0 uses 365 MiB with low util at sampling time; no eval job active | command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` from `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v2.yaml`; config has `n_waypoints=4` / `target_legs=3`; latest log reached 230k/400k; 220k eval reward `1288.33 +/- 927.19` refreshed best with aligned `vec_normalize.pkl`; 230k eval reward `1280.36 +/- 1209.85`, length `2579.60 +/- 1742.06` | runtime clean; continue to full 400k, then run eval20 with plots before any seed12/13 confirmation or reward/environment change |

Notes:

- No reward edit is made from intermediate checkpoint evidence.
- OUC GPU 1/2/3 are free, but they are intentionally not filled with hard v2 confirmation seeds before seed11 has completed train + eval20 termination inspection.
- `medium` three-seed confirmation is complete; current active training is only the 4-waypoint hard FLS reward-reliability pilot.

### 2026-07-05 17:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; process `242925` active for `01:50:28`; GPU0 uses 365 MiB and sampled at 9% util; no eval job active | command still uses config scenario `waypoint_nav/trainability/hard_reward_reliability_v2`; latest log reached 240k/400k; 220k eval reward `1288.33 +/- 927.19` remains best with aligned `vec_normalize.pkl`; 230k eval reward `1280.36 +/- 1209.85`; 240k eval reward `1024.56 +/- 830.90`, length `2854.00 +/- 1572.37` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error scan hits; continue to full 400k before eval20, confirmation seeds, or reward/environment changes |

Notes:

- This is still a 4-waypoint hard FLS reward-reliability pilot selected from `gym_ocean/config/waypoint_nav/`.
- Intermediate reward remains volatile and cannot justify reward edits before completed train + eval20 termination evidence.

### 2026-07-05 17:17 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; process `242925` active for `01:54:30`; no eval job active | after a short wait, log still has no 250k eval point; latest rollout remains around `243.6k`, `ep_rew_mean=211`; latest completed eval remains 240k reward `1024.56 +/- 830.90`; current best remains 220k reward `1288.33 +/- 927.19` with aligned `vec_normalize.pkl` | runtime clean; keep waiting for 400k completion and post-train eval20 |

Notes:

- No new seed or reward edit is launched from this intermediate state.
- The next actionable gate is still completed training plus eval20 termination distribution.

### 2026-07-05 17:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; process `242925` active for `01:55:48`; no eval job active | 250k eval completed: reward `1013.89 +/- 851.50`, length `3541.60 +/- 941.84`; current best remains 220k reward `1288.33 +/- 927.19` with aligned `vec_normalize.pkl`; command remains `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` | runtime clean; continue to 400k before eval20, confirmation seeds, or reward/environment changes |

Notes:

- GPU1 is currently occupied by another process (~16 GiB), so even if an eval slot were needed now, GPU2/3 would be preferred; no eval is submitted because training is incomplete.
- 250k reward/length indicates long episodes remain common; termination evidence still requires post-training eval20.

### 2026-07-05 17:23 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; process `242925` active; no eval20 yet | direct process and run script inspection confirm command `python algorithms/baseline/drl/train.py --scenario waypoint_nav/trainability/hard_reward_reliability_v2 ...`; source config is `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v2.yaml`; config sets `task_config.n_waypoints: 4`, so this is spawn plus three target legs, not a two-waypoint diagnostic; latest visible training log reached 260k eval with reward `766.30 +/- 742.53`, length `3217.00 +/- 1566.03`; current best remains 220k reward `1288.33 +/- 927.19` with aligned `vec_normalize.pkl` | runtime clean; continue to 400k, then run eval20 with plots before launching seed12/13 or changing reward/environment |

Notes:

- `gym_ocean.config.list_configs()` currently lists 18 loadable `waypoint_nav/*` scenarios from `gym_ocean/config/waypoint_nav/`.
- Current training and evaluation entrypoints use `gym_ocean.make(scenario)`, which resolves scenario strings through `Config.from_yaml()` / `compose_config()`; environment difficulty is selected by `--scenario`, not by algorithm YAML or ad hoc remote command parameters.
- `n_waypoints=2` presets remain diagnostic only because `waypoints[0]` is the spawn point. The active evidence-bearing run is the 4-waypoint hard FLS reward-reliability preset.

### 2026-07-05 17:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; process `242925` is `Rl+`, CPU `100%`, elapsed `02:02:05`; no remote `exit_code` yet | `run.log` mtime `2026-07-05 17:22:29 +0800`; latest visible eval remains 260k/400k with reward `766.30 +/- 742.53`, length `3217.00 +/- 1566.03`; best checkpoint mtime `17:04`, current best remains 220k reward `1288.33 +/- 927.19` with aligned `vec_normalize.pkl`; `metrics.json` still reports status `running`; command still uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` from config | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- GPU sampling: GPU0 has the active run with low memory footprint; GPU1/GPU2 are occupied by other high-memory processes; GPU3 is idle. If eval20 is needed after completion and occupancy is unchanged, prefer GPU3.
- Current evidence is still intermediate training/eval signal, not a completed termination distribution. Do not modify reward from this checkpoint-only evidence.

### 2026-07-05 17:27 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; no remote `exit_code` yet; train process `242925` active | latest log reached 270k/400k eval with reward `1096.07 +/- 664.23`, length `2862.20 +/- 1738.97`; `metrics.json` still reports status `running`; no `evaluations/evaluation.json` or `episodes.tsv` yet because post-train eval20 has not been submitted; command remains `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- GPU sampling: GPU0 has the active run; GPU1/GPU2 are occupied by high-memory processes; GPU3 is idle and remains the preferred eval20 device if still free after training completes.
- The latest 270k eval is an intermediate checkpoint signal only. The decision gate remains completed train + eval20 termination distribution.

### 2026-07-05 17:28 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; remote status reports `exit=running`; no remote `exit_code`; train process `242925` active | latest visible rollout reached `272552/400000` timesteps with `ep_rew_mean=360`; latest completed eval remains 270k reward `1096.07 +/- 664.23`, length `2862.20 +/- 1738.97`; `metrics.json` still reports status `running`; `RUN_CONTEXT.scenario` is `waypoint_nav/trainability/hard_reward_reliability_v2`; no post-train `evaluations/evaluation.json` / `episodes.tsv` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- GPU3 remains idle and is the preferred eval20 target if still free after training exits cleanly.
- Intermediate reward is still volatile but not a STOP condition. Reward/environment changes wait for completed eval20 termination reasons.

### 2026-07-05 17:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; tmux exists; remote status reports `exit=running`; no remote `exit_code`; process `242925` is `Rl+`, CPU `100%`, elapsed `02:07:20` | latest visible rollout remains `272552/400000` timesteps with `ep_rew_mean=360`; latest completed eval remains 270k reward `1096.07 +/- 664.23`, length `2862.20 +/- 1738.97`; `run.log` mtime `2026-07-05 17:27:36 +0800`; `final_model.zip` and `vec_normalize_final.pkl` are not present yet; best `best_model.zip` and aligned `vec_normalize.pkl` are present | runtime clean; short log quiet period only, no STOP condition; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- OUC GPUs 1/2/3 are currently idle, so post-training eval20 can use GPU3 unless occupancy changes.
- No eval20 or visual evidence is submitted until the training run exits cleanly and final artifacts are written.

### 2026-07-05 17:32 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; no remote `exit_code`; process `242925` is `Rl+`, CPU `100%`, elapsed `02:09:05` | latest visible rollout remains `272552/400000`; latest eval remains 270k reward `1096.07 +/- 664.23`, length `2862.20 +/- 1738.97`; `run.log` mtime `2026-07-05 17:27:36 +0800`; `metrics.json` status is still `running`; `final_model.zip` / `vec_normalize_final.pkl` are not present; no post-train `evaluations/evaluation.json` / `episodes.tsv` yet | runtime clean; log quiet period is still short while process is CPU-active; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- GPU3 is still the preferred eval20 target if free when training exits.
- The absence of final artifacts proves the eval gate has not opened yet; no evaluation or visual evidence is submitted in this interval.

### 2026-07-05 17:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; no remote `exit_code`; train process `242925` active | latest log reached 280k/400k eval with reward `782.31 +/- 1038.72`, length `3994.20 +/- 17.40`; latest rollout reached `280864/400000`, `ep_rew_mean=351`; `metrics.json` status remains `running`; `final_model.zip` / `vec_normalize_final.pkl` are not present; no post-train `evaluations/evaluation.json` / `episodes.tsv` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- The 280k eval length is essentially at `max_steps=4000`, so timeout risk is visible, but this is still checkpoint evidence. Reward/environment changes require completed training plus eval20 termination distribution.
- GPU3 remains a good eval20 target if free when the training exits cleanly.

### 2026-07-05 17:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; no remote `exit_code`; process `242925` is `Rl+`, CPU `100%`, elapsed `02:12:16` | latest visible eval remains 280k/400k: reward `782.31 +/- 1038.72`, length `3994.20 +/- 17.40`; latest visible rollout remains `280864/400000`; `run.log` mtime `2026-07-05 17:32:35 +0800`; `metrics.json` status remains `running`; no `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, or `episodes.tsv` yet | runtime clean; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- Runtime is active, not stale; the eval gate remains closed because final artifacts and remote `exit_code` are absent.
- All OUC GPUs except GPU0 are currently effectively idle, so eval20 can use GPU3 after clean exit if that remains true.

### 2026-07-05 17:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; no remote `exit_code`; train process `242925` active | latest log reached 290k/400k eval with reward `1478.20 +/- 1301.21`, length `2701.80 +/- 1604.32`; this refreshed `best_model.zip` and aligned `vec_normalize.pkl` at `2026-07-05 17:36:45 +0800`; `metrics.json` status remains `running`; no `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, or `episodes.tsv` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- 290k is the strongest checkpoint so far, but this is still training-time eval rather than the required post-train eval20 termination distribution.
- GPU3 is free at sampling time; keep it reserved mentally for eval20 after clean exit.

### 2026-07-05 17:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; no remote `exit_code`; process `242925` is `Rl+`, CPU `100%`, elapsed `02:15:24` | latest visible eval remains 290k/400k reward `1478.20 +/- 1301.21`, length `2701.80 +/- 1604.32`; `run.log` mtime `2026-07-05 17:36:45 +0800`; best `best_model.zip` and aligned `vec_normalize.pkl` were refreshed at the same timestamp; `final_model.zip` / `vec_normalize_final.pkl` are still absent; no post-train `evaluation.json` / `episodes.tsv` yet | runtime clean; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- Runtime remains active; no STOP or INSPECT condition.
- GPU3 is still free enough for eval20 after clean exit, while GPU1/GPU2 are occupied by other high-memory processes.

### 2026-07-05 17:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | only active OUC train/eval process; PID `242925` is `Rl+`, CPU `100%`, elapsed `02:21:17`, GPU0 uses 365 MiB; no remote `exit_code` yet | process command and run snapshots confirm `--scenario waypoint_nav/trainability/hard_reward_reliability_v2`; source config is `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v2.yaml`; run-level `config/env_preset.yaml` records `n_waypoints=4`, `enable_fls=true`, `max_steps=4000`; latest log reached 300k/400k eval reward `1556.34 +/- 1011.94`, length `2715.30 +/- 1579.71`, refreshing best | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` are still absent, so continue to 400k before eval20, seed12/13, or reward/environment changes |

Notes:

- User correctly flagged two-waypoint presets as too simple: current active run is not one of them. It is selected from the config directory with `n_waypoints=4`, which means spawn plus three target legs in the current `WaypointNavEnv` semantics.
- Queue rows for `n_waypoints=2` remain diagnostic/skipped/stopped only; they must not be promoted as main waypoint_nav evidence.

### 2026-07-05 17:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; PID `242925` is `Rl+`, CPU `100%`, elapsed `02:23:24`; no remote `exit_code`; no other OUC train/eval process active | command remains `--scenario waypoint_nav/trainability/hard_reward_reliability_v2`; latest log reached 310k/400k eval reward `552.04 +/- 697.64`, length `3610.40 +/- 1168.80`; 300k remains the best checkpoint so far with reward `1556.34 +/- 1011.94`; `RUN_CONTEXT.status` is still `running`; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` are absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; eval20 gate remains closed, so keep training to 400k before confirmation seeds or reward/environment edits |

Notes:

- GPU3 is free at sampling time and remains the preferred target for eval20 after a clean training exit.
- The 310k drop and long episode length show timeout risk, but this is still training-time evidence only; termination distribution must come from the completed eval20 `episodes.tsv`.

### 2026-07-05 17:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; PID `242925` is `Rl+`, CPU `100%`, elapsed `02:25:08`; `.remote_runs/.../exit_code` is absent; GPU0 uses 365 MiB; no other train/eval process is active | latest rollout reached `312864/400000`; latest eval remains 310k reward `552.04 +/- 697.64`, length `3610.40 +/- 1168.80`; 300k remains best so far with reward `1556.34 +/- 1011.94`; `final_model.zip`, `vec_normalize_final.pkl`, `checkpoints/sac_checkpoint_400000_steps.zip`, `evaluations/evaluation.json`, and `episodes.tsv` are absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k and keep eval20 gated on clean exit plus final artifacts |

Notes:

- This run is still selected through `--scenario waypoint_nav/trainability/hard_reward_reliability_v2`; run snapshots point back to `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v2.yaml`.
- No reward/environment edit is justified yet; the next decision point is completed training plus eval20 termination distribution.

### 2026-07-05 17:49 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; PID `242925` is `Rl+`, CPU `100%`, elapsed `02:26:28`; no `exit_code`; GPU0 uses 365 MiB; GPUs 1-3 are free at sampling time | latest visible rollout remains `312864/400000`; latest eval remains 310k reward `552.04 +/- 697.64`, length `3610.40 +/- 1168.80`; `run.log` mtime is `2026-07-05 17:46:30 +0800`; final/eval20 artifacts are still absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; short log quiet period while CPU-active is not a STOP condition |

Notes:

- Keep waiting for 400k completion. Eval20 will use GPU3 if still free after clean exit.
- No new two-waypoint jobs are active; current evidence-bearing work remains the 4-waypoint hard FLS config.

### 2026-07-05 17:51 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is `Rl+`, CPU `100%`, elapsed `02:28:08`; GPU0 uses 365 MiB | log refreshed to 320k/400k eval reward `1144.21 +/- 1746.28`, length `3433.60 +/- 1135.06`; 300k remains current best by training eval; `final_model.zip`, `vec_normalize_final.pkl`, `checkpoints/sac_checkpoint_350000_steps.zip`, `checkpoints/sac_checkpoint_400000_steps.zip`, `evaluations/evaluation.json`, and `episodes.tsv` are absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue training and keep eval20 gated on clean exit plus final artifacts |

Notes:

- The 320k point proves the previous short log quiet period was normal training/eval latency rather than a stall.
- Episode length remains high, so timeout risk is still visible, but reward/environment decisions remain gated on post-train eval20 termination distribution.

### 2026-07-05 17:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` CPU `100%`, elapsed `02:29:41`; GPU0 uses 365 MiB | latest rollout reached `328864/400000`; latest eval remains 320k reward `1144.21 +/- 1746.28`, length `3433.60 +/- 1135.06`; 300k remains current best by training eval; `final_model.zip`, `vec_normalize_final.pkl`, `checkpoints/sac_checkpoint_350000_steps.zip`, `checkpoints/sac_checkpoint_400000_steps.zip`, `evaluations/evaluation.json`, and `episodes.tsv` are absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue toward 400k and keep eval20 gated on clean exit plus final artifacts |

Notes:

- The run is advancing normally, so no STOP/INSPECT condition is present.
- The next expected milestone is the 350k checkpoint or eval point; final eval20 remains deferred.

### 2026-07-05 17:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is CPU-active at `100%`, elapsed `02:31:14`; GPU0 uses 365 MiB | latest visible rollout remains `328864/400000`; latest eval remains 320k reward `1144.21 +/- 1746.28`, length `3433.60 +/- 1135.06`; `run.log` mtime is `2026-07-05 17:52:28 +0800`; `final_model.zip`, `vec_normalize_final.pkl`, `checkpoints/sac_checkpoint_350000_steps.zip`, `checkpoints/sac_checkpoint_400000_steps.zip`, `evaluations/evaluation.json`, and `episodes.tsv` remain absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; short log quiet period while process is CPU-active is not a STOP condition |

Notes:

- Continue waiting for the next checkpoint/eval point; do not submit eval20 before clean exit and final artifacts.
- GPU3 is free at sampling time and should remain the preferred eval20 target if still available after training completes.

### 2026-07-05 17:55 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is CPU-active at `100%`, elapsed `02:32:46`; GPU0 uses 365 MiB | log reached 330k/400k eval reward `1893.84 +/- 1564.58`, length `2948.00 +/- 1420.31`, refreshing `best_model.zip` and aligned `vec_normalize.pkl`; `final_model.zip`, `vec_normalize_final.pkl`, `checkpoints/sac_checkpoint_350000_steps.zip`, `checkpoints/sac_checkpoint_400000_steps.zip`, `evaluations/evaluation.json`, and `episodes.tsv` remain absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue toward 400k before eval20 or reward/environment decisions |

Notes:

- 330k is the strongest training-time eval so far, but it is not a replacement for post-train eval20.
- The high standard deviation and long mean length still require termination-distribution inspection after eval20.

### 2026-07-05 17:57 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` remains CPU-active at `100%`, elapsed `02:34:16`; GPU0 uses 365 MiB | latest visible eval remains 330k reward `1893.84 +/- 1564.58`, length `2948.00 +/- 1420.31`; `run.log` mtime remains `2026-07-05 17:54:39 +0800`; `final_model.zip`, `vec_normalize_final.pkl`, `checkpoints/sac_checkpoint_350000_steps.zip`, `checkpoints/sac_checkpoint_400000_steps.zip`, `evaluations/evaluation.json`, and `episodes.tsv` remain absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; short quiet interval after 330k while CPU-active is not a STOP condition |

Notes:

- Eval20 gate is still closed because there is no clean exit and no final artifacts.
- Continue monitoring toward the next checkpoint/eval point; do not change reward or launch confirmation seeds from training-time evidence alone.

### 2026-07-05 18:03 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is CPU-active at `100%`, elapsed `02:40:28`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | log reached 340k/400k eval reward `1296.19 +/- 642.14`, length `3535.30 +/- 1041.39`; latest visible rollout reached `340431/400000`; best remains 330k reward `1893.84 +/- 1564.58` with aligned `best_model.zip` and `vec_normalize.pkl`; `final_model.zip`, `vec_normalize_final.pkl`, post-train `evaluation.json`, and `episodes.tsv` remain absent | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- This remains the 4-waypoint / 3 target-leg config-driven run: `--scenario waypoint_nav/trainability/hard_reward_reliability_v2` points to `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v2.yaml`.
- The high episode length keeps timeout risk on the watchlist, but reward/environment changes remain gated on completed training plus eval20 termination evidence.

### 2026-07-05 18:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` remains CPU-active at `100%`, elapsed `02:43:23`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | log reached 350k/400k eval reward `1337.65 +/- 869.42`, length `3675.10 +/- 798.71`; latest visible rollout reached `351323/400000`; `checkpoints/sac_checkpoint_350000_steps.zip` is present; best remains 330k reward `1893.84 +/- 1564.58` with aligned `best_model.zip` and `vec_normalize.pkl`; no final model or post-train eval evidence yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- The 350k episode length is still close to the 4000-step cap, so timeout behavior remains the main hypothesis to inspect after eval20.
- GPU3 remains the preferred eval20 target if it is still free at clean exit.

### 2026-07-05 18:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is CPU-active at `100%`, elapsed `02:46:15`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | log reached 360k/400k eval reward `1171.45 +/- 622.14`, length `3722.70 +/- 647.79`; best remains 330k reward `1893.84 +/- 1564.58`; no final model or post-train eval evidence yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- Training-time eval remains reward-positive but episode length is near the 4000-step cap; eval20 must inspect `max_steps_exceeded` vs `success` vs `attitude_exceeded`.
- No STOP condition is present: process, tmux, log progression, and GPU state are all coherent.

### 2026-07-05 18:16 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` remains CPU-active at `100%`, elapsed `02:52:54`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | log reached 370k/400k eval reward `2066.82 +/- 1707.47`, length `3046.60 +/- 1464.01`; `best_model.zip` and aligned `vec_normalize.pkl` refreshed at `18:13`; no final model or post-train eval evidence yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- 370k is the strongest training-time eval so far, but variance remains large; it is only a candidate checkpoint, not success evidence.
- Keep GPU3 reserved as the preferred eval20 target if it remains free after clean exit.

### 2026-07-05 18:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is CPU-active at `100%`, elapsed `02:56:37`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | log reached 380k/400k eval reward `2453.44 +/- 1846.68`, length `2356.70 +/- 1330.99`; `best_model.zip` and aligned `vec_normalize.pkl` refreshed at `18:17`; latest visible rollout reached `380203/400000`; no final model or post-train eval evidence yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to 400k before eval20, seed12/13 confirmation, or reward/environment edits |

Notes:

- 380k is the strongest training-time eval and the first recent point with materially shorter mean length, but the variance is still large.
- Treat it as a promising checkpoint only; success/termination evidence still comes from post-train eval20.

### 2026-07-05 18:23 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | still running on OUC GPU 0; remote status reports `exit=running`; tmux session exists; PID `242925` is CPU-active at `100%`, elapsed `03:00:22`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | log reached 390k/400k eval reward `1598.45 +/- 1398.89`, length `2829.40 +/- 1233.59`; latest visible rollout reached `394764/400000`; best remains 380k reward `2453.44 +/- 1846.68` with aligned `best_model.zip` and `vec_normalize.pkl`; no final model or post-train eval evidence yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to clean exit, then submit eval20 before any seed12/13 confirmation or reward/environment edits |

Notes:

- Training is within the final ~5k steps; next decision point should be completion rather than another tuning action.
- Eval20 should target GPU3 if still free, using the paired best checkpoint/statistics.

### 2026-07-05 18:28 +0800

Decision: `COMPLETED` (training), eval20 pending

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v2_s11` | training remote run `go_20260705_152300_ouc-server_wpn_hard_reward_reliability_v2_s11_sac` completed with `exit=0` at `2026-07-05T18:26:12+08:00`; tmux session is gone; no matching train process remains; GPUs 0-3 are free | final train eval at 400k reward `716.76 +/- 1171.77`, length `3723.90 +/- 602.25`; best training-time checkpoint remains 380k reward `2453.44 +/- 1846.68`, length `2356.70 +/- 1330.99`; `best_model.zip` + `vec_normalize.pkl` and `final_model.zip` + `vec_normalize_final.pkl` are present; no post-train `evaluation.json` or `episodes.tsv` yet | training completed cleanly; proceed to eval20 on the paired best checkpoint/statistics before seed12/13 confirmation or reward/environment edits |

Notes:

- Queue row moved to `training_completed_eval_pending`.
- Next action: submit eval20 with `--save-plots` on OUC GPU3, then inspect success source, termination distribution, VecNormalize loading, and visual media.

### 2026-07-05 18:29 +0800

Decision: `CONTINUE` (eval20 running)

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `eval_hard_reward_reliability_v2_s11` | submitted to OUC GPU3 as remote run `go_20260705_182930_ouc-server_eval_wpn_hard_reward_reliability_v2_s11_sac` | command uses `best_model.zip` from `hard_reward_reliability_v2_sac_seed11_20260705_152304`, scenario `waypoint_nav/trainability/hard_reward_reliability_v2`, seed `41`, `20` episodes, `--save-plots`, and media dir under the same result run | wait for `evaluation.json`, `episodes.tsv`, VecNormalize load record, termination distribution, and media files before pass/fail or confirmation decisions |

Notes:

- Queue row moved to `eval_running`.
- No code sync was performed for this eval; it runs the already aligned remote Git worktree.

### 2026-07-05 18:42 +0800

Decision: `INSPECT` -> reward iteration prepared

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `eval_hard_reward_reliability_v2_s11` | eval20 remote run `go_20260705_182930_ouc-server_eval_wpn_hard_reward_reliability_v2_s11_sac` completed with `exit=0` at `2026-07-05T18:35:12+08:00` | scenario `waypoint_nav/trainability/hard_reward_reliability_v2`, `best_model.zip`, seed `41`, 20 episodes; success `2/20 = 0.10`; mean reward `1349.01 +/- 1692.66`; mean length `3662.95`; termination counts `max_steps_exceeded=17`, `success=2`, `attitude_exceeded=1`; `success_source=termination.success`; `vec_normalize_loaded=true`; 101 media PNG files synced locally | runtime/eval consistency pass, but pilot fails success gate; failure type is `rl_evaluation` + reward/trainability: high reward partial-completion episodes do not reliably complete all waypoints |
| `pilot_hard_reward_reliability_v3_s11` | local preset created and random rollout validation completed | new scenario `waypoint_nav/trainability/hard_reward_reliability_v3`; same hard task semantics as v2 (`n_waypoints=4`, FLS, rough current, complex terrain, sparse moving obstacles, threshold 7m, max_steps 4000); only reward weights/configs changed; random rollout 20 episodes passed with reward components normal and no NaN/crash | ready for Git-only remote launch after the v3 preset is committed and pushed; do not scp/rsync code to remote |

Notes:

- v2 failed because partial waypoint/dense reward remained profitable: many failed episodes reached 1-2 waypoints and still earned positive reward, while `r_success=0`.
- v3 reduces dense and partial waypoint reward, increases time cost, and makes full-chain success dominate without changing success/termination/evaluator truth.
- Queue rows updated: v2 -> `eval_completed_pilot_fail`; v3 -> `validated_ready_for_git_sync`.

### 2026-07-05 18:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | submitted to OUC GPU0 as `go_20260705_184822_ouc-server_wpn_hard_reward_reliability_v3_s11_sac`; remote worktree synced through Git/Gitee to commit `aba789c`; tmux session exists; GPU0 uses 365 MiB | command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`, SAC, seed `11`, 400k steps, warm-start from `hard_reward_reliability_v2_sac_seed11_20260705_152304/best_model.zip`, lr `0.00005`, env validation id `2026-07-05_hard_reward_reliability_v3_validation_pass`; output dir is `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v3_sac_seed11_20260705_184826` | startup healthy: scenario loads, VecNormalize is enabled with eval reward normalization disabled, pretrained 45-dim FLS SAC model loaded; wait for first 10k eval before judging learning signal |

Notes:

- This run obeys Git-only remote discipline; no scp/rsync code was used.
- Queue row moved to `running`.

### 2026-07-05 18:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active; GPU0 uses 365 MiB | first train eval at 10k: reward `-457.40 +/- 502.36`, length `1551.80 +/- 1477.42`; best checkpoint and aligned `vec_normalize.pkl` saved; latest visible rollout reached `15085/400000` with `ep_rew_mean=-587` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; negative early reward is expected after v3 made incomplete episodes costly, so continue |

Notes:

- Compared with v2's high positive partial-completion reward, v3 is now penalizing early incomplete behavior; this is directionally correct but not evidence of trainability yet.
- Continue to later eval points before any reward or curriculum decision.

### 2026-07-05 18:58 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `101%`, elapsed `00:10:05`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | train evals so far: 10k reward `-457.40 +/- 502.36`, length `1551.80 +/- 1477.42`; 20k reward `-568.55 +/- 857.99`, length `1328.30 +/- 1632.71`; 30k reward `-113.97 +/- 207.00`, length `449.70 +/- 761.48`; best checkpoint refreshed at 30k with aligned `vec_normalize.pkl`; latest visible rollout reached `28984/400000` before the 30k eval block | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; early v3 reward remains negative but the 30k jump and shorter eval length are enough to keep running |

Notes:

- Current command is still `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`, which resolves to the four-waypoint hard preset under `gym_ocean/config/waypoint_nav/`.
- No reward/config decision is allowed before completed training plus eval20 `episodes.tsv` termination distribution.

### 2026-07-05 19:02 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `101%`, elapsed `00:13:46` | 40k train eval reward `-268.20 +/- 538.71`, length `1371.00 +/- 1732.14`; this did not refresh the 30k best; latest visible rollout reached `42064/400000` with `ep_rew_mean=-499` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; 40k regressed from 30k but not enough for STOP on this hard FLS pilot |

Notes:

- Keep v3 running to full 400k; the decision gate remains post-training eval20 with success source, VecNormalize load status, and termination distribution.

### 2026-07-05 19:05 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:17:31` | 50k train eval reward `-163.17 +/- 292.53`, length `1380.20 +/- 1303.61`; it recovered from 40k but did not exceed the 30k best; latest visible rollout before eval reached `48300/400000` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue the full-budget hard pilot |

Notes:

- Current signal remains inconclusive: v3 prevents high positive partial-completion reward, but completion reliability cannot be judged without eval20 termination distribution.

### 2026-07-05 19:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:20:56` | 60k train eval reward `-323.63 +/- 335.54`, length `1638.30 +/- 1077.69`; latest visible rollout reached `60984/400000`; best remains the 30k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue because there is no runtime failure and hard-task early eval is still volatile |

Notes:

- The v3 pilot remains below a pass-like training signal so far, but reward/environment changes remain deferred until completed training plus eval20 evidence.

### 2026-07-05 19:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:25:27` | 70k train eval reward `-753.90 +/- 524.77`, length `2856.30 +/- 1334.27`; best remains the 30k checkpoint; no final model yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; quality signal is weak, but no STOP condition is met |

Notes:

- 70k is the weakest v3 eval so far and suggests many long/failed hard-task episodes, but reward/config changes remain deferred until completed training plus eval20 termination reasons.

### 2026-07-05 19:16 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:28:25` | latest visible rollout after the 70k eval reached `75906/400000`; no 80k eval has been emitted yet, likely because the current hard-task episode segment is long | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point rather than changing reward mid-run |

Notes:

- Queue remains `running` with latest completed train eval at 70k.

### 2026-07-05 19:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:29:31`; GPU0 uses 365 MiB | 80k train eval reward `-209.42 +/- 505.73`, length `1948.30 +/- 1390.40`; latest visible rollout reached `83293/400000`; best remains the 30k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full budget because the run is healthy and eval20 remains the decision gate |

Notes:

- 80k recovered from the weak 70k point but is still not pass-like. Do not change reward until the completed run has eval20 termination evidence.

### 2026-07-05 19:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:33:10` | 90k train eval reward `-666.43 +/- 665.99`, length `2973.40 +/- 1571.00`; best remains the 30k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; quality signal is weak but no runtime STOP condition is met |

Notes:

- The v3 curve is not improving through 90k, but this remains a full-budget hard pilot; reward/config changes stay deferred until completed training plus eval20 termination distribution.

### 2026-07-05 19:24 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:36:17` | latest visible rollout after the 90k eval reached `93806/400000`; no 100k eval has been emitted yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue remains `running` with latest completed train eval at 90k.

### 2026-07-05 19:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:37:46`; 100k checkpoint written | 100k train eval reward `-794.65 +/- 349.98`, length `3471.80 +/- 1010.73`; best remains the 30k checkpoint; no final model yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; learning signal is clearly weak but the run remains technically healthy |

Notes:

- 100k is timeout-like: long eval length and strongly negative reward. Continue only because the preset is a full-budget hard pilot and reward/config changes require completed training plus eval20 `episodes.tsv`.

### 2026-07-05 19:29 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:41:03` | latest visible rollout after the 100k eval reached `106227/400000`; no 110k eval has been emitted yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue remains `running` with latest completed train eval at 100k.

### 2026-07-05 19:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:45:35`; GPU0 uses 365 MiB and GPUs 1-3 are free at sampling time | 110k train eval reward `-1991.43 +/- 4410.97`, length `2722.70 +/- 1504.82`; latest visible rollout reached `117263/400000`; best remains the 30k checkpoint and no final model exists yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; quality signal is poor but eval20 gate remains closed, so keep the full-budget hard pilot running |

Notes:

- This run remains config-driven through `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`, which resolves to the 4-waypoint hard FLS preset under `gym_ocean/config/waypoint_nav/`.
- Do not change reward from this intermediate checkpoint. Reward/curriculum decisions require completed training plus eval20 `episodes.tsv` termination reasons.

### 2026-07-05 19:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:47:41`; GPU0 uses 365 MiB and sampled at 8% util | 120k train eval reward `-851.40 +/- 570.02`, length `3711.00 +/- 867.00`; latest visible rollout reached `121576/400000`; best remains the 30k checkpoint and no final model exists yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 120k is still timeout-like with long eval length. Keep the hard pilot running, then use eval20 success, termination reasons, VecNormalize loading, and visual evidence for the next reward/curriculum decision.

### 2026-07-05 19:38 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:49:52`; GPU0 uses 365 MiB | latest visible rollout remains after the 120k eval at `121576/400000`; no 130k eval has been emitted yet; no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue remains `running` with latest completed train eval at 120k. No eval20 or reward/curriculum change until the 400k training run finishes.

### 2026-07-05 19:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:52:28`; GPU0 uses 365 MiB and sampled at 9% util | 130k train eval reward `-683.95 +/- 512.03`, length `3572.50 +/- 1043.72`; best remains the 30k checkpoint; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- The 130k point is slightly less negative than 120k, but the long length remains timeout-like. Do not change reward or curriculum until completed training plus eval20 termination evidence.

### 2026-07-05 19:42 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:54:24`; GPU0 uses 365 MiB and sampled at 8% util | latest visible rollout after the 130k eval reached `136151/400000`; no 140k eval has been emitted yet; no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue remains `running` with latest completed train eval at 130k. Full eval20 stays closed until the 400k training run finishes.

### 2026-07-05 19:44 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:56:00`; GPU0 uses 365 MiB | latest completed train eval remains 130k; latest visible rollout remains `136151/400000`; no 140k eval has been emitted yet; no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- No new decision gate opened in this sample. Continue monitoring; do not submit eval20 or change reward until training completes.

### 2026-07-05 19:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:57:33`; GPU0 uses 365 MiB and sampled at 7% util | 140k train eval reward `-443.22 +/- 644.81`, length `2871.10 +/- 1467.34`; best remains the 30k checkpoint; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 140k is less negative than 130k and episode length shortened, but still not pass-like for hard FLS. Keep running; completed training plus eval20 termination reasons remain the decision gate for reward/curriculum changes.

### 2026-07-05 19:48 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `00:59:21`; GPU0 uses 365 MiB; GPU1 is busy with another job at sampling time | latest completed train eval remains 140k; no 150k eval has been emitted yet; no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue remains `running` with latest completed train eval at 140k. No eval20 or reward/curriculum change until the 400k training run finishes.

### 2026-07-05 19:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:01:15`; GPU0 uses 365 MiB; other GPUs have unrelated load at sampling time | 150k train eval reward `-423.38 +/- 622.46`, length `2625.20 +/- 1250.78`; 150k checkpoint written; best remains the 30k checkpoint; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 150k continues the mild recovery from 130k/140k, but still does not prove hard-task success. Keep the full-budget pilot running; reward/curriculum changes require completed training plus eval20 termination evidence.

### 2026-07-05 19:52 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:03:42`; GPU0 uses 365 MiB; GPU1 has unrelated load at sampling time | latest visible rollout after the 150k eval reached `151570/400000`; no 160k eval has been emitted yet; no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue remains `running` with latest completed train eval at 150k. Eval20 stays closed until the 400k training run finishes.

### 2026-07-05 19:54 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:05:24`; GPU0 uses 365 MiB | latest completed train eval remains 150k; latest visible rollout remains `151570/400000`; no 160k eval has been emitted yet; no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- No new decision gate opened in this sample. Continue monitoring the full-budget run.

### 2026-07-05 19:55 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:07:05`; GPU0 uses 365 MiB; other GPU memory allocations are unrelated load at sampling time | 160k train eval reward `-292.87 +/- 563.74`, length `2268.50 +/- 1750.10`; latest visible rollout reached `162445/400000`; best remains the 30k checkpoint; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 160k continues the recovery trend with shorter mean episode length, but it is still an intermediate training eval. Do not change reward or curriculum until completed training plus eval20 termination evidence.

### 2026-07-05 20:00 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; process `861539` is CPU-active at about `100%`, elapsed `01:11:39`; GPU0 uses 365 MiB and sampled at 8% util | command is still `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`; remote config snapshot resolves to `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v3.yaml` with `n_waypoints=4`, FLS enabled, `max_steps=4000`; 170k train eval reward `-513.82 +/- 598.86`, length `2783.80 +/- 1270.28`; latest visible rollout reached `173687/400000`; best remains the 30k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- The active hard pilot is config-driven and is not a two-waypoint diagnostic run. Two-waypoint presets remain diagnostic only; this run uses the four-waypoint hard FLS preset from `gym_ocean/config/waypoint_nav/`.
- 170k regressed from 160k, but no STOP condition is met. Reward/curriculum changes stay closed until completed training plus eval20 termination evidence.

### 2026-07-05 20:02 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:14:08`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 170k reward `-513.82 +/- 598.86`, length `2783.80 +/- 1270.28`; latest visible rollout remains `173687/400000`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the next eval point |

Notes:

- Queue stays at `running` with latest train eval `170k_reward_-513.82_len_2783.80`.
- No eval20 submission yet because training has not reached the planned 400k completion and final artifacts are absent.

### 2026-07-05 20:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:15:44`; GPU0 uses 365 MiB and sampled at 9% util | 180k train eval reward `-550.45 +/- 613.54`, length `2706.40 +/- 1711.35`; latest visible rollout reached `182089/400000`; best remains the 30k checkpoint; only `best_model.zip` and aligned `vec_normalize.pkl` are present, with no final artifacts yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 180k is still weak and below the 160k recovery point, but runtime is healthy and no STOP condition is met.
- Do not modify reward or submit eval20 until completed training plus evaluation termination evidence are available.

### 2026-07-05 20:06 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:17:29`; GPU0 uses 365 MiB and sampled at 1% util; GPUs 1/2 have unrelated heavy load | latest completed train eval remains 180k reward `-550.45 +/- 613.54`, length `2706.40 +/- 1711.35`; latest visible rollout advanced to `187102/400000`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 190k eval point |

Notes:

- Queue row remains unchanged because no new completed eval point appeared after 180k.
- Eval20 and reward/curriculum changes stay closed until the planned 400k training run finishes.

### 2026-07-05 20:07 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:19:05`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 180k; latest log still has visible rollout `187102/400000`; no 190k eval has been emitted; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 190k eval point |

Notes:

- `.remote_runs` still reports the v3 run as `exit=running`; no eval20 submission should be made yet.
- Queue row remains at `latest_train_eval=180k_reward_-550.45_len_2706.40`.

### 2026-07-05 20:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:20:54`; GPU0 uses 365 MiB and sampled at 8% util | 190k train eval reward `-663.24 +/- 605.80`, length `3584.30 +/- 1103.80`; this is worse than 180k and timeout-like, but it is still an intermediate train eval; only `best_model.zip` and aligned `vec_normalize.pkl` exist, with no final artifacts yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- The 190k point strengthens the suspicion that v3 may not solve hard FLS, but reward/curriculum changes remain gated on completed training plus eval20 termination evidence.
- Queue updated to `latest_train_eval=190k_reward_-663.24_len_3584.30`.

### 2026-07-05 20:12 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:23:31`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 190k reward `-663.24 +/- 605.80`, length `3584.30 +/- 1103.80`; no 200k eval has been emitted; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no `final_model.zip` or `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 200k eval point |

Notes:

- `.remote_runs` still reports the v3 run as `exit=running`; no eval20 submission yet.
- Queue row remains at `latest_train_eval=190k_reward_-663.24_len_3584.30`.

### 2026-07-05 20:14 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:25:26`; GPU0 uses 365 MiB and sampled at 9% util; other GPUs have unrelated load | 200k train eval reward `-918.04 +/- 884.02`, length `3087.30 +/- 1290.44`; latest visible rollout reached `201753/400000`; best remains the 30k checkpoint; only `best_model.zip` and aligned `vec_normalize.pkl` exist, with no final artifacts yet | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- The 200k point is weak and does not look like hard-task progress, but it is still an intermediate train eval. Do not modify reward until completed training plus eval20 termination evidence.
- Queue updated to `latest_train_eval=200k_reward_-918.04_len_3087.30`.

### 2026-07-05 20:16 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:27:33`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 200k reward `-918.04 +/- 884.02`, length `3087.30 +/- 1290.44`; latest visible rollout remains `201753/400000`; no 210k eval has been emitted; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 210k eval point |

Notes:

- `.remote_runs` still reports the v3 run as `exit=running`; no eval20 submission yet.
- Queue row remains at `latest_train_eval=200k_reward_-918.04_len_3087.30`.

### 2026-07-05 20:18 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:29:41`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 200k reward `-918.04 +/- 884.02`, length `3087.30 +/- 1290.44`; latest visible rollout remains `201753/400000`; no 210k eval has been emitted; output still lacks `final_model.zip` and `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 210k eval point |

Notes:

- `.remote_runs` still reports the v3 run as `exit=running`; no eval20 submission yet.
- Queue row remains at `latest_train_eval=200k_reward_-918.04_len_3087.30`.

### 2026-07-05 20:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:31:29`; GPU0 uses 365 MiB and sampled at 10% util | 210k train eval reward `-677.58 +/- 524.79`, length `3679.50 +/- 961.50`; this remains timeout-like; best remains the 30k checkpoint; output still lacks `final_model.zip` and `vec_normalize_final.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 210k is less negative than 200k but mean length is worse and still near the 4000-step horizon; this does not open a reward-edit gate.
- Queue updated to `latest_train_eval=210k_reward_-677.58_len_3679.50`.

### 2026-07-05 20:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:38:15`; GPU0 uses 365 MiB and sampled at 1% util | actual command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`; 220k train eval reward `-2117.54 +/- 4414.79`, length `3240.90 +/- 1022.97`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- Config audit pass: the active run is selected from `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v3.yaml`, which is `n_waypoints=4`, `enable_fls=true`, rough current, complex terrain and sparse moving obstacles.
- 220k is a weak, timeout-like intermediate point. Do not edit reward or curriculum until completed training plus eval20 `episodes.tsv` termination evidence are available.
- Queue updated to `latest_train_eval=220k_reward_-2117.54_len_3240.90`.

### 2026-07-05 20:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:41:04`; GPU0 uses 365 MiB and sampled at 9% util | actual process command still uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`; 230k train eval reward `-734.20 +/- 488.36`, length `3705.40 +/- 883.80`; latest visible rollout reached `230568/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 230k is less negative than 220k but mean episode length is still near the 4000-step horizon, so the trainability signal remains weak and timeout-like.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20, seed12/13 confirmation and reward/curriculum edits remain closed.
- Queue updated to `latest_train_eval=230k_reward_-734.20_len_3705.40`.

### 2026-07-05 20:33 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` remains CPU-active at about `100%`, elapsed `01:43:19`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 230k reward `-734.20 +/- 488.36`, length `3705.40 +/- 883.80`; latest visible rollout advanced to `239429/400000`; no 240k eval has been emitted; output still only has `best_model.zip` and aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 240k eval point |

Notes:

- Queue row remains at `latest_train_eval=230k_reward_-734.20_len_3705.40` because no new completed eval point appeared.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and reward/curriculum edits remain closed.

### 2026-07-05 20:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:46:05`; GPU0 uses 365 MiB and sampled at 9% util | 240k train eval reward `-128.31 +/- 655.99`, length `2647.40 +/- 1577.68`; this improves over 230k but still does not refresh the 30k best; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 240k is a partial recovery point, not a success verdict. Full decision still requires completed 400k training plus eval20 success source, VecNormalize load status and termination distribution.
- Queue updated to `latest_train_eval=240k_reward_-128.31_len_2647.40`.

### 2026-07-05 20:38 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` remains CPU-active at about `100%`, elapsed `01:47:54`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 240k reward `-128.31 +/- 655.99`, length `2647.40 +/- 1577.68`; no 250k eval has been emitted; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 250k eval point |

Notes:

- Queue row remains at `latest_train_eval=240k_reward_-128.31_len_2647.40` because no new completed eval point appeared.
- Eval20, seed12/13 confirmation and reward/curriculum edits remain closed until the 400k training run finishes.

### 2026-07-05 20:39 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:50:38`; GPU0 uses 365 MiB and sampled at 8% util | 250k train eval reward `-371.23 +/- 460.84`, length `3076.40 +/- 1238.44`; latest visible rollout reached `251768/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 250k regressed from the 240k recovery point and remains timeout-like, but runtime is healthy and no STOP condition is met.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and reward/curriculum edits remain closed.
- Queue updated to `latest_train_eval=250k_reward_-371.23_len_3076.40`.

### 2026-07-05 20:42 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` remains CPU-active at about `100%`, elapsed `01:52:19`; GPU0 uses 365 MiB and sampled at 1% util | latest completed train eval remains 250k reward `-371.23 +/- 460.84`, length `3076.40 +/- 1238.44`; latest visible rollout remains `251768/400000`; no 260k eval has been emitted; output still only has `best_model.zip` and aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 260k eval point |

Notes:

- Queue row remains at `latest_train_eval=250k_reward_-371.23_len_3076.40` because no new completed eval point appeared.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and reward/curriculum edits remain closed.

### 2026-07-05 20:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:54:57`; GPU0 uses 365 MiB and sampled at 9% util | 260k train eval reward `-463.63 +/- 311.41`, length `3727.00 +/- 819.00`; this is more timeout-like than 250k; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 260k strengthens the suspicion that v3 may still fail hard FLS by timeout, but reward/curriculum changes remain gated on completed training plus eval20 termination distribution.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=260k_reward_-463.63_len_3727.00`.

### 2026-07-05 20:46 +0800

Decision: `WAIT`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | still running on OUC GPU0; tmux session exists; process `861539` remains CPU-active at about `100%`, elapsed `01:56:51`; GPU0 uses 365 MiB and sampled at 9% util | latest completed train eval remains 260k reward `-463.63 +/- 311.41`, length `3727.00 +/- 819.00`; latest visible rollout advanced to `264144/400000`; no 270k eval has been emitted; output still only has `best_model.zip` and aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; wait for the 270k eval point |

Notes:

- Queue row remains at `latest_train_eval=260k_reward_-463.63_len_3727.00` because no new completed eval point appeared.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and reward/curriculum edits remain closed.

### 2026-07-05 20:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `01:59:23`; GPU0 uses 365 MiB and sampled at 10% util | 270k train eval reward `-526.82 +/- 487.44`, length `3399.10 +/- 960.58`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 270k remains weak and timeout-like; this does not open the reward-edit gate because training is not complete and eval20 termination distribution is missing.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20, seed12/13 confirmation and reward/curriculum edits remain closed.
- Queue updated to `latest_train_eval=270k_reward_-526.82_len_3399.10`.

### 2026-07-05 20:55 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:06:37`; GPU0 uses 365 MiB and sampled at 1% util | 280k train eval reward `-617.15 +/- 695.59`, length `3445.80 +/- 1041.03`; latest visible rollout advanced to `282920/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 280k remains weak and timeout-like, but there is no runtime failure or STOP condition.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20, seed12/13 confirmation and reward/curriculum edits remain closed.
- Queue updated to `latest_train_eval=280k_reward_-617.15_len_3445.80`.

### 2026-07-05 21:00 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:11:32`; GPU0 uses 365 MiB and sampled at 1% util | 290k train eval reward `-648.39 +/- 547.91`, length `3542.50 +/- 1038.54`; latest visible rollout advanced to `298920/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- The log advanced from 280k to 290k, so this is not a stale-log failure.
- 290k remains weak and timeout-like, but reward/curriculum edits stay closed until completed training plus eval20 termination evidence.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=290k_reward_-648.39_len_3542.50;latest_rollout=298920_of_400000`.

### 2026-07-05 21:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:15:50`; GPU0 uses 365 MiB and sampled at 1% util | 300k train eval reward `-647.16 +/- 401.50`, length `3929.40 +/- 211.80`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 300k is almost max-step length (`3929.40/4000`), so the current training signal is strongly timeout-like.
- This still does not open the reward/curriculum edit gate: final training artifacts and eval20 termination distribution are missing.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=300k_reward_-647.16_len_3929.40;latest_progress=300000_of_400000`.

### 2026-07-05 21:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:20:11`; GPU0 uses 365 MiB and sampled at 1% util | 310k train eval reward `-870.55 +/- 651.96`, length `3618.80 +/- 1143.60`; latest visible rollout advanced to `310916/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 310k is still weak and timeout-like, but the run continues to make progress.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=310k_reward_-870.55_len_3618.80;latest_rollout=310916_of_400000`.

### 2026-07-05 21:14 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:25:40`; GPU0 uses 365 MiB and sampled at 1% util | 320k train eval reward `-598.42 +/- 359.38`, length `3646.30 +/- 1061.10`; latest visible rollout advanced to `323709/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 320k remains timeout-like, but the run is still progressing.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=320k_reward_-598.42_len_3646.30;latest_rollout=323709_of_400000`.

### 2026-07-05 21:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:30:01`; GPU0 uses 365 MiB and sampled at 1% util | 330k train eval reward `-691.35 +/- 202.26`, length `3376.20 +/- 970.63`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 330k is still weak and timeout-like; no STOP condition has appeared.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=330k_reward_-691.35_len_3376.20;latest_progress=330000_of_400000`.

### 2026-07-05 21:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:36:09`; GPU0 uses 365 MiB and sampled at 9% util | 340k train eval reward `-415.32 +/- 458.46`, length `3321.60 +/- 1114.41`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 340k is better than 330k but still not completion evidence; no STOP condition has appeared.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=340k_reward_-415.32_len_3321.60;latest_progress=340000_of_400000`.

### 2026-07-05 21:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:40:55`; GPU0 uses 365 MiB and sampled at 1% util | 350k train eval reward `-780.24 +/- 243.94`, length `4000.00 +/- 0.00`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 350k is a strong max-step/timeout signal (`4000.00 +/- 0.00`), but this is still train-time eval, not final eval20 evidence.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=350k_reward_-780.24_len_4000.00;latest_progress=350000_of_400000;strong_timeout_signal`.

### 2026-07-05 21:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:45:55`; GPU0 uses 365 MiB and sampled at 1% util | 360k train eval reward `-684.83 +/- 374.56`, length `3664.10 +/- 709.53`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 360k remains timeout-like; no STOP condition has appeared.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=360k_reward_-684.83_len_3664.10;latest_progress=360000_of_400000;strong_timeout_signal`.

### 2026-07-05 21:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:51:48`; GPU0 uses 365 MiB and sampled at 1% util | 370k train eval reward `-287.54 +/- 733.02`, length `2629.80 +/- 1483.69`; latest visible rollout advanced to `379268/400000`; best remains the 30k checkpoint; output still only has `best_model.zip` and aligned `vec_normalize.pkl`, with no final artifacts | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- 370k is less timeout-like than 350k/360k but still high variance; it is not final eval20 evidence.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- No `final_model.zip` or `vec_normalize_final.pkl` exists yet; eval20 and seed12/13 confirmation remain closed.
- Queue updated to `latest_train_eval=370k_reward_-287.54_len_2629.80;latest_rollout=379268_of_400000;timeout_signal_mixed`.

### 2026-07-05 21:45 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `02:57:22` | remote command, `RUN_CONTEXT.json`, `config/cli_overrides.yaml`, `commands.sh` and `config/resolved_env.yaml` all confirm scenario `waypoint_nav/trainability/hard_reward_reliability_v3`; resolved env has `n_waypoints=4`, `enable_fls=true`, observations `vehicle,current,fls,energy`; 380k train eval reward `-450.12 +/- 619.43`, length `3336.60 +/- 1328.19`; latest visible rollout `389161/400000` | runtime clean; this is a config-driven 4-waypoint hard FLS task, not a 2-waypoint diagnostic run; continue to full 400k before eval20 |

Notes:

- The current experiment is selected from `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v3.yaml` via `--scenario`; difficulty is not encoded in the algorithm YAML or remote command.
- 2-waypoint configs remain diagnostic only and are not being used as the current main evidence.
- Reward/curriculum edits remain closed until final training artifacts plus eval20 termination distribution are available.
- Queue updated to `latest_train_eval=380k_reward_-450.12_len_3336.60;latest_rollout=389161_of_400000;scenario_from_config=waypoint_nav/trainability/hard_reward_reliability_v3`.

### 2026-07-05 21:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | running on OUC GPU0; tmux session exists; process `861539` is CPU-active at about `100%`, elapsed `03:04:23` | 390k train eval reward `-549.20 +/- 725.60`, length `3684.60 +/- 946.20`; no `final_model.zip` or `vec_normalize_final.pkl` yet; `best_model.zip` and `vec_normalize.pkl` remain aligned from the 30k best checkpoint | runtime clean; continue to full 400k and wait for final artifacts before eval20 |

Notes:

- 390k is still timeout-like, but it is not final eval20 evidence.
- Current run remains the config-driven 4-waypoint hard FLS scenario `waypoint_nav/trainability/hard_reward_reliability_v3`.
- Queue updated to `latest_train_eval=390k_reward_-549.20_len_3684.60`.

### 2026-07-05 21:58 +0800

Decision: `COMPLETED`

| Job | Runtime | Evaluation evidence | Verdict |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v3_s11` | training run `go_20260705_184822_ouc-server_wpn_hard_reward_reliability_v3_s11_sac` finished exit `0` at `2026-07-05T21:53:19+08:00`; eval run `go_20260705_215651_ouc-server_eval_wpn_hard_reward_reliability_v3_s11_sac` finished exit `0` at `2026-07-05T21:58:36+08:00` | eval20 success `0/20`; mean reward `-242.10 +/- 437.86`; mean length `782.8`; termination distribution: `attitude_exceeded=19`, `max_steps_exceeded=1`; `success_source=termination.success`; `vec_normalize_loaded=true`; media plots synced under `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_reliability_v3_sac_seed11_20260705_184826/evaluations/media/` | pilot failed; do not launch seed12/13; next iteration should target attitude/stability and/or curriculum, not waypoint count |

Notes:

- The run was selected from config with `--scenario waypoint_nav/trainability/hard_reward_reliability_v3`; remote `RUN_CONTEXT.json`, `commands.sh`, `cli_overrides.yaml`, and `resolved_env.yaml` all agree.
- The resolved env is 4-waypoint hard FLS: `n_waypoints=4`, `enable_fls=true`, observations `vehicle,current,fls,energy`.
- Visual evidence confirms many failures end shortly after attitude grows past the termination threshold; representative files include `episode_1/summary.png`, `episode_1/control_history.png`, and `episode_1/state_history.png`.
- Queue updated to `eval_completed_pilot_fail;eval20=0_20;failures=attitude_exceeded_19_max_steps_1`.

### 2026-07-05 22:14 +0800

Decision: `INSPECT`

| Item | Evidence | Decision |
| --- | --- | --- |
| v3 failure diagnosis | eval20 `0/20`; `attitude_exceeded=19`, `max_steps_exceeded=1`; `success_source=termination.success`; VecNormalize loaded; visual evidence shows early attitude blow-up and saturated control surfaces | do not launch v3 seed12/13; iterate reward/control stability |
| v4 design | added `control_effort` reward component, default disabled unless a preset includes it; v4 keeps hard task semantics unchanged: `n_waypoints=4`, FLS enabled, rough current, complex terrain, sparse moving obstacles | proceed as reward ablation, not success/evaluator change |
| v4 validation | `pytest tests/unit/envs/test_rewards.py::TestWaypointNavReward -q`: 5 passed; `pytest tests/integration/test_config_preset_contracts.py -q`: 188 passed; `pytest tests/unit/envs/ tests/integration/test_info_contract.py -m "not slow" -q`: 154 passed; `validate_env.py --config waypoint_nav/trainability/hard_reward_reliability_v4 --episodes 20 --verbose`: PASSED; local 1000-step PPO pipeline smoke completed and wrote model/result artifacts | v4 may enter remote pilot after commit/push |

Notes:

- First v4 draft made random-policy reward too negative (`-1.04` mean step reward) and was tuned down before final validation; final validation mean step reward is about `-0.71` and passes.
- v4 warm-start should use `hard_reward_stability_v1_sac_seed11_20260705_091621/best_model.zip`, not the failed v3 checkpoint.
- Queue appended `pilot_hard_reward_reliability_v4_s11` with `pretrained_lr=0.00003` and status `validated_ready_for_git_sync`.

### 2026-07-05 22:17 +0800

Decision: `CONTINUE`

| Job | Runtime | Command | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | submitted to OUC GPU0 as `go_20260705_221700_ouc-server_wpn_hard_reward_reliability_v4_s11_sac`; remote worktree synced to commit `3818be2`; process `1472971` is CPU-active and GPU0 uses 365 MiB | `python algorithms/baseline/drl/train.py --scenario waypoint_nav/trainability/hard_reward_reliability_v4 --algo sac --timesteps 400000 --n-envs 1 --seed 11 --config algorithms/baseline/drl/configs/sac.yaml --pretrained algorithms/baseline/output/waypoint_nav/trainability/hard_reward_stability_v1_sac_seed11_20260705_091621/best_model.zip --pretrained-lr 0.00003 --env-validation-id 2026-07-05_hard_reward_reliability_v4_validation_pass` | startup healthy: v4 scenario loads, VecNormalize enabled, pretrained 45-dim FLS SAC model loaded, output dir `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v4_sac_seed11_20260705_221705` |

Notes:

- Remote command keeps environment difficulty in `--scenario waypoint_nav/trainability/hard_reward_reliability_v4`; SAC config remains algorithm-only.
- Queue updated to `running` with `remote_head=3818be2` and output `hard_reward_reliability_v4_sac_seed11_20260705_221705`.

### 2026-07-05 22:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` is CPU-active at about `103%`, elapsed `00:05:06` | 10k train eval reward `-1215.82 +/- 774.86`, length `2836.60 +/- 1777.96`; rollout `9950/400000`; best checkpoint and aligned `vec_normalize.pkl` saved at 10k | runtime clean; early reward is heavily negative as expected under stronger control/stability regularization, but this is not final eval20 evidence |

Notes:

- Continue to full 400k before eval20; do not modify reward from a single early train-time eval.
- Queue updated to `latest_train_eval=10k_reward_-1215.82_len_2836.60;best_refreshed_10k`.

### 2026-07-05 22:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` is CPU-active at about `101%`, elapsed `00:09:35` | 20k train eval reward `-949.97 +/- 714.15`, length `2151.00 +/- 1610.93`; this improves from 10k reward `-1215.82` and length `2836.60`; best checkpoint and aligned `vec_normalize.pkl` refreshed at 20k | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue |

Notes:

- Early v4 signal is still negative, but direction from 10k to 20k is favorable under the stronger control/stability reward.
- Do not change reward or launch confirmation before full training plus eval20 termination evidence.
- Queue updated to `latest_train_eval=20k_reward_-949.97_len_2151.00;best_refreshed_20k`.

### 2026-07-05 22:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; tmux session exists; process `1472971` is CPU-active; output dir has `best_model.zip` and aligned `vec_normalize.pkl`, but no `final_model.zip` or `vec_normalize_final.pkl` yet | 30k train eval reward `-1063.27 +/- 755.85`, length `2603.70 +/- 1712.92`; latest visible rollout before eval was `29104/400000`; best remains the 20k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf/Killed/Error hits; continue to full 400k before eval20 |

Notes:

- The active command, `cli_overrides.yaml`, `env_preset.yaml`, and `resolved_env.yaml` all confirm `--scenario waypoint_nav/trainability/hard_reward_reliability_v4`.
- The resolved config is still the intended 4-waypoint hard FLS task: `n_waypoints=4`, `enable_fls=true`, rough current, complex terrain, sparse moving obstacles.
- 30k is not a stop signal and not evaluation evidence; do not modify reward or launch seed12/13 before full training and eval20 termination evidence.
- Queue updated to `latest_train_eval=30k_reward_-1063.27_len_2603.70;no_best_refresh_30k`.

### 2026-07-05 22:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` CPU-active at about `101%`, elapsed `00:18:12`; GPU0 uses 365 MiB and sampled at 8% util | 40k train eval reward `-868.42 +/- 631.11`, length `2337.20 +/- 1688.87`; best checkpoint and aligned `vec_normalize.pkl` refreshed at 40k; no final artifacts yet | runtime clean; early signal improved again, but still wait for full 400k plus eval20 termination evidence |

Notes:

- 40k train-time eval is the best v4 checkpoint so far, improving over 20k `-949.97` and 30k `-1063.27`.
- This remains training-time evidence, not eval20 success evidence; do not launch seed12/13 or edit reward yet.
- Queue updated to `latest_train_eval=40k_reward_-868.42_len_2337.20;best_refreshed_40k`.

### 2026-07-05 22:45 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` CPU-active at about `100%`, elapsed `00:28:28`; GPU0 uses 365 MiB and sampled at 8% util | 50k train eval reward `-1173.10 +/- 454.71`, length `3353.10 +/- 947.14`; 60k train eval reward `-1344.50 +/- 233.63`, length `3928.70 +/- 213.90`; best remains the 40k checkpoint | runtime clean; later early evals are timeout-like, but no NaN/OOM/crash and no final artifacts yet |

Notes:

- 60k is worse than 40k and close to the 4000-step episode cap, so record it as an early timeout-like warning.
- This still is not eval20 evidence and not enough to change reward; continue to full 400k, then evaluate best checkpoint with VecNormalize and inspect termination reasons.
- Queue updated to `latest_train_eval=60k_reward_-1344.50_len_3928.70;no_best_refresh_50k_60k`.

### 2026-07-05 22:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists; latest readable rollout reached `72634/400000` | 70k train eval reward `-932.91 +/- 593.34`, length `3293.90 +/- 1412.59`; this recovered from 60k but did not beat the 40k best checkpoint | runtime clean after one transient SSH timeout; no Traceback/OOM/NaN/Inf/Killed/Error evidence; continue to full 400k before eval20 |

Notes:

- 70k reduces the timeout-like severity seen at 60k but remains high-variance and training-time only.
- Do not change reward or launch confirmation before full training plus eval20 termination evidence.
- Queue updated to `latest_train_eval=70k_reward_-932.91_len_3293.90;latest_rollout=72634_of_400000`.

### 2026-07-05 22:57 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` CPU-active at about `100%`, elapsed `00:40:13`; GPU0 uses 365 MiB | 80k train eval reward `-1358.44 +/- 246.01`, length `4000.00 +/- 0.00`; best remains the 40k checkpoint and no final artifacts exist yet | runtime clean; 80k is timeout-like but still training-time evidence, so continue to full 400k before eval20 |

Notes:

- 80k is a high-risk learning-quality signal because all eval episodes hit the 4000-step cap.
- This still is not enough to change reward or stop the run; the decision point remains full-budget training plus eval20 termination evidence from the best checkpoint.
- Queue updated to `latest_train_eval=80k_reward_-1358.44_len_4000.00;no_best_refresh_50k_to_80k`.

### 2026-07-05 23:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` CPU-active at about `100%`, elapsed `00:43:59`; GPU0 uses 365 MiB | 90k train eval reward `-731.56 +/- 446.67`, length `3084.60 +/- 1196.88`; this refreshed best checkpoint and aligned `vec_normalize.pkl` at 23:00 | runtime clean; strong recovery from 80k, continue to full 400k before eval20 |

Notes:

- 90k is the best v4 train-time eval so far, improving over the prior 40k best `-868.42`.
- This reduces concern from the 80k timeout-like point, but it is still not eval20 evidence; no reward edit or seed12/13 confirmation yet.
- Queue updated to `latest_train_eval=90k_reward_-731.56_len_3084.60;best_refreshed_90k`.

### 2026-07-05 23:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | running on OUC GPU0; process `1472971` CPU-active at about `100%`, elapsed `00:51:31`; run.log advanced after a brief quiet interval | 100k train eval reward `-1005.88 +/- 428.78`, length `3606.20 +/- 804.98`; latest rollout reached `101845/400000`; best remains the 90k checkpoint | runtime clean; no NaN/OOM/crash evidence; continue to full 400k before eval20 |

Notes:

- The apparent log quiet period after 90k was not a stall: run.log advanced to 100k and rollout `101845/400000`.
- 100k regressed from the 90k best but did not return to the 80k all-timeout pattern.
- Queue updated to `latest_train_eval=100k_reward_-1005.88_len_3606.20;latest_rollout=101845_of_400000`.

### 2026-07-05 23:17 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; remote status reports `exit=running`; tmux session exists | 110k train eval reward `-801.55 +/- 355.91`, length `3561.20 +/- 702.13`; 120k train eval reward `-1177.62 +/- 468.07`, length `3666.30 +/- 765.97`; best remains the 90k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- The run remains config-driven through `--scenario waypoint_nav/trainability/hard_reward_reliability_v4`, which resolves to the 4-waypoint hard FLS preset under `gym_ocean/config/waypoint_nav/`.
- 110k briefly recovered from 100k, while 120k returned to timeout-like long episodes. This is a learning-quality warning but not a stop signal without final/eval20 termination evidence.
- Do not edit reward, change environment, or launch seed12/13 before the 400k run finishes and the best checkpoint is evaluated for 20 episodes with VecNormalize loaded.
- Queue updated to `latest_train_eval=120k_reward_-1177.62_len_3666.30;no_best_refresh_100k_110k_120k`.

### 2026-07-05 23:24 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; remote status reports `exit=running`; tmux session exists | 130k train eval reward `-914.87 +/- 424.05`, length `3427.10 +/- 905.17`; latest rollout reached `136715/400000`; best remains the 90k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 130k recovers from the 120k timeout-like point but does not beat the 90k best checkpoint.
- This is still train-time evidence, not eval20 evidence; no reward edit, environment change, or seed12/13 confirmation yet.
- Queue updated to `latest_train_eval=130k_reward_-914.87_len_3427.10;latest_rollout=136715_of_400000;no_best_refresh_100k_to_130k`.

### 2026-07-05 23:29 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists | 140k train eval reward `-1118.55 +/- 430.99`, length `3828.00 +/- 380.19`; best remains the 90k checkpoint | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 140k regresses from 130k and is timeout-like because mean episode length is close to the 4000-step cap.
- This is a learning-quality warning, not a runtime stop signal. The decision gate remains full 400k training plus eval20 termination evidence from the best checkpoint.
- Queue updated to `latest_train_eval=140k_reward_-1118.55_len_3828.00;no_best_refresh_100k_to_140k`.

### 2026-07-05 23:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists | 150k train eval reward `-388.45 +/- 637.37`, length `2372.50 +/- 1425.69`; latest rollout reached `155504/400000`; new best checkpoint saved and `vec_normalize.pkl` refreshed with it | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 150k is a strong recovery from the 140k timeout-like eval and is the new best train-time checkpoint.
- VecNormalize was saved alongside `best_model.zip`, so the current best checkpoint/statistics pair is aligned at 150k.
- This is still train-time evidence, not eval20 success evidence; no reward edit, environment change, or seed12/13 confirmation before full training plus eval20.
- Queue updated to `latest_train_eval=150k_reward_-388.45_len_2372.50;best_refreshed_150k;vecnormalize_aligned_with_150k_best`.

### 2026-07-05 23:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists | 160k train eval reward `-934.85 +/- 387.87`, length `3647.00 +/- 990.67`; best remains the 150k checkpoint with aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 160k regresses from the 150k new best and has long episode lengths, so keep it as a learning-quality warning.
- The 150k `best_model.zip` / `vec_normalize.pkl` pair remains the current best evidence, but it is still train-time evidence only.
- Do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20 termination evidence.
- Queue updated to `latest_train_eval=160k_reward_-934.85_len_3647.00;best_refreshed_150k`.

### 2026-07-05 23:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists | 170k train eval reward `-859.93 +/- 548.45`, length `3289.60 +/- 1285.04`; best remains the 150k checkpoint with aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 170k improves over 160k but does not beat the 150k best.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` / `vec_normalize.pkl`.
- This is still train-time evidence only; no reward edit, environment change, or seed12/13 confirmation before full 400k training plus eval20.
- Queue updated to `latest_train_eval=170k_reward_-859.93_len_3289.60;best_refreshed_150k`.

### 2026-07-05 23:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists | 180k train eval reward `-956.44 +/- 429.66`, length `4000.00 +/- 0.00`; best remains the 150k checkpoint with aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 180k is an all-timeout-like train eval: mean episode length equals the 4000-step cap with zero variance.
- This is a learning-quality warning, not enough to change reward or stop the run before full 400k plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains 150k.
- Queue updated to `latest_train_eval=180k_reward_-956.44_len_4000.00;best_refreshed_150k`.

### 2026-07-05 23:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; tmux session exists | 190k train eval reward `-903.72 +/- 504.71`, length `3698.20 +/- 905.40`; best remains the 150k checkpoint with aligned `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf evidence; no final artifacts yet; continue to full 400k before eval20 |

Notes:

- 190k improves over the 180k all-timeout eval but remains long-episode / timeout-like.
- The current best checkpoint/statistics pair remains 150k.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- Queue updated to `latest_train_eval=190k_reward_-903.72_len_3698.20;best_refreshed_150k`.

### 2026-07-06 00:02 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 200k train eval reward `-784.88 +/- 646.01`, length `3565.80 +/- 623.70`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 200k improves over 190k but remains long-episode / timeout-like, so this is still a learning-quality warning rather than a stop or reward-edit signal.
- The current best checkpoint/statistics pair remains 150k.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- Queue updated to `latest_train_eval=200k_reward_-784.88_len_3565.80;best_refreshed_150k`.

### 2026-07-06 00:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 210k train eval reward `-946.75 +/- 508.50`, length `3747.80 +/- 756.60`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 210k regresses from 200k and is timeout-like, but this is still train-time evidence rather than eval20 termination evidence.
- The current best checkpoint/statistics pair remains 150k.
- No reward edit, environment change, or seed12/13 confirmation before full 400k training plus eval20.
- Queue updated to `latest_train_eval=210k_reward_-946.75_len_3747.80;best_refreshed_150k`.

### 2026-07-06 00:15 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 220k train eval reward `-811.15 +/- 506.84`, length `3812.40 +/- 562.80`; latest visible rollout reached `224653/400000`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 220k partially recovers from 210k reward but remains timeout-like because episode length is still close to the 4000-step cap.
- The current best checkpoint/statistics pair remains 150k.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- Queue updated to `latest_train_eval=220k_reward_-811.15_len_3812.40;best_refreshed_150k`.

### 2026-07-06 00:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 230k train eval reward `-965.38 +/- 400.56`, length `4000.00 +/- 0.00`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 230k is all-timeout-like: mean episode length equals the 4000-step cap with zero variance.
- This is a learning-quality warning, not a runtime failure or enough evidence to edit reward before full training plus eval20.
- The current best checkpoint/statistics pair remains 150k.
- Queue updated to `latest_train_eval=230k_reward_-965.38_len_4000.00;best_refreshed_150k`.

### 2026-07-06 00:28 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 240k train eval reward `-942.51 +/- 483.45`, length `4000.00 +/- 0.00`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 240k remains all-timeout-like: mean episode length equals the 4000-step cap with zero variance.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- The current best checkpoint/statistics pair remains 150k.
- Queue updated to `latest_train_eval=240k_reward_-942.51_len_4000.00;best_refreshed_150k`.

### 2026-07-06 00:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 250k train eval reward `-746.38 +/- 693.44`, length `3989.20 +/- 32.40`; latest visible rollout reached `253755/400000`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 250k improves reward relative to 230k/240k, but episode length remains effectively at the 4000-step cap.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- The current best checkpoint/statistics pair remains 150k.
- Queue updated to `latest_train_eval=250k_reward_-746.38_len_3989.20;best_refreshed_150k`.

### 2026-07-06 00:39 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 260k train eval reward `-590.30 +/- 252.58`, length `4000.00 +/- 0.00`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 260k improves reward relative to 250k, but it remains all-timeout-like because mean episode length is exactly the 4000-step cap.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- The current best checkpoint/statistics pair remains 150k.
- Queue updated to `latest_train_eval=260k_reward_-590.30_len_4000.00;best_refreshed_150k`.

### 2026-07-06 00:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`; tmux session exists | 270k train eval reward `-2186.42 +/- 4373.70`, length `4000.00 +/- 0.00`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` yet | runtime clean; no Traceback/OOM/NaN/Inf evidence; continue to full 400k before eval20 |

Notes:

- 270k is a severe reward regression and remains all-timeout-like because mean episode length is exactly the 4000-step cap.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k training plus eval20.
- The current best checkpoint/statistics pair remains 150k.
- Queue updated to `latest_train_eval=270k_reward_-2186.42_len_4000.00;best_refreshed_150k`.

### 2026-07-06 00:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`, elapsed `02:37:06`; tmux session exists | 280k train eval reward `-667.91 +/- 459.16`, length `3651.30 +/- 1046.10`; latest visible rollout reached `283460/400000`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 280k partially recovers from the 270k reward collapse, but episode length remains high and timeout-prone.
- The current experiment is still selected by `--scenario waypoint_nav/trainability/hard_reward_reliability_v4`, resolving to the 4-waypoint hard FLS config under `gym_ocean/config/waypoint_nav/`.
- This is train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k completion plus eval20 termination evidence.
- Queue updated to `latest_train_eval=280k_reward_-667.91_len_3651.30;latest_rollout=283460_of_400000;best_refreshed_150k`.

### 2026-07-06 00:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active at about `100%`, elapsed `02:39:42`; tmux session exists | 290k train eval reward `-398.50 +/- 1315.04`, length `3860.90 +/- 417.30`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 290k continues the recovery from the 270k reward collapse, but mean episode length is still close to the 4000-step cap.
- The 150k best checkpoint and its aligned `vec_normalize.pkl` remain the evaluation target if no later best refresh occurs before completion.
- This is still train-time evidence only; wait for full 400k completion and then run eval20 before deciding whether v4 is usable or needs another reward/curriculum iteration.
- Queue updated to `latest_train_eval=290k_reward_-398.50_len_3860.90;latest_rollout=290000_of_400000;best_refreshed_150k`.

### 2026-07-06 01:04 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 300k train eval reward `-831.07 +/- 333.93`, length `4000.00 +/- 0.00`; `logs/evaluations.npz` updated at `2026-07-06 01:02:17 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 300k regressed from the 290k partial recovery and is all-timeout-like because mean episode length is exactly the 4000-step cap.
- This remains a training-quality warning, not a runtime failure; do not edit reward or launch seed12/13 before full 400k completion plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=300k_reward_-831.07_len_4000.00;latest_rollout=300000_of_400000;best_refreshed_150k`.

### 2026-07-06 01:09 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 310k train eval reward `-429.60 +/- 508.57`, length `3694.80 +/- 915.60`; latest visible rollout reached `313068/400000`; `logs/evaluations.npz` updated at `2026-07-06 01:07:56 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 310k partially recovers from the all-timeout-like 300k point, but mean episode length remains high and timeout-prone.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k completion plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=310k_reward_-429.60_len_3694.80;latest_rollout=313068_of_400000;best_refreshed_150k`.

### 2026-07-06 01:14 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 320k train eval reward `-411.07 +/- 443.66`, length `3617.60 +/- 1147.20`; `logs/evaluations.npz` updated at `2026-07-06 01:13:27 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 320k is a small improvement over 310k, but mean episode length remains high and timeout-prone.
- This is still train-time evidence only; do not edit reward, change environment, or launch seed12/13 before full 400k completion plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=320k_reward_-411.07_len_3617.60;latest_rollout=320000_of_400000;best_refreshed_150k`.

### 2026-07-06 01:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 330k train eval reward `-651.37 +/- 158.85`, length `4000.00 +/- 0.00`; `logs/evaluations.npz` updated at `2026-07-06 01:19:15 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 330k regressed from the 310k/320k recovery and is all-timeout-like because mean episode length equals the 4000-step cap.
- This is still training-time evidence only; wait for clean 400k completion and eval20 termination evidence before deciding whether v4 is usable or needs another reward/curriculum iteration.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=330k_reward_-651.37_len_4000.00;latest_rollout=330000_of_400000;best_refreshed_150k`.

### 2026-07-06 01:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 340k train eval reward `-870.23 +/- 970.54`, length `3602.00 +/- 1060.53`; `logs/evaluations.npz` updated at `2026-07-06 01:24:42 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 340k is still timeout-prone and regresses further than 330k in reward, despite a slightly shorter mean episode length.
- This remains train-time evidence only; do not edit reward or launch seed12/13 before clean 400k completion plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=340k_reward_-870.23_len_3602.00;latest_rollout=340000_of_400000;best_refreshed_150k`.

### 2026-07-06 01:31 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 350k train eval reward `-553.16 +/- 365.49`, length `4000.00 +/- 0.00`; `logs/evaluations.npz` updated at `2026-07-06 01:30:14 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 350k improves reward relative to 340k, but mean episode length is exactly the 4000-step cap, so it is still all-timeout-like.
- This remains train-time evidence only; do not edit reward, change environment, or launch seed12/13 before clean 400k completion plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=350k_reward_-553.16_len_4000.00;latest_rollout=350000_of_400000;best_refreshed_150k`.

### 2026-07-06 01:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 360k train eval reward `-583.94 +/- 477.34`, length `4000.00 +/- 0.00`; latest visible rollout reached `361068/400000`; `logs/evaluations.npz` updated at `2026-07-06 01:35:31 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 360k is again all-timeout-like: mean episode length equals the 4000-step cap with zero variance.
- The 330k, 350k, and 360k eval points are now all max-step capped; this strengthens the timeout-prone diagnosis, but reward/environment edits still wait for clean 400k completion plus eval20 termination evidence.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=360k_reward_-583.94_len_4000.00;latest_rollout=361068_of_400000;best_refreshed_150k`.

### 2026-07-06 01:43 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 370k train eval reward `-418.36 +/- 390.70`, length `4000.00 +/- 0.00`; latest visible rollout reached `377068/400000`; `logs/evaluations.npz` updated at `2026-07-06 01:40:49 +0800`; best remains the 150k checkpoint with aligned `vec_normalize.pkl`; no `final_model.zip` or `vec_normalize_final.pkl` yet | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue to full 400k before eval20 |

Notes:

- 370k has the best recent train-time reward since 320k, but mean episode length is still exactly the 4000-step cap, so it remains all-timeout-like.
- The late-window pattern is now reward variation without completion evidence; wait for clean 400k completion and eval20 termination distribution before reward or curriculum edits.
- The current best checkpoint/statistics pair remains the 150k `best_model.zip` + `vec_normalize.pkl` pair generated at the same timestamp.
- Queue updated to `latest_train_eval=370k_reward_-418.36_len_4000.00;latest_rollout=377068_of_400000;best_refreshed_150k`.

### 2026-07-06 01:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Config source |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | still running on OUC GPU0; process `1472971` is CPU-active; tmux session exists | 380k train eval reward `164.49 +/- 1032.14`, length `3759.00 +/- 723.00`; best refreshed at `2026-07-06 01:45:55 +0800` with aligned `best_model.zip` + `vec_normalize.pkl`; no final artifacts observed yet | remote `commands.sh` and live process both use `--scenario waypoint_nav/trainability/hard_reward_reliability_v4`; run `config/env_preset.yaml` source path is `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v4.yaml`, with `task_config.n_waypoints: 4`, `waypoint_threshold: 7.0`, `enable_fls: true`, rough current, complex terrain, sparse moving obstacles, and `max_steps: 4000` |

Notes:

- This confirms the active experiment is selected from `gym_ocean/config/waypoint_nav/` by `--scenario`, not from ad hoc environment settings in the remote command or algorithm YAML.
- Because `WaypointNavEnv` treats `waypoints[0]` as the spawn point, the active v4 run is a three-target-leg task (`n_waypoints=4`), not a two-waypoint diagnostic.
- 380k is the first late-window eval after 370k to refresh best, and mean length dropped below the 4000-step cap, but this is still train-time evidence. Wait for clean 400k completion plus eval20 termination distribution before launching seed12/13 or editing reward/curriculum.
- Queue updated to `latest_train_eval=380k_reward_164.49_len_3759.00;latest_rollout=380000_of_400000;best_refreshed_380k`.

### 2026-07-06 02:24 +0800

Decision: `INSPECT -> ITERATE_REWARD`

| Job | Evidence | Verdict |
| --- | --- | --- |
| `pilot_hard_reward_reliability_v4_s11` | training completed with exit `0`; best train-time eval refreshed at 380k (`164.49 +/- 1032.14`, length `3759.00 +/- 723.00`) and final 400k train-time eval was `-854.49 +/- 498.13`, length `3652.90 +/- 1041.30`; eval20 run `go_20260706_015740_ouc-server_eval_wpn_hard_reward_reliability_v4_s11_sac` completed with exit `0`, seed `41`, `best_model.zip`, aligned `vec_normalize.pkl`, and `--save-plots` | pilot fails: eval20 success `1/20 = 0.05`, mean reward `-329.48 +/- 885.09`, mean length `3798.2`; termination counts `max_steps_exceeded=18`, `success=1`, `attitude_exceeded=1`; `success_source=termination.success`; `vec_normalize_loaded=true`; 101 PNG visual evidence files synced locally |
| `hard_reward_reliability_v5` | added as reward-only config under `gym_ocean/config/waypoint_nav/trainability/`; same hard semantics (`n_waypoints=4`, FLS, rough current, complex terrain, sparse moving obstacles, `max_steps=4000`); hypothesis: v4 suppressed attitude failures but made timeout too cheap/strategy too conservative | local config contract tests passed (`190 passed`), config loads as a listed scenario, and random rollout 20 episodes passed with stable negative rewards and no NaN/instant termination; env validation id `2026-07-06_hard_reward_reliability_v5_validation_pass` |

Notes:

- v4 failure type is `rl_evaluation` + `training`: evaluation is internally consistent, but the policy rarely completes the full waypoint chain.
- Representative visual evidence: episode 15 is the sole success (`3391` steps, reward `3070.32`), episode 17 is an `attitude_exceeded` short failure (`573` steps), and the other 18 failures are max-step timeouts.
- v5 keeps success/termination/evaluator unchanged; it only adjusts reward weights/configs to increase full-chain completion dominance and time pressure while retaining moderate control-effort regularization.
- Queue updated: v4 marked `eval_completed_pilot_fail`; v5 pilot added as `pending` and should be submitted after this config commit is pushed.

### 2026-07-06 02:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Evidence |
| --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | submitted to OUC GPU0 as `go_20260706_022602_ouc-server_wpn_hard_reward_reliability_v5_s11_sac`; remote worktree synced to commit `f844c79`; python process `2291180` is CPU-active | command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v5`, SAC, seed `11`, `400000` steps, warm-start from v4 `best_model.zip`, lr `0.00005`, and env validation id `2026-07-06_hard_reward_reliability_v5_validation_pass`; startup log shows VecNormalize enabled, 45-dim FLS SAC architecture loaded, and output dir `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v5_sac_seed11_20260706_022606` |

Notes:

- This is a reward-only iteration after v4 eval20 failure. Scenario is still config-selected from `gym_ocean/config/waypoint_nav/` and remains a four-waypoint hard/FLS task.
- Next monitor point: wait for first train-time eval around 10k. Do not launch confirmation seeds before eval20 success gate.
- Queue updated to `running` with the remote run id and output directory.

### 2026-07-06 02:31 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active | 10k train eval reward `-1386.93 +/- 762.66`, length `2909.10 +/- 1597.14`; `best_model.zip` and `vec_normalize.pkl` saved at `2026-07-06 02:30:54 +0800` | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; continue |

Notes:

- Reward is more negative than v4 early eval by design because v5 makes timeout/time cost stronger; the useful early signal is mean length below the 4000-step cap rather than reward alone.
- This remains train-time evidence only. Continue to full 400k, then run eval20 before deciding confirmation seeds or another reward/curriculum iteration.
- Queue updated to `latest_train_eval=10k_reward_-1386.93_len_2909.10;best_refreshed_10k`.

### 2026-07-06 02:39 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Config source |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists | 20k train eval reward `-1395.86 +/- 686.42`, length `3539.70 +/- 924.41`; best remains the 10k checkpoint/statistics pair; no final artifacts observed yet | remote `.remote_runs/.../run.sh` and live process both use `--scenario waypoint_nav/trainability/hard_reward_reliability_v5`; run `config/env_preset.yaml` source path is `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v5.yaml`, with `task_config.n_waypoints: 4`, `waypoint_threshold: 7.0`, `enable_fls: true`, rough current, complex terrain, sparse moving obstacles, and `max_steps: 4000` |

Notes:

- This confirms the active v5 experiment is selected from `gym_ocean/config/waypoint_nav/` by `--scenario`, not from ad hoc environment settings in the remote command or algorithm YAML.
- Because `WaypointNavEnv` treats `waypoints[0]` as the spawn point, the active v5 run is a three-target-leg task (`n_waypoints=4`), not a two-waypoint diagnostic.
- 20k is worse than 10k in mean length, so there is no reason to promote yet; it is still early train-time evidence. Continue to full 400k and then run eval20 + visual evidence before deciding seed12/13 or another reward/curriculum iteration.
- Queue updated to `latest_train_eval=20k_reward_-1395.86_len_3539.70;best_refreshed_10k`.

### 2026-07-06 02:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process/session alive; no `exit_code` yet | 30k train eval reward `-1418.87 +/- 886.15`, length `3289.80 +/- 1421.54`; best remains the 10k checkpoint/statistics pair (`best_model.zip` and `vec_normalize.pkl` both timestamped `2026-07-06 02:30`) | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 30k length improves relative to 20k, but reward is slightly worse and variance remains high; this is still too early to infer trainability.
- The only valid next action is to continue to 400k, then run eval20 with plots from the aligned best checkpoint/statistics pair.
- Queue updated to `latest_train_eval=30k_reward_-1418.87_len_3289.80;best_refreshed_10k`.

### 2026-07-06 02:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 40k train eval reward `-1056.42 +/- 602.52`, length `3382.70 +/- 987.98`; best refreshed at `2026-07-06 02:46 +0800` with aligned `best_model.zip` + `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 40k is a useful recovery from 30k and refreshes the best checkpoint/statistics pair, but mean length is still high and train-time eval alone cannot establish success.
- Continue to full 400k. The required next gate remains eval20 + plots from the aligned best checkpoint/statistics pair after clean training completion.
- Queue updated to `latest_train_eval=40k_reward_-1056.42_len_3382.70;best_refreshed_40k`.

### 2026-07-06 02:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; no `exit_code` yet | 50k train eval reward `-670.03 +/- 392.84`, length `3449.20 +/- 1183.94`; best refreshed at `2026-07-06 02:52 +0800` with aligned `best_model.zip` + `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 50k improves reward again and refreshes the best checkpoint/statistics pair, so v5 is moving in the right direction compared with 30k/40k.
- Mean episode length remains high, so this is not success evidence yet. Continue to full 400k, then run eval20 + plots from the aligned best checkpoint/statistics pair.
- Queue updated to `latest_train_eval=50k_reward_-670.03_len_3449.20;best_refreshed_50k`.

### 2026-07-06 02:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; no `exit_code` yet | 60k train eval reward `-840.97 +/- 545.96`, length `4000.00 +/- 0.00`; best remains the 50k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 02:52 +0800`) | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 60k regresses from 50k and is fully max-step capped, so the timeout-prone failure mode is still present.
- This is still train-time evidence only and not a stop condition by itself. Continue to full 400k, then run eval20 + plots from the aligned best checkpoint/statistics pair before deciding confirmation seeds or another reward/curriculum iteration.
- Queue updated to `latest_train_eval=60k_reward_-840.97_len_4000.00;best_refreshed_50k`.

### 2026-07-06 03:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; no `exit_code` yet; latest rollout reached `79862/400000` | 70k train eval reward `-1060.32 +/- 431.28`, length `4000.00 +/- 0.00`; best remains the 50k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 02:52 +0800`) | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 70k is the second consecutive all-timeout train eval after 60k. This strengthens the timeout-prone warning, but it is still train-time evidence rather than a final evaluation verdict.
- Continue to full 400k and evaluate the best checkpoint with eval20 + plots. Do not edit reward or launch confirmation seeds before that eval evidence.
- Queue updated to `latest_train_eval=70k_reward_-1060.32_len_4000.00;best_refreshed_50k;latest_rollout=79862_of_400000`.

### 2026-07-06 03:12 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; no `exit_code` yet | 80k train eval reward `-512.24 +/- 502.31`, length `4000.00 +/- 0.00`; best refreshed at `2026-07-06 03:09 +0800` with aligned `best_model.zip` + `vec_normalize.pkl` | runtime clean; no Traceback/OOM/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 80k improves reward and refreshes the best checkpoint/statistics pair, but the mean length remains exactly the 4000-step cap. Reward improvement alone still does not mean the task is solved.
- Continue to full 400k, then run eval20 + plots from the aligned best checkpoint. If eval20 remains timeout-dominated, use visual evidence before another reward/curriculum edit.
- Queue updated to `latest_train_eval=80k_reward_-512.24_len_4000.00;best_refreshed_80k`.

### 2026-07-06 03:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is active; latest rollout reached `95862/400000` | 90k train eval reward `-530.59 +/- 488.03`, length `3784.00 +/- 648.00`; best remains the 80k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` both timestamped `2026-07-06 03:09 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 90k does not refresh best reward, but mean episode length is no longer exactly capped at 4000, which is a better train-time signal than the 60k-80k all-timeout pattern.
- This is still not success evidence. Continue to 400k, then run eval20 + plots from the aligned best checkpoint/statistics pair before launching confirmation seeds or editing reward/curriculum.
- Remote `run.sh` and run snapshot confirm the experiment is config-selected via `--scenario waypoint_nav/trainability/hard_reward_reliability_v5`; `env_preset.yaml` points to `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v5.yaml` with `n_waypoints=4`, FLS enabled, rough current, complex terrain, sparse moving obstacles, and `max_steps=4000`.
- Queue updated to `latest_train_eval=90k_reward_-530.59_len_3784.00;latest_rollout=95862_of_400000;best_refreshed_80k`.

### 2026-07-06 03:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is active; no `exit_code` yet | 100k train eval reward `-642.20 +/- 688.04`, length `2615.70 +/- 1601.19`; best remains the 80k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` both timestamped `2026-07-06 03:09 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 100k reward is worse than 80k/90k, so it does not refresh best. The mean length nevertheless drops to about 2616 steps, which suggests the policy is no longer simply timing out every eval episode.
- This is still train-time evidence only. Continue to 400k and evaluate the aligned best checkpoint with eval20 + plots before seed12/13 confirmation or reward/curriculum edits.
- Queue updated to `latest_train_eval=100k_reward_-642.20_len_2615.70;best_refreshed_80k`.

### 2026-07-06 03:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; GPU0 util sampled at `86%` with `1060 MiB` used | 110k train eval reward `-838.34 +/- 753.61`, length `3653.60 +/- 1039.20`; best remains the 80k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` both timestamped `2026-07-06 03:09 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 110k regresses from the 100k shorter-length signal and does not refresh best. This looks like normal train-time variance on the hard FLS task, not a runtime failure.
- Continue to 400k before changing reward/curriculum. The deciding evidence remains eval20 + plots from the aligned best checkpoint after the train run exits cleanly.
- Queue updated to `latest_train_eval=110k_reward_-838.34_len_3653.60;best_refreshed_80k`.

### 2026-07-06 03:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; latest rollout reached `125497/400000` | 120k train eval reward `-830.29 +/- 498.43`, length `3604.40 +/- 1186.80`; best remains the 80k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` both timestamped `2026-07-06 03:09 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 120k remains timeout-prone and does not refresh best. The 100k shorter-length signal did not persist at 110k/120k, so do not infer success from train-time reward or length alone.
- Continue to 400k before reward/curriculum edits. After clean train exit, run eval20 + plots from the aligned best checkpoint/statistics pair.
- Queue updated to `latest_train_eval=120k_reward_-830.29_len_3604.40;latest_rollout=125497_of_400000;best_refreshed_80k`.

### 2026-07-06 03:41 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 130k train eval reward `-528.16 +/- 673.11`, length `3797.20 +/- 575.52`; best remains the 80k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` both timestamped `2026-07-06 03:09 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 130k reward is close to but still worse than the 80k best (`-512.24`), and the mean length remains near the 4000-step cap. It does not prove task success.
- Continue to 400k before reward/curriculum edits. The deciding evidence remains eval20 + plots from the aligned best checkpoint after the train run exits cleanly.
- Queue updated to `latest_train_eval=130k_reward_-528.16_len_3797.20;best_refreshed_80k`.

### 2026-07-06 03:46 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; latest rollout reached `141497/400000` | 140k train eval reward `-133.92 +/- 1929.60`, length `3695.90 +/- 912.30`; best refreshed at `2026-07-06 03:44 +0800` with aligned `best_model.zip` + `vec_normalize.pkl` | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 140k is the strongest train-time reward so far and refreshes the aligned best checkpoint/statistics pair.
- The reward variance is very high and mean length remains near the cap, so this is still not success evidence. Continue to 400k, then run eval20 + plots from the aligned best checkpoint before seed12/13 or reward/curriculum edits.
- Queue updated to `latest_train_eval=140k_reward_-133.92_len_3695.90;best_refreshed_140k;vecnormalize_aligned_with_140k_best`.

### 2026-07-06 03:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; tmux session exists; python process `2291180` is CPU-active; no `exit_code` yet | 150k train eval reward `-454.75 +/- 722.87`, length `4000.00 +/- 0.00`; latest rollout reached `154147/400000`; best remains the 140k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 03:44 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 150k regresses from the 140k reward peak and is fully max-step capped, so v5 remains timeout-prone despite the earlier best refresh.
- This is still train-time evidence only. Continue to 400k, then run eval20 + visual evidence from the aligned best checkpoint before launching seed12/13 or making another reward/curriculum edit.
- Queue updated to `latest_train_eval=150k_reward_-454.75_len_4000.00;best_refreshed_140k;latest_rollout=154147_of_400000;reward_improved_but_still_timeout_prone`.

### 2026-07-06 03:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; no `exit_code` yet | 160k train eval reward `123.39 +/- 402.70`, length `3208.40 +/- 1238.42`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 03:55 +0800` | runtime clean in latest check; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 160k is the first positive train-time eval reward for v5 and refreshes the aligned best checkpoint/statistics pair.
- Mean length is still high and variance remains large, so this is a promising training signal rather than success evidence. Continue to full 400k, then run eval20 + visual evidence from the aligned 160k-or-later best checkpoint.
- Queue updated to `latest_train_eval=160k_reward_123.39_len_3208.40;best_refreshed_160k;vecnormalize_aligned_with_160k_best`.

### 2026-07-06 04:02 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 170k train eval reward `-268.18 +/- 617.29`, length `4000.00 +/- 0.00`; latest rollout reached `170147/400000`; best remains the 160k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 03:55 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 170k regresses from the positive 160k checkpoint and is fully max-step capped, so timeout remains the key hard-task risk.
- The aligned 160k best checkpoint is still the current evaluation candidate if no later checkpoint improves. Continue to full 400k; do not launch seed12/13 or edit reward before eval20 + visual evidence.
- Queue updated to `latest_train_eval=170k_reward_-268.18_len_4000.00;best_refreshed_160k;170k_regressed_to_max_steps`.

### 2026-07-06 04:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 180k train eval reward `264.67 +/- 1847.24`, length `3840.60 +/- 478.20`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 04:06 +0800` | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 180k is the current best train-time reward and refreshes the aligned checkpoint/statistics pair.
- The reward variance is extremely high and mean length remains near the 4000-step cap, so this is still timeout-prone training signal rather than success evidence.
- Continue to full 400k. After clean train exit, evaluate the aligned best checkpoint with eval20 + visual evidence before launching confirmation seeds or editing reward/curriculum.
- Queue updated to `latest_train_eval=180k_reward_264.67_len_3840.60;best_refreshed_180k;vecnormalize_aligned_with_180k_best;high_variance_timeout_prone`.

### 2026-07-06 04:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 190k train eval reward `412.51 +/- 1641.05`, length `3627.80 +/- 554.01`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 04:12 +0800` | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 190k improves the train-time reward best again and keeps the model/statistics pair aligned.
- Variance is still very high and mean episode length remains long, so this is not enough to launch seed12/13 or declare success.
- Continue to full 400k. After clean train exit, run eval20 + visual evidence from the aligned best checkpoint before reward/curriculum edits.
- Queue updated to `latest_train_eval=190k_reward_412.51_len_3627.80;best_refreshed_190k;vecnormalize_aligned_with_190k_best;high_variance_timeout_prone`.

### 2026-07-06 04:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 200k train eval reward `174.05 +/- 310.93`, length `3248.40 +/- 1330.86`; best remains the 190k checkpoint/statistics pair (`best_model.zip` and `vec_normalize.pkl` timestamped `2026-07-06 04:12 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 200k reward regressed from the 190k best, but mean length is somewhat shorter; this is a mixed train-time signal rather than a failure.
- The aligned 190k best checkpoint/statistics pair remains the current eval candidate if no later checkpoint improves.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=200k_reward_174.05_len_3248.40;best_refreshed_190k;vecnormalize_aligned_with_190k_best;200k_reward_regressed_but_length_shorter`.

### 2026-07-06 04:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 210k train eval reward `543.81 +/- 1662.68`, length `3597.20 +/- 993.47`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 04:22 +0800` | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 210k is the strongest train-time reward so far and refreshes the aligned checkpoint/statistics pair.
- The reward variance is still very high and mean length remains long, so this is promising but not success evidence.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=210k_reward_543.81_len_3597.20;best_refreshed_210k;vecnormalize_aligned_with_210k_best;high_variance_long_episode_risk`.

### 2026-07-06 04:32 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 220k train eval reward `-224.89 +/- 467.57`, length `4000.00 +/- 0.00`; best remains the 210k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:22 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 220k regresses from the 210k best and is fully max-step capped, so timeout remains the dominant hard-task risk.
- The aligned 210k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=220k_reward_-224.89_len_4000.00;best_refreshed_210k;vecnormalize_aligned_with_210k_best;220k_regressed_to_max_steps`.

### 2026-07-06 04:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 230k train eval reward `-964.42 +/- 1376.73`, length `3779.90 +/- 344.71`; best remains the 210k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:22 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 230k regresses further from the 210k best; mean length is slightly below the cap but still long, so timeout/non-completion remains the dominant risk.
- The aligned 210k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=230k_reward_-964.42_len_3779.90;best_refreshed_210k;vecnormalize_aligned_with_210k_best;220k_230k_regressed_after_best`.

### 2026-07-06 04:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 240k train eval reward `-567.83 +/- 1067.78`, length `3518.90 +/- 810.17`; best remains the 210k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:22 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 240k is still below the 210k best, but mean episode length improved relative to 220k/230k and is no longer fully max-step capped.
- The aligned 210k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=240k_reward_-567.83_len_3518.90;best_refreshed_210k;vecnormalize_aligned_with_210k_best;220k_240k_regressed_after_best_but_length_improving`.

### 2026-07-06 04:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 250k train eval reward `-42.28 +/- 787.39`, length `4000.00 +/- 0.00`; best remains the 210k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:22 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 250k reward recovered relative to 220k-240k, but all eval episodes still hit the 4000-step cap, so timeout/non-completion remains unresolved.
- The aligned 210k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=250k_reward_-42.28_len_4000.00;best_refreshed_210k;vecnormalize_aligned_with_210k_best;250k_reward_recovered_but_max_steps`.

### 2026-07-06 04:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; no `exit_code` yet | 260k train eval reward `386.00 +/- 1787.02`, length `3824.60 +/- 526.20`; best remains the 210k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:22 +0800`) | runtime clean; grep found no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip` and `vec_normalize_final.pkl` not present yet |

Notes:

- 260k returns to positive reward and is closer to the 210k best, but variance remains very high and episodes are still long.
- The aligned 210k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k. Do not launch seed12/13 or edit reward/curriculum before clean train completion plus eval20 + visual evidence.
- Queue updated to `latest_train_eval=260k_reward_386.00_len_3824.60;best_refreshed_210k;vecnormalize_aligned_with_210k_best;260k_positive_but_high_variance_long_episode`.

### 2026-07-06 05:00 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 270k train eval reward `663.74 +/- 1781.69`, length `3816.30 +/- 551.10`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 04:58:25 +0800` | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 270k is the new best train-time eval checkpoint and is now the aligned eval20 candidate if no later checkpoint improves.
- The variance remains very high and mean episode length is still close to the 4000-step cap, so this is not success evidence yet.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=270k_reward_663.74_len_3816.30;best_refreshed_270k;vecnormalize_aligned_with_270k_best;270k_new_best_positive_but_high_variance_long_episode`.

### 2026-07-06 05:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 280k train eval reward `-389.21 +/- 801.84`, length `3893.70 +/- 318.90`; best remains the 270k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:58:25 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 280k regressed sharply from the 270k best and remains timeout-like because mean episode length is close to `4000`.
- The aligned 270k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=280k_reward_-389.21_len_3893.70;best_refreshed_270k;vecnormalize_aligned_with_270k_best;280k_regressed_timeout_like_after_best`.

### 2026-07-06 05:13 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 290k train eval reward `598.33 +/- 1696.27`, length `3788.20 +/- 593.33`; best remains the 270k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:58:25 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 290k recovered from the 280k regression, but it remains below the 270k best and still has very high variance.
- Mean episode length remains close to the 4000-step cap, so success/timeout ambiguity remains unresolved until eval20.
- The aligned 270k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=290k_reward_598.33_len_3788.20;best_refreshed_270k;vecnormalize_aligned_with_270k_best;290k_recovered_below_best_high_variance_long_episode`.

### 2026-07-06 05:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 300k train eval reward `-519.87 +/- 1020.56`, length `3355.60 +/- 1104.31`; best remains the 270k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:58:25 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 300k regressed from the 270k/290k positive eval rewards, but mean episode length improved relative to 280k/290k; the signal is still high-variance and not success evidence.
- The aligned 270k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=300k_reward_-519.87_len_3355.60;best_refreshed_270k;vecnormalize_aligned_with_270k_best;300k_regressed_below_best_but_length_improved_vs_280k_290k`.

### 2026-07-06 05:22 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 310k train eval reward `-670.73 +/- 596.32`, length `4000.00 +/- 0.00`; best remains the 270k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:58:25 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 310k is a timeout-like regression after the 270k best: mean episode length is fully capped at `4000`.
- The aligned 270k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=310k_reward_-670.73_len_4000.00;best_refreshed_270k;vecnormalize_aligned_with_270k_best;310k_timeout_like_regression_after_270k_best`.

### 2026-07-06 05:29 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 320k train eval reward `140.09 +/- 1751.39`, length `3889.40 +/- 331.80`; best remains the 270k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:58:25 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 320k recovered from the 310k fully capped timeout-like regression, but the reward is still below the 270k best and variance remains very high.
- Mean episode length remains close to the `4000` cap, so this is not success evidence yet.
- The aligned 270k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=320k_reward_140.09_len_3889.40;best_refreshed_270k;vecnormalize_aligned_with_270k_best;320k_recovered_to_positive_but_below_best_high_variance_long_episode`.

### 2026-07-06 05:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 340k train eval reward `289.14 +/- 1775.06`, length `3925.40 +/- 223.80`; best remains the 270k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 04:58:25 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 340k partially recovered from the 330k fully capped timeout-like regression, but it remains below the 270k best and variance is still very high.
- Mean episode length remains close to the `4000` cap, so this is still not success evidence.
- The aligned 270k best checkpoint/statistics pair remains the current eval20 candidate if no later checkpoint improves.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=340k_reward_289.14_len_3925.40;best_refreshed_270k;vecnormalize_aligned_with_270k_best;340k_partial_recovery_but_below_best_high_variance_long_episode`.

### 2026-07-06 05:44 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 350k train eval reward `950.56 +/- 2316.02`, length `3365.20 +/- 1002.45`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 05:43:26 +0800` | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 350k is the new best train-time eval checkpoint and is now the aligned eval20 candidate if no later checkpoint improves.
- The reward jump is promising, and mean episode length improved relative to 340k, but variance remains very high; this is not success evidence until eval20 records success source and termination reasons.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=350k_reward_950.56_len_3365.20;best_refreshed_350k;vecnormalize_aligned_with_350k_best;350k_new_best_positive_but_high_variance_not_success_evidence`.

### 2026-07-06 05:50 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 360k train eval reward `722.42 +/- 1569.11`, length `3123.70 +/- 1342.74`; best remains the 350k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 05:43:26 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 360k is below the 350k best reward, so the aligned 350k checkpoint/statistics pair remains the current eval20 candidate.
- Mean episode length improved again versus 350k, but variance remains high; this still needs eval20 success-source and termination evidence.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=360k_reward_722.42_len_3123.70;best_refreshed_350k;vecnormalize_aligned_with_350k_best;360k_below_best_but_length_improved_high_variance`.

### 2026-07-06 05:54 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 370k train eval reward `495.70 +/- 1612.92`, length `3331.60 +/- 1031.95`; best remains the 350k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 05:43:26 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 370k is below the 350k best reward and length is worse than 360k, so the aligned 350k checkpoint/statistics pair remains the current eval20 candidate.
- The late-stage signal remains volatile; do not infer success until eval20 provides success-source and termination evidence.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=370k_reward_495.70_len_3331.60;best_refreshed_350k;vecnormalize_aligned_with_350k_best;370k_below_best_high_variance_length_worse_than_360k`.

### 2026-07-06 06:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet; latest rollout reached `386902/400000` | 380k train eval reward `1026.66 +/- 2507.58`, length `3615.30 +/- 811.38`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 05:58:58 +0800` | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 380k is the new best train-time eval checkpoint and is now the aligned eval20 candidate if no later checkpoint improves.
- The mean reward is the highest so far, but variance is extreme and mean episode length is still high; this is not success evidence until eval20 records success-source and termination reasons.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=380k_reward_1026.66_len_3615.30;best_refreshed_380k;vecnormalize_aligned_with_380k_best;380k_new_best_but_extreme_variance_not_success_evidence`.

### 2026-07-06 06:06 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | still running on OUC GPU0; process `2291180` is CPU-active; tmux session exists; no `exit_code` yet | 390k train eval reward `500.70 +/- 1655.72`, length `3548.60 +/- 967.24`; best remains the 380k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl` timestamped `2026-07-06 05:58:58 +0800`) | runtime clean; no Traceback/OOM/Killed/NaN/Inf/Error evidence; `final_model.zip`, `vec_normalize_final.pkl`, `evaluations/evaluation.json`, and `episodes.tsv` not present yet |

Notes:

- 390k is below the 380k best reward, so the aligned 380k checkpoint/statistics pair remains the current eval20 candidate.
- The final 10k should run to completion before evaluation; no seed12/13 confirmation or reward/curriculum edits before eval20.
- Queue updated to `latest_train_eval=390k_reward_500.70_len_3548.60;best_refreshed_380k;vecnormalize_aligned_with_380k_best;390k_below_best_high_variance`.

### 2026-07-06 06:10 +0800

Decision: `COMPLETED` for training, `INSPECT` pending eval20

| Job | Runtime | Train result | Artifact gate |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v5_s11` | training completed on OUC GPU0 with exit `0`; remote `finished_at=2026-07-06T06:09:53+08:00` | best train-time eval was 380k reward `1026.66 +/- 2507.58`, length `3615.30 +/- 811.38`; final 400k train eval regressed to `-388.24 +/- 501.86`, length `3987.50 +/- 37.50` | `best_model.zip` + `vec_normalize.pkl` are aligned at `2026-07-06 05:58:58 +0800`; `final_model.zip` + `vec_normalize_final.pkl` are aligned at `2026-07-06 06:09:52 +0800`; no evaluation JSON or `episodes.tsv` yet |

Notes:

- The correct next gate is eval20 with plots from the aligned 380k `best_model.zip` + `vec_normalize.pkl`, not seed12/13 confirmation and not reward/curriculum editing.
- The final train eval is timeout-like, so eval20 termination distribution is essential before deciding whether v5 is a usable hard/FLS pilot or another reward/curriculum iteration is needed.
- Queue updated to `train_completed_pending_eval;train_exit=0;best_train_eval=380k_reward_1026.66_len_3615.30;final_train_eval=400k_reward_-388.24_len_3987.50;submit_eval20_with_plots`.

### 2026-07-06 06:13 +0800

Decision: `WAIT`

| Job | Runtime | Evidence |
| --- | --- | --- |
| `eval_wpn_hard_reward_reliability_v5_s11_sac` | submitted to OUC GPU0 as `go_20260706_061242_ouc-server_eval_wpn_hard_reward_reliability_v5_s11_sac`; remote synced to commit `ec7072e`; no `exit_code` yet | command evaluates the aligned 380k `best_model.zip` for `20` episodes with seed `41`, `--save-plots`, and run dir `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_reliability_v5_sac_seed11_20260706_022606`; startup log auto-detected `vec_normalize.pkl` and saved the initial state PNG |

Notes:

- Eval20 is the required gate before seed12/13 confirmation or reward/curriculum edits.
- Queue updated to `eval20_running;remote_eval=go_20260706_061242_ouc-server_eval_wpn_hard_reward_reliability_v5_s11_sac;eval20_started_seed41_n20_save_plots;vecnormalize_loaded=true`.

### 2026-07-06 06:20 +0800

Decision: `INSPECT` / pilot fail

| Job | Runtime | Eval20 result | Evidence |
| --- | --- | --- | --- |
| `eval_wpn_hard_reward_reliability_v5_s11_sac` | completed on OUC GPU0 with exit `0`; finished at `2026-07-06T06:17:59+08:00` | `1/20` success (`0.05`), mean reward `370.28 +/- 1258.74`, mean length `3173.15`; termination counts `max_steps_exceeded=14`, `attitude_exceeded=5`, `success=1` | `success_source=termination.success`; `vec_normalize_loaded=true` for all episodes; `evaluation.json`, `episodes.tsv`, `metrics/results_summary.json`, `evaluations/evaluation.json`, and `101` PNG plots synced locally |

Notes:

- v5 does not pass the `success_rate>=0.80` pilot gate, so do not launch seed12/13 confirmation.
- The single success (episode 9, seed `49`, reward `5506.79`, length `2305`) shows the task is reachable, but reliability is poor.
- High-reward failures still exist, including episode 20 (`attitude_exceeded`, reward `792.92`, length `2305`), so reward/success mismatch remains a real risk.
- Visual evidence manifest: `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_reliability_v5_sac_seed11_20260706_022606/evaluations/media/visual_examples/visual_manifest.json`.
- Next action: design `hard_reward_reliability_v6` or a curriculum step from the observed failure split: reduce credit for high-reward failed trajectories, keep full-chain completion dominant, and penalize attitude-risk behavior before the hard attitude limit.
- Queue updated to `eval_completed_pilot_fail;eval20=1_20;failures=max_steps_14_attitude_exceeded_5;success_source=termination.success;vecnormalize_loaded=true;visual_evidence_generated_101_png`.

### 2026-07-06 06:28 +0800

Decision: `CONTINUE` / submit v6 pilot after commit

| Item | Evidence |
| --- | --- |
| Config source | `waypoint_nav/trainability/hard_reward_reliability_v6` is loadable from `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v6.yaml`; training must use `--scenario waypoint_nav/trainability/hard_reward_reliability_v6`. |
| Waypoint count | `n_waypoints=4`, so `WaypointNavEnv` uses one spawn point plus three target legs. This remains a hard/FLS mainline scenario, not a two-waypoint diagnostic. |
| Task semantics | Same hard semantics as `waypoint_nav/trainability/hard`: rough current, complex terrain, sparse moving obstacles, FLS enabled, `max_steps=4000`, `waypoint_threshold=7m`. |
| Change surface | Reward weights/configs only: reduce partial/high-reward failed-trajectory credit, keep full-chain completion dominant, and restore stronger stability/control regularization after v5 failed with `14/20` max-step and `5/20` attitude failures. |
| Local validation | `tests/integration/test_config_preset_contracts.py -m "not slow"` passed `192` tests; `validate_env.py --config waypoint_nav/trainability/hard_reward_reliability_v6 --episodes 20 --verbose` passed with mean random reward `-3460.53 +/- 483.21`, all episodes stable to `4000` steps, and no NaN/crash. |

Notes:

- Two-waypoint presets remain diagnostic only; no new `n_waypoints=2` job should be launched or promoted as model evidence.
- The next remote command should warm-start SAC from the v5 best checkpoint and keep environment selection entirely in the config scenario.
- Queue appended `pilot_hard_reward_reliability_v6_s11` with env validation id `2026-07-06_hard_reward_reliability_v6_validation_pass`.

### 2026-07-06 06:31 +0800

Decision: `WAIT`

| Job | Runtime | Startup evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | submitted to OUC GPU1 as `go_20260706_063033_ouc-server_wpn_hard_reward_reliability_v6_s11_sac`; remote synced to commit `67fd4e3`; status is `running` | command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v6`; startup log shows SAC with 45-dim observations and 3-dim actions, `VecNormalize normalize_obs=True normalize_reward=False`, warm-start from v5 `best_model.zip`, and result output `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v6_sac_seed11_20260706_063038` | python process is alive and CPU-active; result layout has `RUN_CONTEXT.json`, `RUN_NOTE.md`, `commands.sh`, `config/env_preset.yaml`, and `config/resolved_env.yaml`; no Traceback/OOM/Killed/NaN/Inf evidence in startup tail |

Notes:

- Monitor verdict is `WAIT`: startup is healthy but no rollout/eval checkpoint has been printed yet.
- The run is still config-selected from `gym_ocean/config/waypoint_nav/`; no two-waypoint diagnostic was launched.
- Queue updated to `running;remote_run=go_20260706_063033_ouc-server_wpn_hard_reward_reliability_v6_s11_sac;remote_head=67fd4e3;startup_healthy;run_context_scenario_verified;vecnormalize_enabled;warmstart_from_v5_best;gpu=1`.

### 2026-07-06 06:34 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; remote run status remains `running` | first train-time eval at 10k: reward `-721.04 +/- 737.77`, episode length `1417.80 +/- 1377.18`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 06:33 +0800` | log mtime is fresh (`06:33:58 +0800`); no Traceback/OOM/Killed/NaN/Inf evidence; result layout and VecNormalize contract files are present |

Notes:

- 10k is very early, but the reward/length signal is not worse than the v6 random rollout baseline and the run is making progress.
- This is not eval20 success evidence; continue to full 400k before judging the pilot or launching confirmation.
- Queue updated to `latest_train_eval=10k_reward_-721.04_len_1417.80;best_refreshed_10k;vecnormalize_aligned_with_10k_best;runtime_clean`.

### 2026-07-06 06:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process remains CPU-active; latest visible rollout passed `21019/400000` | 20k train-time eval reward `-1338.06 +/- 1126.54`, length `2452.00 +/- 1555.55`; current best remains the 10k checkpoint/statistics pair (`best_model.zip` + `vec_normalize.pkl`) | log is still advancing; no Traceback/OOM/Killed/NaN/Inf evidence in tail; no final model or eval20 artifacts yet |

Notes:

- 20k is worse than the 10k best and the episode length is longer, but this is still an early volatile phase after v5 warm-start and reward reshaping.
- Continue to full 400k; do not stop, launch confirmation, or change reward from this early train-time eval alone.
- Queue updated to `latest_train_eval=20k_reward_-1338.06_len_2452.00;best_refreshed_10k;vecnormalize_aligned_with_10k_best;20k_below_best_early_volatility;runtime_clean`.

### 2026-07-06 06:42 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; latest visible rollout passed `33664/400000` | 30k train-time eval reward `-397.18 +/- 435.26`, length `1189.50 +/- 1205.36`; this is a new train-time best and refreshed the aligned `best_model.zip` + `vec_normalize.pkl` checkpoint/statistics pair | log continues to advance; no Traceback/OOM/Killed/NaN/Inf evidence; no final model or eval20 artifacts yet |

Notes:

- 30k is a positive early signal relative to 10k/20k and much better than random rollout, but it is still not success evidence.
- Continue to full 400k and run eval20 with success-source/termination evidence before judging the pilot or launching seed12/13 confirmation.
- Queue updated to `latest_train_eval=30k_reward_-397.18_len_1189.50;best_refreshed_30k;vecnormalize_aligned_with_30k_best;30k_new_best_still_not_eval20_success;runtime_clean`.

### 2026-07-06 06:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; latest visible rollout passed `42975/400000` | 40k train-time eval reward `-1515.65 +/- 756.90`, length `3088.90 +/- 1251.71`; this is below the 30k best, so the aligned 30k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log continues to advance; no Traceback/OOM/Killed/NaN/Inf evidence; no final model or eval20 artifacts yet |

Notes:

- 40k regressed relative to 30k, but this is still early training volatility and not enough evidence to change reward or stop.
- Continue to full 400k before eval20, confirmation, or further reward/curriculum edits.
- Queue updated to `latest_train_eval=40k_reward_-1515.65_len_3088.90;best_refreshed_30k;vecnormalize_aligned_with_30k_best;40k_below_best_early_volatility;runtime_clean`.

### 2026-07-06 06:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; latest visible rollout passed `50914/400000` | 50k train-time eval reward `-1033.39 +/- 867.19`, length `2144.60 +/- 1048.41`; better than 40k but still below the 30k best, so the aligned 30k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | python process is CPU-active; log continues to advance; no Traceback/OOM/Killed/NaN/Inf evidence; no final model or eval20 artifacts yet |

Notes:

- 50k partially recovers from 40k but does not refresh best. This is still early, noisy train-time evaluation, not success evidence.
- Continue to full 400k; do not change reward or launch confirmation before eval20 success-source and termination evidence.
- Queue updated to `latest_train_eval=50k_reward_-1033.39_len_2144.60;best_refreshed_30k;vecnormalize_aligned_with_30k_best;50k_below_best_but_better_than_40k;runtime_clean`.

### 2026-07-06 06:56 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; latest visible eval at `60000/400000` | 60k train-time eval reward `-1073.56 +/- 828.31`, length `2549.60 +/- 1466.99`; still below the 30k best and close to 50k, so the aligned 30k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log continues to advance; no Traceback/OOM/Killed/NaN/Inf evidence; no final model or eval20 artifacts yet |

Notes:

- 60k does not improve on the current best, but runtime remains clean and this is still an early portion of the 400k pilot.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=60k_reward_-1073.56_len_2549.60;best_refreshed_30k;vecnormalize_aligned_with_30k_best;60k_below_best_similar_to_50k;runtime_clean`.

### 2026-07-06 07:01 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; latest visible rollout passed `72194/400000` | 70k train-time eval reward `-1222.74 +/- 197.55`, length `3546.70 +/- 928.43`; below 30k best and longer than 50k/60k, so the aligned 30k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | python process is CPU-active; log continues to advance; no Traceback/OOM/Killed/NaN/Inf evidence; no final model or eval20 artifacts yet |

Notes:

- 70k is worse than 50k/60k and still not success evidence, but this is not a runtime failure.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=70k_reward_-1222.74_len_3546.70;best_refreshed_30k;vecnormalize_aligned_with_30k_best;70k_below_best_longer_episodes;runtime_clean`.

### 2026-07-06 07:07 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible rollout passed `85118/400000` | 80k train-time eval reward `-1140.67 +/- 638.59`, length `3388.40 +/- 1283.46`; still below the 30k best, so the aligned 30k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 80k remains a long-episode, below-best checkpoint. This is a quality warning to keep watching, but not a stop condition while runtime is clean and the 400k pilot is still early.
- The active run is still config-driven through `--scenario waypoint_nav/trainability/hard_reward_reliability_v6`; its run snapshot points to `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v6.yaml` with `n_waypoints=4`, so it is not a two-waypoint diagnostic.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=80k_reward_-1140.67_len_3388.40;best_refreshed_30k;vecnormalize_aligned_with_30k_best;80k_below_best_long_episodes;runtime_clean`.

### 2026-07-06 07:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible rollout passed `91141/400000` | 90k train-time eval reward `-116.52 +/- 369.30`, length `1360.00 +/- 1138.99`; this is a new train-time best and refreshed the aligned `best_model.zip` + `vec_normalize.pkl` pair at `2026-07-06 07:07:35 +0800` | log remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 90k is a real positive training signal and materially better than the prior 30k best, but it is still train-time eval only.
- Continue to full 400k, then run eval20 with success source, termination reasons, VecNormalize-loaded evidence, and visualization before deciding whether to launch seed12/13 confirmation.
- Queue updated to `latest_train_eval=90k_reward_-116.52_len_1360.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;90k_new_best_still_not_eval20_success;runtime_clean`.

### 2026-07-06 07:12 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible eval at `100000/400000` | 100k train-time eval reward `-437.72 +/- 628.19`, length `2127.40 +/- 1138.05`; this is below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 100k regressed from the 90k train-time best but remains much better than the 70k/80k trough; this is training variance, not a runtime failure.
- `best_model.zip` and `vec_normalize.pkl` still have matching `2026-07-06 07:07:35 +0800` timestamps from the 90k refresh.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=100k_reward_-437.72_len_2127.40;best_refreshed_90k;vecnormalize_aligned_with_90k_best;100k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:16 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible eval at `110000/400000` | 110k train-time eval reward `-792.79 +/- 1132.96`, length `2260.80 +/- 1293.12`; below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 110k is another below-best, high-variance train-time eval. It does not justify stopping or reward edits while the run is healthy and only about 27.5% through the 400k budget.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=110k_reward_-792.79_len_2260.80;best_refreshed_90k;vecnormalize_aligned_with_90k_best;110k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:21 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible rollout passed `126896/400000` | 120k train-time eval reward `-375.92 +/- 491.50`, length `2372.10 +/- 1225.99`; below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 120k is better than 110k but still below the 90k train-time best and has long episodes; this is not enough evidence to stop or edit reward.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=120k_reward_-375.92_len_2372.10;best_refreshed_90k;vecnormalize_aligned_with_90k_best;120k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible rollout passed `133287/400000` | 130k train-time eval reward `-767.04 +/- 759.51`, length `2657.10 +/- 1467.38`; below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 130k regressed relative to 120k and did not refresh best; the episode length is still long, so this remains an unfinished pilot signal, not eval success evidence.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=130k_reward_-767.04_len_2657.10;best_refreshed_90k;vecnormalize_aligned_with_90k_best;130k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:29 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active; latest visible eval at `140000/400000` | 140k train-time eval reward `-821.30 +/- 529.81`, length `3669.80 +/- 934.04`; below the 90k best and near max episode length, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log remains fresh; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 140k is a long-episode below-best eval and suggests timeout-like behavior in this phase, but the run is healthy and only 35% through the 400k budget.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=140k_reward_-821.30_len_3669.80;best_refreshed_90k;vecnormalize_aligned_with_90k_best;140k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 07:36 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible rollout passed `159592/400000` | 150k train-time eval reward `-680.02 +/- 637.01`, length `2984.50 +/- 1435.22`; below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 07:35:38 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 150k improves over 140k but remains below the 90k train-time best and still has long episodes; this is not a stop condition while runtime is healthy.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=150k_reward_-680.02_len_2984.50;best_refreshed_90k;vecnormalize_aligned_with_90k_best;150k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:38 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `160000/400000` | 160k train-time eval reward `-914.56 +/- 475.06`, length `3781.80 +/- 654.60`; below the 90k best and close to `max_steps=4000`, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 07:38:17 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 160k regressed from 150k and looks timeout-like, but this is still train-time eval on a healthy run, not completed eval20 evidence.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=160k_reward_-914.56_len_3781.80;best_refreshed_90k;vecnormalize_aligned_with_90k_best;160k_below_90k_best_near_timeout_continue;runtime_clean`.

### 2026-07-06 07:43 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `170000/400000` | 170k train-time eval reward `-558.37 +/- 475.41`, length `3064.70 +/- 1149.50`; better than 160k but still below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 07:42:49 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 170k recovers from the 160k trough but still has long episodes and does not refresh best; this is normal train-time variance, not a reason to stop or edit reward mid-run.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=170k_reward_-558.37_len_3064.70;best_refreshed_90k;vecnormalize_aligned_with_90k_best;170k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:47 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `180000/400000` | 180k train-time eval reward `-757.51 +/- 627.35`, length `3292.50 +/- 1105.20`; below the 90k best and episode length remains long, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 07:47:16 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 180k regressed from 170k and remains long-episode train-time evidence, but the run is healthy and still short of the 400k budget.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=180k_reward_-757.51_len_3292.50;best_refreshed_90k;vecnormalize_aligned_with_90k_best;180k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 07:52 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `190000/400000` | 190k train-time eval reward `-483.68 +/- 353.97`, length `3134.90 +/- 1215.73`; better than 180k but still below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 07:51:37 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 190k is a partial recovery from 180k but remains long-episode train-time evidence, not a completed eval20 success signal.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=190k_reward_-483.68_len_3134.90;best_refreshed_90k;vecnormalize_aligned_with_90k_best;190k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 07:58 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `200000/400000` | 200k train-time eval reward `-402.43 +/- 432.22`, length `2618.50 +/- 1533.39`; better than 190k but still below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 07:57:53 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 200k continues the partial recovery from 180k/190k but remains train-time evidence, not eval20 success evidence.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=200k_reward_-402.43_len_2618.50;best_refreshed_90k;vecnormalize_aligned_with_90k_best;200k_below_90k_best_continue;runtime_clean`.

### 2026-07-06 08:00 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `210000/400000` | 210k train-time eval reward `-766.14 +/- 614.81`, length `3389.60 +/- 1220.86`; this regressed from 200k and remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:00:09 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 210k returns to long-episode, below-best behavior. This is a training-quality warning to keep watching, not a runtime stop condition.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=210k_reward_-766.14_len_3389.60;best_refreshed_90k;vecnormalize_aligned_with_90k_best;210k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 08:05 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `220000/400000` and rollout has advanced past `221813` | 220k train-time eval reward `-670.45 +/- 502.31`, length `3202.20 +/- 1323.95`; slightly better than 210k but still below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:04:58 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 220k is a modest recovery from 210k, but episodes remain long and this is still train-time evidence only.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=220k_reward_-670.45_len_3202.20;best_refreshed_90k;vecnormalize_aligned_with_90k_best;220k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 08:11 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `230000/400000` and rollout has advanced past `233868` | 230k train-time eval reward `-659.95 +/- 334.93`, length `3420.20 +/- 1160.64`; nearly flat versus 220k and still below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:10:25 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 230k confirms the long-episode behavior is persisting; this is still train-time evidence, not eval20 success evidence.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=230k_reward_-659.95_len_3420.20;best_refreshed_90k;vecnormalize_aligned_with_90k_best;230k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 08:15 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `240000/400000` | 240k train-time eval reward `-586.67 +/- 463.91`, length `3295.90 +/- 1095.98`; this is a small recovery versus 230k but still below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:14:22 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 240k improves modestly from 230k, but the long-episode pattern remains and this is still train-time evidence only.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Queue updated to `latest_train_eval=240k_reward_-586.67_len_3295.90;best_refreshed_90k;vecnormalize_aligned_with_90k_best;240k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 08:20 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `250000/400000` | 250k train-time eval reward `-838.88 +/- 302.32`, length `4000.00 +/- 0.00`; this is a timeout-like regression and remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:19:38 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 250k is the clearest timeout-like train-time eval so far because every eval episode reached `max_steps=4000`.
- This is a training-quality warning, not a runtime stop condition; the run remains healthy and the 400k pilot budget should finish before eval20 or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=250k_reward_-838.88_len_4000.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;250k_below_90k_best_timeout_continue;runtime_clean`.

### 2026-07-06 08:26 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `260000/400000` | 260k train-time eval reward `-763.18 +/- 524.68`, length `3724.00 +/- 828.00`; this recovers slightly from the 250k timeout point but remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:24:22 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 260k is still a long-episode train-time eval and does not change the candidate checkpoint.
- Runtime is healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=260k_reward_-763.18_len_3724.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;260k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 08:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `270000/400000` | 270k train-time eval reward `-557.39 +/- 258.41`, length `4000.00 +/- 0.00`; this improves reward versus 260k but is still a timeout eval and remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:29:44 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 270k reward recovered, but every eval episode still hit `max_steps=4000`; treat this as a training-quality warning rather than success evidence.
- Runtime remains healthy and should continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=270k_reward_-557.39_len_4000.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;270k_below_90k_best_timeout_continue;runtime_clean`.

### 2026-07-06 08:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `280000/400000` | 280k train-time eval reward `-856.36 +/- 486.08`, length `3912.10 +/- 263.70`; this regresses from 270k and remains near timeout, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:35:03 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 280k confirms the post-90k policy is still dominated by long/timeout-like eval episodes; this remains training-quality evidence only.
- The transient `Connection closed` during the long wait was not persistent: a short retry immediately succeeded, the Python process was active, and the log had advanced to 280k.
- Continue to full 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=280k_reward_-856.36_len_3912.10;best_refreshed_90k;vecnormalize_aligned_with_90k_best;280k_below_90k_best_near_timeout_continue;runtime_clean`.

### 2026-07-06 08:40 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `290000/400000` | 290k train-time eval reward `-724.09 +/- 399.04`, length `3658.60 +/- 1024.20`; this recovers from 280k but remains below the 90k best with long episodes, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:40:12 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 290k is a modest recovery from 280k, but the long-episode pattern persists and this is still train-time evidence only.
- Runtime is healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=290k_reward_-724.09_len_3658.60;best_refreshed_90k;vecnormalize_aligned_with_90k_best;290k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 08:48 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `300000/400000` | 300k train-time eval reward `-781.09 +/- 212.75`, length `4000.00 +/- 0.00`; this is another timeout eval and remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:45:37 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 300k confirms the post-90k policy is still dominated by timeout-like eval episodes; this is training-quality warning evidence only.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=300k_reward_-781.09_len_4000.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;300k_below_90k_best_timeout_continue;runtime_clean`.

### 2026-07-06 08:53 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `310000/400000` and rollout has advanced to `311356` | 310k train-time eval reward `-663.68 +/- 317.74`, length `4000.00 +/- 0.00`; reward recovers from 300k but all eval episodes still hit timeout, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:51:22 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 310k is still timeout dominated despite better reward than 300k; it does not change the candidate checkpoint.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=310k_reward_-663.68_len_4000.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;310k_below_90k_best_timeout_continue;runtime_clean`.

### 2026-07-06 08:59 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `320000/400000` and rollout has advanced to `324815` | 320k train-time eval reward `-724.62 +/- 269.74`, length `3903.40 +/- 289.80`; this regresses from 310k and remains near timeout, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 08:57:30 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 320k is still long-episode train-time evidence and does not change the candidate checkpoint.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=320k_reward_-724.62_len_3903.40;best_refreshed_90k;vecnormalize_aligned_with_90k_best;320k_below_90k_best_near_timeout_continue;runtime_clean`.

### 2026-07-06 09:05 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `330000/400000` and rollout has advanced to `338938` | 330k train-time eval reward `-557.95 +/- 405.24`, length `4000.00 +/- 0.00`; reward recovers from 320k but all eval episodes still hit timeout, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:04:04 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 330k is another timeout eval despite the better mean reward, so it remains training-quality warning evidence rather than success evidence.
- Runtime remains healthy and close to the next eval point; continue to 400k before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=330k_reward_-557.95_len_4000.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;330k_below_90k_best_timeout_continue;runtime_clean`.

### 2026-07-06 09:12 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `340000/400000` | 340k train-time eval reward `-631.16 +/- 339.65`, length `4000.00 +/- 0.00`; this remains below the 90k best and all eval episodes hit timeout, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:07:20 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 340k continues the post-90k timeout-dominated pattern; it is useful training-quality evidence but does not change the candidate checkpoint.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=340k_reward_-631.16_len_4000.00;best_refreshed_90k;vecnormalize_aligned_with_90k_best;340k_below_90k_best_timeout_continue;runtime_clean`.

### 2026-07-06 09:14 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `350000/400000` | 350k train-time eval reward `-828.54 +/- 429.41`, length `3632.40 +/- 767.29`; this regresses from 340k and remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:12:38 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 350k is still a long-episode train-time eval and does not change the candidate checkpoint.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=350k_reward_-828.54_len_3632.40;best_refreshed_90k;vecnormalize_aligned_with_90k_best;350k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 09:19 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `360000/400000` | 360k train-time eval reward `-1090.12 +/- 605.66`, length `3605.30 +/- 1184.10`; this is below the 90k best and still long-episode dominated, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:17:52 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 360k is a regression from 350k and keeps the post-90k pattern: train-time reward can move, but episode length remains far from reliable completion.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=360k_reward_-1090.12_len_3605.30;best_refreshed_90k;vecnormalize_aligned_with_90k_best;360k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 09:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `370000/400000` and rollout has advanced to `370938` | 370k train-time eval reward `-881.63 +/- 643.51`, length `3928.70 +/- 213.90`; this improves from 360k reward but is near timeout and remains below the 90k best, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:23:18 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 370k remains near-timeout train-time evidence; it does not change the candidate checkpoint or justify early reward edits.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=370k_reward_-881.63_len_3928.70;best_refreshed_90k;vecnormalize_aligned_with_90k_best;370k_below_90k_best_near_timeout_continue;runtime_clean`.

### 2026-07-06 09:30 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `380000/400000` and rollout has advanced to `383583` | 380k train-time eval reward `-650.88 +/- 400.15`, length `3541.30 +/- 1178.88`; this improves from 370k reward but remains below the 90k best with long episodes, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:28:34 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 380k is still long-episode train-time evidence and does not change the candidate checkpoint.
- Runtime remains healthy; continue to the planned 400k budget before eval20, seed12/13 confirmation, or reward/curriculum edits.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=380k_reward_-650.88_len_3541.30;best_refreshed_90k;vecnormalize_aligned_with_90k_best;380k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 09:33 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `390000/400000` | 390k train-time eval reward `-1041.31 +/- 321.24`, length `3759.90 +/- 480.52`; this regresses from 380k and remains below the 90k best with long episodes, so the aligned 90k `best_model.zip` + `vec_normalize.pkl` pair remains the eval20 candidate | log mtime is fresh at `2026-07-06 09:32:32 +0800`; no Traceback/OOM/Killed/NaN/Inf/Error/Exception evidence; no final model or eval20 artifacts yet |

Notes:

- 390k keeps the long-episode pattern and does not change the candidate checkpoint.
- Runtime remains healthy and is close to the planned `400000` budget; wait for final model / `vec_normalize_final.pkl`, then run eval20 with visual evidence.
- Current best remains the 90k checkpoint/statistics pair, with matched `best_model.zip` and `vec_normalize.pkl` timestamps at `2026-07-06 07:07:35 +0800`.
- Queue updated to `latest_train_eval=390k_reward_-1041.31_len_3759.90;best_refreshed_90k;vecnormalize_aligned_with_90k_best;390k_below_90k_best_long_episode_continue;runtime_clean`.

### 2026-07-06 09:45 +0800

Decision: `INSPECT` / `eval_completed_pilot_fail`

| Job | Runtime | Evaluation evidence | Verdict |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v6_s11` | training completed on OUC GPU1 with `exit_code=0`; `final_model.zip` and `vec_normalize_final.pkl` were written together at `2026-07-06 09:37:29 +0800`; eval20 completed as `go_20260706_093907_ouc-server_eval_wpn_hard_reward_reliability_v6_s11_sac` | eval used `best_model.zip` from the 90k checkpoint with aligned `vec_normalize.pkl`; `success_rate=0.0` over 20 episodes, mean reward `-297.26 +/- 627.44`, mean length `1470.85`; failures split `attitude_exceeded=17`, `max_steps_exceeded=3`; success source is `termination.success` for all episodes; `vec_normalize_loaded=true` for all episodes | pilot failed the `success_rate>=0.80_eval20_then_confirm_s12_s13` gate; do not launch seed12/seed13 confirmation from v6 |

Notes:

- The active scenario was config-driven through `--scenario waypoint_nav/trainability/hard_reward_reliability_v6`, with run snapshots pointing to `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v6.yaml`; `n_waypoints=4`, target legs `3`, FLS enabled. This remains valid hard-setting evidence, not a two-waypoint diagnostic.
- Train-time best was still the 90k checkpoint (`-116.52 +/- 369.30`, length `1360.00 +/- 1138.99`); late training regressed toward long episodes (`400k` train-time eval `-867.34 +/- 478.64`, length `3999.20 +/- 2.40`).
- Visual evidence was synchronized locally under `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_reliability_v6_sac_seed11_20260706_063038/evaluations/media/`; representative examples are indexed by `visual_examples/visual_manifest.json` and summarized in `visual_examples/VISUAL_EVIDENCE.md`.
- Representative visual examples were re-rendered after fixing the Matplotlib waypoint overlay path (`WaypointNavEnv.waypoints` + waypoint-aware 3D axis framing), so the 3D trajectory plots show the green waypoint chain as well as the policy trajectory.
- Failure type: `rl_evaluation` + `training`. v6 reduced the v5 timeout dominance but shifted the dominant failure to attitude instability. The next aligned action is a v7 reward/curriculum iteration focused on startup attitude stability and depth/control regularization, not simplifying to two waypoints.
- Queue updated to `eval_completed_pilot_fail;eval20=0_20;failures=attitude_exceeded_17_max_steps_3;success_source=termination.success;vecnormalize_loaded=true;visual_evidence_generated_101_png_plus_manifest;waypoint_overlay_verified_after_visualization_fix;do_not_confirm_s12_s13;next_iterate_stability_reward_or_curriculum_v7`.

### 2026-07-06 09:55 +0800

Decision: `CONTINUE` / prepare v7 pilot

| Item | Evidence |
| --- | --- |
| New scenario | Added `waypoint_nav/trainability/hard_reward_reliability_v7`, backed by `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v7.yaml`; matrix files list it as a hard 4-waypoint reward ablation with unchanged task semantics. |
| Reward hypothesis | v7 keeps the hard scenario but lowers partial/dense credit and makes stability/control more important than v6. The first v7 draft was too punitive in random rollout, so penalty scale was reduced before declaring it train-ready. |
| Validation | `conda run -n auv pytest tests/integration/test_config_preset_contracts.py -m "not slow"` passed `194` tests. `conda run -n auv python algorithms/baseline/validate_env.py --config waypoint_nav/trainability/hard_reward_reliability_v7 --episodes 20 --verbose` passed: mean reward `-3743.34 +/- 476.81`, mean step reward `-0.9358`, 20/20 episodes stable to `4000`, no NaN/crash, validator verdict `PASSED`. |
| Queue | Added `pilot_hard_reward_reliability_v7_s11` with env validation id `2026-07-06_hard_reward_reliability_v7_validation_pass`; planned warm-start is v5 best, not v6 best, because v6's eval failure is attitude-dominated. |

Next action:

- Commit/push the v7 config + queue/docs update, then submit the v7 pilot to `ouc-server` using Git-only remote sync.
- Command shape after commit:
  `python algorithms/baseline/drl/train.py --scenario waypoint_nav/trainability/hard_reward_reliability_v7 --algo sac --timesteps 400000 --n-envs 1 --seed 11 --config algorithms/baseline/drl/configs/sac.yaml --pretrained algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v5_sac_seed11_20260706_022606/best_model.zip --pretrained-lr 0.00003 --env-validation-id 2026-07-06_hard_reward_reliability_v7_validation_pass`

### 2026-07-06 09:58 +0800

Decision: `CONTINUE`

| Job | Runtime | Startup evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | submitted to OUC GPU1 as `go_20260706_095636_ouc-server_wpn_hard_reward_reliability_v7_s11_sac`; remote synced to commit `25a0615` | command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`; startup log shows SAC with 45-dim observations and 3-dim actions, `VecNormalize normalize_obs=True normalize_reward=False`, warm-start from v5 `best_model.zip`, LR `0.00003`, and output `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v7_sac_seed11_20260706_095640` | tmux session exists; no Traceback/OOM/Killed/NaN/Inf evidence in startup tail; wait for first train-time eval |

Notes:

- This run remains a 4-waypoint hard configuration selected from `gym_ocean/config/waypoint_nav`, not a two-waypoint diagnostic.
- Queue updated to `running;remote_run=go_20260706_095636_ouc-server_wpn_hard_reward_reliability_v7_s11_sac;output=algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v7_sac_seed11_20260706_095640;remote_head=25a0615;startup_healthy;vecnormalize_enabled;gpu=1;monitor_first_eval`.

### 2026-07-06 10:02 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | running on OUC GPU1; python process is CPU-active; first train-time eval completed at `10000/400000` | 10k train-time eval reward `-2249.95 +/- 872.19`, length `3582.70 +/- 728.90`; `best_model.zip` and `vec_normalize.pkl` were saved together at `2026-07-06 10:01:33 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; early signal is conservative/long-episode, but this is expected for a stability-first reward draft and not a stop condition |

Notes:

- 10k v7 is weaker than v6's 10k reward, but v7 intentionally lowers dense/partial credit. Do not compare early reward directly without eval20 termination distribution.
- Continue to planned budget; next useful check is whether later evals reduce attitude failures or recover progress without returning to high-reward failed trajectories.
- Queue updated to `latest_train_eval=10k_reward_-2249.95_len_3582.70;best_refreshed_10k;vecnormalize_aligned_with_10k_best;early_signal_conservative_long_episode_continue`.

### 2026-07-06 10:08 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | running on OUC GPU1; python process is CPU-active at about `100%`; latest visible eval at `20000/400000` | 20k train-time eval reward `-1664.25 +/- 670.01`, length `3314.90 +/- 1210.32`; this improves from 10k and refreshes `best_model.zip` + `vec_normalize.pkl` together at `2026-07-06 10:06:35 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; still long-episode dominated, so keep running rather than changing reward early |

Notes:

- The command is config-driven: `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`; the local scenario file is `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v7.yaml`.
- This scenario has `task_config.n_waypoints=4`, i.e. three target legs after the spawn waypoint, with FLS enabled, rough current and complex terrain. It is not a two-waypoint diagnostic.
- Queue updated to `latest_train_eval=20k_reward_-1664.25_len_3314.90;best_refreshed_20k;vecnormalize_aligned_with_20k_best;early_signal_improving_but_still_long_episode_continue`.

### 2026-07-06 10:12 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | running on OUC GPU1; python process remains CPU-active at about `100%`; latest eval at `30000/400000` | 30k train-time eval reward `-1502.24 +/- 679.86`, length `3505.60 +/- 1190.13`; reward improved again, but episode length is still long; `best_model.zip` and `vec_normalize.pkl` were saved together at `2026-07-06 10:11:58 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; continue to collect later eval points before deciding whether the reward still over-penalizes progress |

Notes:

- The 10k -> 20k -> 30k reward trend is monotonic (`-2249.95` -> `-1664.25` -> `-1502.24`), but the long episodes mean this is not yet useful-model evidence.
- Keep v7 running to planned budget unless a clear runtime failure, NaN/Inf, stale log, or repeated no-progress plateau appears.
- Queue updated to `latest_train_eval=30k_reward_-1502.24_len_3505.60;best_refreshed_30k;vecnormalize_aligned_with_30k_best;early_signal_improving_but_still_long_episode_continue`.

### 2026-07-06 10:16 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | still running on OUC GPU1; python process remains CPU-active at about `100%`; latest visible eval remains `30000/400000` | no new eval beyond the 30k checkpoint; `run.log` mtime is `2026-07-06 10:11:59 +0800`; best model and `vec_normalize.pkl` remain the aligned 30k pair from `2026-07-06 10:11:58 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; this is a wait window between eval points, not a stop condition |

Notes:

- Continue waiting for the next scheduled train-time eval before changing reward or launching confirmation.
- Current best remains the 30k checkpoint/statistics pair; keep that pair aligned for later eval20 if no better checkpoint appears.

### 2026-07-06 10:18 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | still running on OUC GPU1; python process remains CPU-active at about `100%`; latest eval at `40000/400000` | 40k train-time eval reward `-1781.68 +/- 366.00`, length `3990.90 +/- 27.30`; this regresses from the 30k best and is near full episode length; current best model/statistics remain the aligned 30k pair from `2026-07-06 10:11:58 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; regression is a quality warning, not a stop condition by itself |

Notes:

- Continue to planned budget and wait for later evals before reward/curriculum changes; one bad train-time eval is not enough to classify persistent plateau.
- If later evals remain near full length without new best refreshes, classify as `training` + possible `rl_evaluation` risk and inspect reward/termination with visual eval after training completes.
- Queue updated to `latest_train_eval=40k_reward_-1781.68_len_3990.90;best_still_30k_reward_-1502.24_len_3505.60;vecnormalize_aligned_with_30k_best;early_warning_40k_full_length_regression_continue`.

### 2026-07-06 10:25 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | still running on OUC GPU1; python process remains CPU-active; latest eval at `50000/400000` | 50k train-time eval reward `-1684.91 +/- 328.22`, length `3956.90 +/- 129.30`; this is slightly better than 40k but still near full length and does not refresh best; current best model/statistics remain the aligned 30k pair from `2026-07-06 10:11:58 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; 40k/50k form an early long-episode plateau warning, not a runtime stop condition |

Notes:

- Continue to planned budget while watching whether later evals escape the near-full-length regime or refresh best.
- If 60k/70k remain near full length with no new best, classify as `training` plateau risk and prepare reward/curriculum diagnosis after the pilot finishes or a stronger stop signal appears.
- Queue updated to `latest_train_eval=50k_reward_-1684.91_len_3956.90;best_still_30k_reward_-1502.24_len_3505.60;vecnormalize_aligned_with_30k_best;early_warning_40k_50k_full_length_plateau_continue`.

### 2026-07-06 10:29 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | still running on OUC GPU1; python process remains CPU-active and rollout has advanced beyond `62071` steps | 60k train-time eval reward `-1744.03 +/- 442.54`, length `3929.80 +/- 210.60`; 40k/50k/60k are all near full length and none refresh best; current best model/statistics remain the aligned 30k pair from `2026-07-06 10:11:58 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; this is now an early `training` plateau warning, not a runtime stop condition |

Notes:

- Continue to planned budget for now, but treat 40k/50k/60k as a persistent long-episode warning rather than isolated noise.
- If 70k also remains near full length with no best refresh, prepare reward/curriculum diagnosis while still preserving the run for final eval evidence.
- Queue updated to `latest_train_eval=60k_reward_-1744.03_len_3929.80;best_still_30k_reward_-1502.24_len_3505.60;vecnormalize_aligned_with_30k_best;plateau_warning_40k_50k_60k_near_full_length_continue`.

### 2026-07-06 10:35 +0800

Decision: `CONTINUE`

| Job | Runtime | Latest evidence | Health |
| --- | --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | still running on OUC GPU1; python process remains CPU-active | 70k train-time eval reward `-1702.92 +/- 350.23`, length `3740.00 +/- 780.00`; this is slightly shorter than 40k/50k/60k but still long-episode dominated and does not refresh best; current best model/statistics remain the aligned 30k pair from `2026-07-06 10:11:58 +0800` | no Traceback/OOM/Killed/NaN/Inf evidence; plateau risk is now persistent enough to prepare the next reward/curriculum candidate while keeping this run alive |

Notes:

- The reward implementation is healthy at the structural level: `progress` is distance-delta, `time` is separate, `waypoint_bonus` and `success` are terminal events, and `reward_terms` expose weighted/raw components.
- Diagnosis from v5/v6/v7 comparison: v7 reduced progress, proximity, speed and partial waypoint credit while increasing stability/control effort pressure; the 40k-70k near-timeout pattern suggests arrival drive is now too weak, not that runtime or evaluator failed.
- Next candidate direction if v7 does not recover: restore moderate progress/waypoint/speed pressure, keep stability above v5 but below v7's effective dominance, and consider a staged curriculum from the same 4-waypoint hard semantics rather than loosening success/evaluator thresholds.
- Any v8 reward preset must get a fresh `env_validation_id` with random rollout 20 episodes before remote training.
- Queue updated to `latest_train_eval=70k_reward_-1702.92_len_3740.00;best_still_30k_reward_-1502.24_len_3505.60;vecnormalize_aligned_with_30k_best;plateau_warning_40k_50k_60k_70k_prepare_v8_reward_or_curriculum`.

### 2026-07-06 10:40 +0800

Decision: `CONTINUE` for v7, `READY_TO_QUEUE` for v8 after validation.

| Item | Evidence | Action |
| --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | Still running from `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`; 40k/50k/60k/70k evals remain long-episode dominated with no best refresh after 30k. | Keep v7 alive to preserve evidence; do not stop without runtime failure or stronger quality evidence. |
| `hard_reward_reliability_v8` config | New config is selected by `--scenario waypoint_nav/trainability/hard_reward_reliability_v8`; task semantics stay hard 4-waypoint / 3 target legs / rough current / complex terrain / FLS / sparse dynamic obstacles. | Queue as next reward-ablation pilot, not as a success/evaluator change. |
| Validation | `pytest tests/integration/test_config_preset_contracts.py -m "not slow"` passed `196`; random rollout 20 passed with mean reward `-3434.46 +/- 850.79` and mean step reward `-0.8586`. | Use env validation id `2026-07-06_hard_reward_reliability_v8_validation_pass` before any remote launch. |

Notes:

- v8 addresses the v7 plateau hypothesis by restoring moderate progress, waypoint, speed and proximity pressure while keeping stability/control regularization stronger than v5 and below v7's effective dominance.
- The launch command should continue to use config-driven environment selection only:

```bash
python algorithms/baseline/drl/train.py \
  --scenario waypoint_nav/trainability/hard_reward_reliability_v8 \
  --algo sac \
  --timesteps 400000 \
  --n-envs 1 \
  --seed 11 \
  --config algorithms/baseline/drl/configs/sac.yaml \
  --pretrained algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v5_sac_seed11_20260706_022606/best_model.zip \
  --pretrained-lr 0.00003 \
  --env-validation-id 2026-07-06_hard_reward_reliability_v8_validation_pass
```

### 2026-07-06 10:42 +0800

Decision: `CONTINUE` for v7; hold v8 as a validated backup candidate.

| Item | Evidence | Action |
| --- | --- | --- |
| `pilot_hard_reward_reliability_v7_s11` | 80k train-time eval improved to reward `-1349.58 +/- 695.64`, length `3002.90 +/- 1596.52`; `best_model.zip` and `vec_normalize.pkl` were refreshed together at `2026-07-06 10:39:09 +0800`. | Continue v7; do not launch v8 over it yet. |
| `hard_reward_reliability_v8` | Config and validation are ready, but its original trigger was the 40k-70k plateau warning. | Keep queued as `validated_pending_v7_decision_and_remote_slot`; launch only if v7's final eval20 fails or later evals return to persistent near-timeout. |
| Remote slots | `5090` still closes SSH; `2080ti` is free but not appropriate for a hard FLS 400k pilot; OUC has active jobs including v7 and terrain-following runs. | Wait for a suitable OUC/5090 slot before hard FLS training. |

Notes:

- The 80k recovery changes the decision from "prepare v8 because v7 is probably over-regularized" to "keep v8 ready, but let v7 finish."
- v8 remains useful because it is already config-validated and keeps the same hard 4-waypoint semantics, but launching it now would split evidence before v7's actual post-training eval.

### 2026-07-06 10:46 +0800

Decision: `CONTINUE` for v7; keep v8 validated but not launched.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running on OUC GPU1; process is CPU-active, `run.log` mtime is fresh, and `exit_code` is not written. | Continue monitoring; no STOP condition. |
| Train-time eval | Latest eval is 90k reward `-1746.03 +/- 1377.36`, length `3173.70 +/- 1303.57`; this regressed from the 80k best but remains shorter than the 40k-70k near-timeout band. | Treat as noisy continuation after 80k recovery, not a fresh failure. |
| Best/VecNormalize | Current best remains the 80k pair: reward `-1349.58 +/- 695.64`, length `3002.90 +/- 1596.52`; `best_model.zip` and `vec_normalize.pkl` were refreshed together at `2026-07-06 10:39:09 +0800`. | Best/statistics gate remains aligned. |
| Remote slots | OUC GPUs 0 and 3 look mostly idle, but `5090` and `2080ti` both close SSH; v7 has not reached post-training eval yet. | Do not launch v8 merely because an OUC slot is free; wait for v7 completion/eval20 or renewed persistent plateau. |

Notes:

- v7 is still a valid config-driven hard 4-waypoint run from `waypoint_nav/trainability/hard_reward_reliability_v7`.
- v8 remains the next reward candidate if v7 final eval20 fails or later training returns to long-episode plateau, but it should not replace the current run before v7 produces evaluable evidence.

### 2026-07-06 10:49 +0800

Decision: `CONTINUE` for v7; quality warning after 80k recovery, but no STOP.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running; process is CPU-active, `run.log` mtime is `2026-07-06 10:49:16 +0800`, and `exit_code` is not written. | Continue monitoring. |
| Train-time eval | 100k eval reward `-1812.52 +/- 630.43`, length `3631.50 +/- 1105.50`; 90k and 100k both regressed after the 80k best. | Mark as quality warning, not STOP; wait for more eval points or final eval evidence. |
| Best/VecNormalize | Best remains 80k reward `-1349.58 +/- 695.64`, length `3002.90 +/- 1596.52`; `best_model.zip` and `vec_normalize.pkl` timestamps remain aligned at `2026-07-06 10:39:09 +0800`. | Keep 80k best pair as current evaluation candidate if no later best appears. |
| v8 decision | v8 is validated and queued, but v7 is still running with a usable 80k best. | Do not launch v8 yet; use it only after v7 final eval20 fails or regression persists strongly through later checkpoints. |

Notes:

- This is still a config-driven hard 4-waypoint run, not a two-waypoint diagnostic.
- No Traceback/OOM/Killed/NaN/Inf evidence was found in the monitored log excerpt.

### 2026-07-06 10:57 +0800

Decision: `CONTINUE` for v7; keep v8 as validated backup.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running and CPU-active; `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 110k eval reward `-1611.85 +/- 661.22`, length `3676.80 +/- 674.02`; reward is better than 100k but still does not refresh the 80k best and episode length remains long. | Keep as quality warning, not failure. |
| Best/VecNormalize | Best remains 80k reward `-1349.58 +/- 695.64`, length `3002.90 +/- 1596.52`; `best_model.zip` and `vec_normalize.pkl` timestamps remain aligned at `2026-07-06 10:39:09 +0800`. | Use the 80k best pair for eval20 if no later best appears. |
| v8 decision | v8 is already validated but v7 has not completed and still has a usable 80k best. | Do not launch v8 until v7 final eval20 fails or later checkpoints show stronger persistent degradation. |

Notes:

- 90k/100k/110k after the 80k best show no new best refresh; this is a training-quality warning.
- The run remains a valid config-driven hard 4-waypoint task from `waypoint_nav/trainability/hard_reward_reliability_v7`.

### 2026-07-06 11:00 +0800

Decision: `CONTINUE` for v7; quality warning eased by a new 120k best.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running and CPU-active; `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 120k eval reward `-1205.58 +/- 531.92`, length `3403.90 +/- 1050.77`; this refreshes the train-time best after the 90k-110k regression window. | Keep v7 running; do not launch v8. |
| Best/VecNormalize | `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 11:00:01 +0800`. | Current best/statistics gate is aligned at 120k. |
| v8 decision | v8 remains validated but the v7 trajectory recovered to a new best. | Hold v8 as backup only; use it after v7 final eval20 failure or stronger later degradation. |

Notes:

- The 120k best reduces confidence that v7 is over-regularized; continue to planned 400k unless a clear STOP condition appears.
- The run remains a config-driven hard 4-waypoint / 3 target-leg scenario from `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v7.yaml`.

### 2026-07-06 11:06 +0800

Decision: `CONTINUE` for v7; 130k regression is a quality warning, not STOP.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running and CPU-active; `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 130k eval reward `-1465.74 +/- 339.73`, length `3932.60 +/- 202.20`; this regresses from the 120k best and is near full episode length. | Mark as training-quality warning, not failure. |
| Best/VecNormalize | Current best remains 120k reward `-1205.58 +/- 531.92`, length `3403.90 +/- 1050.77`; `best_model.zip` and `vec_normalize.pkl` remain aligned at `2026-07-06 11:00:01 +0800`. | Keep the 120k best pair as current eval candidate if no later best appears. |
| v8 decision | v8 remains validated, but v7 has not completed and still has a newer 120k best than the earlier plateau window. | Do not launch v8 yet; wait for final eval20 or stronger persistent degradation. |

Notes:

- 130k alone is not enough to abandon v7 because 120k refreshed best immediately before it.
- Continue the config-driven hard 4-waypoint run to planned budget unless clear STOP evidence appears.

### 2026-07-06 11:13 +0800

Decision: `CONTINUE` for v7; 140k is a timeout-quality warning, not a runtime STOP.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running on OUC; the tmux session exists and `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 140k eval reward `-1344.34 +/- 214.84`, length `4000.00 +/- 0.00`; reward partially recovers from 130k but all eval episodes hit the max length. | Mark as `training` quality warning; do not claim success from reward alone. |
| Best/VecNormalize | Current best remains 120k reward `-1205.58 +/- 531.92`, length `3403.90 +/- 1050.77`; `best_model.zip` and `vec_normalize.pkl` remain aligned at `2026-07-06 11:00:01 +0800`. | Keep the 120k best pair as current eval candidate if no later best appears. |
| Config evidence | The run command remains `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`; loader-confirmed scenario semantics are `n_waypoints=4`, `target_legs=3`, rough current, complex terrain, FLS, and sparse moving obstacles. | Continue treating this as hard 4-waypoint evidence, not two-waypoint diagnostic evidence. |
| v8 decision | v8 is validated, but v7 has not completed and still has an aligned 120k best. | Hold v8 until v7 final eval20 fails or later checkpoints show stronger persistent timeout/attitude degradation. |

Notes:

- 130k and 140k together increase the timeout warning after the 120k best, but the run is not dead, unstable, or invalid.
- If v7 finishes without a later best refresh, run eval20 on the 120k-aligned `best_model.zip` + `vec_normalize.pkl` pair before deciding whether to launch v8.

### 2026-07-06 11:17 +0800

Decision: `CONTINUE` for v7; 150k confirms a persistent timeout-quality warning, but not a runtime STOP.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running on OUC; the tmux session exists and `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 150k eval reward `-1411.81 +/- 479.21`, length `4000.00 +/- 0.00`; 140k and 150k are both full-length evals after the 120k best. | Mark as stronger `training` timeout warning; do not infer success from reward alone. |
| Best/VecNormalize | Current best remains 120k reward `-1205.58 +/- 531.92`, length `3403.90 +/- 1050.77`; `best_model.zip` and `vec_normalize.pkl` remain aligned at `2026-07-06 11:00:01 +0800`. | Keep the 120k best pair as current eval20 candidate if no later best appears. |
| Config evidence | The run remains `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`, hard 4-waypoint / 3 target-leg semantics. | Continue treating the evidence as hard WaypointNav, not two-waypoint diagnostic evidence. |
| v8 decision | v8 is already validated and addresses the arrival-drive hypothesis, but v7 is still running and has an aligned best model. | Hold v8 until v7 final eval20 fails, or until later checkpoints show no recovery and a slot is intentionally assigned. |

Notes:

- 130k/140k/150k form a persistent timeout warning after the 120k best; this is useful evidence for the next reward iteration, not a reason to silently discard v7.
- If the timeout pattern persists through completion, evaluate the 120k best first; then v8 is the next reward candidate.

### 2026-07-06 11:22 +0800

Decision: `CONTINUE` for v7; 160k extends the timeout plateau, but runtime remains healthy.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running on OUC; the tmux session exists and `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 160k eval reward `-1464.19 +/- 260.41`, length `4000.00 +/- 0.00`; 140k/150k/160k are all full-length evals after the 120k best. | Mark as persistent `training` timeout warning; do not infer success from reward alone. |
| Best/VecNormalize | Current best remains 120k reward `-1205.58 +/- 531.92`, length `3403.90 +/- 1050.77`; `best_model.zip` and `vec_normalize.pkl` remain aligned at `2026-07-06 11:00:01 +0800`. | Keep the 120k best pair as current eval20 candidate if no later best appears. |
| Config evidence | The run remains `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`, hard 4-waypoint / 3 target-leg semantics. | Continue treating the evidence as hard WaypointNav, not two-waypoint diagnostic evidence. |
| v8 decision | v8 is validated and targets the arrival-drive vs stability balance, but v7 has not completed. | Hold v8 until v7 final eval20 fails, or until a deliberate decision is made to stop/branch after stronger persistent timeout evidence. |

Notes:

- The 130k-160k window suggests v7 is likely still too stability/penalty dominated after the 120k best.
- Do not discard v7 before eval20: if no later best appears, evaluate the aligned 120k best first, then use v8 as the next reward candidate if success remains poor.

### 2026-07-06 11:29 +0800

Decision: `CONTINUE` for v7; 170k remains a timeout-quality warning, not STOP.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `pilot_hard_reward_reliability_v7_s11` is still running on OUC; the tmux session exists and `exit_code` is not written. | Continue monitoring; no runtime STOP condition. |
| Train-time eval | 170k eval reward `-1451.88 +/- 424.26`, length `4000.00 +/- 0.00`; the post-120k window remains near/full length. | Mark persistent `training` timeout warning; do not infer success from reward alone. |
| Best/VecNormalize | Current best remains 120k reward `-1205.58 +/- 531.92`, length `3403.90 +/- 1050.77`; `best_model.zip` and `vec_normalize.pkl` remain aligned at `2026-07-06 11:00:01 +0800`. | Keep the 120k best pair as current eval20 candidate if no later best appears. |
| Config evidence | The active run is `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`, selected from `gym_ocean/config/waypoint_nav/trainability/hard_reward_reliability_v7.yaml`; it is `n_waypoints=4`, i.e. 3 target legs, with rough current, complex terrain, FLS, and sparse moving obstacles. | Continue treating this as hard 4-waypoint evidence; 2-waypoint configs remain diagnostic only. |
| v8 decision | v8 is validated and targets the arrival-drive vs stability balance, but v7 has not completed. | Hold v8 until v7 final eval20 fails, or until a deliberate stop/branch decision is made. |

Notes:

- The 130k-170k window strengthens the hypothesis that v7 may be over-regularized after the 120k best.
- Because the current run is config-driven hard WaypointNav, the next visual/eval evidence should instantiate the same scenario from config, not a two-waypoint toy/default preset.

### 2026-07-06 11:34 +0800

Decision: launch v8 pilot in parallel on OUC GPU2; keep v7 running for its aligned-best evidence.

| Item | Evidence | Action |
| --- | --- | --- |
| Trigger | v7 remains runtime-healthy but 130k/140k/150k/160k/170k train-time evals are near/full-length after the 120k best. | Treat this as persistent timeout-quality warning, not a v7 STOP. |
| Resource | `ouc-server` showed GPU2 idle before launch. | Use GPU2 for the next reward candidate without stealing v7's GPU1 slot. |
| v8 semantics | `waypoint_nav/trainability/hard_reward_reliability_v8` is config-driven hard WaypointNav: `n_waypoints=4`, 3 target legs, rough current, complex terrain, FLS, sparse moving obstacles. | Continue rejecting two-waypoint configs as main evidence. |
| Command | `python algorithms/baseline/drl/train.py --scenario waypoint_nav/trainability/hard_reward_reliability_v8 --algo sac --timesteps 400000 --n-envs 1 --seed 11 --config algorithms/baseline/drl/configs/sac.yaml --pretrained algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v5_sac_seed11_20260706_022606/best_model.zip --pretrained-lr 0.00003 --env-validation-id 2026-07-06_hard_reward_reliability_v8_validation_pass` | Submitted with `remote_experiment.py submit ouc-server --sync --gpus 2`. |
| Remote run | `go_20260706_113359_ouc-server_wpn_hard_reward_reliability_v8_s11_sac`; remote head `6405b40`; output `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v8_sac_seed11_20260706_113404`. | Monitor first eval at 10k; compare early episode length/reward against v7's 10k-120k window. |
| Startup | Log confirms `cuda_visible_devices: 2`, SAC seed 11, `VecNormalize normalize_obs=True, normalize_reward=False`, warm-start from v5 best, and result context exists. | Mark `startup_healthy`; no code/config intervention needed. |

Notes:

- v8 is not a new task or evaluator change; it is the planned reward-shaping branch for the same hard config semantics.
- Continue v7 to completion unless it hits a clear STOP condition; if v7 finishes first, evaluate its 120k-aligned best before deciding whether v8 supersedes it.

### 2026-07-06 11:36 +0800

Decision: `CONTINUE` for both v7 and v8; no eval20 yet.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 runtime | `go_20260706_095636_ouc-server_wpn_hard_reward_reliability_v7_s11_sac` still has a tmux session and `exit=running`. | Continue to planned 400k; no STOP condition. |
| v7 train-time eval | 180k eval reward `-1227.02 +/- 305.58`, length `4000.00 +/- 0.00`; reward nearly returns to the 120k best, but all eval episodes still hit max length. | Keep warning as `training` timeout-quality issue; do not call success from reward alone. |
| v7 best/VecNormalize | Best remains the 120k pair unless a later `New best mean reward!` appears; 120k `best_model.zip` and `vec_normalize.pkl` were aligned at `2026-07-06 11:00:01 +0800`. | If v7 finishes without later best, evaluate the aligned 120k best first. |
| v8 runtime | `go_20260706_113359_ouc-server_wpn_hard_reward_reliability_v8_s11_sac` is running on GPU2. | Wait for the first 10k eval before judging v8. |
| v8 early rollout | At 9,361 steps: rollout `ep_len_mean=2.34e3`, `ep_rew_mean=-1.49e3`; no Traceback/OOM/NaN visible. | Treat as startup/early rollout only; not enough for pass/fail. |

Notes:

- v7's 180k reward recovery is encouraging numerically, but max-length eval means it may still be accumulating dense reward without completing the waypoint chain.
- v8 should be compared first on 10k/20k train-time eval length and reward, then later on eval20 success source.

### 2026-07-06 11:38 +0800

Decision: `CONTINUE` for v7 and v8; v7 has a new aligned best at 190k, v8 has first eval evidence.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 train-time eval | 190k eval reward `-347.25 +/- 2974.20`, length `3749.30 +/- 752.10`; `New best mean reward!` was emitted. | Keep v7 running; treat the large std and long length as quality warning, not success proof. |
| v7 best/VecNormalize | `best_model.zip` and `vec_normalize.pkl` both timestamp `2026-07-06 11:37:57 +0800`. | Current eval20 candidate becomes the 190k-aligned best unless later best appears. |
| v8 first eval | 10k eval reward `-1706.88 +/- 1053.52`, length `2574.20 +/- 1402.66`; `New best mean reward!` was emitted. | Continue to 20k/30k before judging branch quality. |
| v8 best/VecNormalize | `best_model.zip` and `vec_normalize.pkl` both timestamp `2026-07-06 11:38:27 +0800`. | Stats/model gate is aligned for the 10k best. |
| Runtime | Both v7 and v8 remain `exit=running` with tmux sessions. | No eval20 or STOP yet. |

Notes:

- v7's 190k reward jump may indicate some successful or near-success episodes mixed with failures; high variance means eval20 success-source evidence is still required before calling it usable.
- v8's shorter 10k episode length is useful early signal, but its reward is not yet competitive with v7's current best; continue monitoring the next eval windows.

### 2026-07-06 11:42 +0800

Decision: `CONTINUE` for v8; 20k is a promising train-time signal, not eval20 proof.

| Item | Evidence | Action |
| --- | --- | --- |
| v8 train-time eval | 20k eval reward `-728.82 +/- 752.66`, length `1102.70 +/- 1195.86`; `New best mean reward!` was emitted. | Continue v8; compare 30k/40k to see whether short episodes persist. |
| v8 best/VecNormalize | `best_model.zip` and `vec_normalize.pkl` both timestamp `2026-07-06 11:41:50 +0800`. | Current v8 eval candidate is the 20k-aligned best unless a later best appears. |
| Comparison | v8's 20k length is much shorter than v7's 190k length `3749.30 +/- 752.10`, while reward is still worse than v7's high-variance `-347.25`. | Treat v8 as a promising branch; do not stop v7 or declare success. |
| Runtime | v7/v8 processes are CPU-active; GPU1/GPU2 both show utilization; no Traceback/OOM/NaN visible. | No STOP; no eval20 until a run finishes or a clearly superior stable best emerges. |

Notes:

- The shorter v8 eval length may indicate earlier waypoint completion or earlier failure; only full eval evidence with `success_source=termination.success` can distinguish that.
- Keep the next monitoring focus on v8 30k and v7 200k.

### 2026-07-06 11:44 +0800

Decision: `CONTINUE`; v7 regressed at 200k, v8 continues to show shorter early episodes.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 train-time eval | 200k eval reward `-1112.38 +/- 231.37`, length `3754.30 +/- 737.10`; no new best was emitted. | Keep v7 running, but keep 190k as current best/eval candidate. |
| v7 quality | 200k length remains long and reward regresses from the high-variance 190k best. | Do not trigger eval20 yet; wait for later best or final completion. |
| v8 rollout | At 25,294 steps, rollout `ep_len_mean=2.11e3`, `ep_rew_mean=-1.27e3`; this continues the shorter-episode pattern after the 20k best. | Continue to 30k eval; v8 remains the more promising reward branch by episode-length signal. |
| Runtime | v7 and v8 are still `running`; no Traceback/OOM/NaN visible. | No STOP or new launch. |

Notes:

- v7's best remains 190k but needs eval20 later because high reward variance can hide a mix of success and failure episodes.
- v8 should not be judged before the 30k eval, but it is now the branch most worth watching for usable hard WaypointNav behavior.

### 2026-07-06 11:47 +0800

Decision: `CONTINUE`; v8 30k regressed, so keep watching 40k before judging the reward branch.

| Item | Evidence | Action |
| --- | --- | --- |
| v8 train-time eval | 30k eval reward `-1272.16 +/- 606.03`, length `2521.00 +/- 1194.34`; no new best was emitted. | Keep v8 running; current best remains 20k. |
| v8 best/VecNormalize | Current best remains 20k reward `-728.82 +/- 752.66`, length `1102.70 +/- 1195.86`, aligned with `vec_normalize.pkl` at `2026-07-06 11:41:50 +0800`. | Do not run eval20 from 30k; wait for 40k/50k or final. |
| v7 status | No newer v7 best beyond 190k in this check; v7 remains running after 200k. | Keep v7 running; 190k remains the current v7 eval candidate. |
| Runtime | v7/v8 tmux sessions still exist; no visible Traceback/OOM/NaN. | No STOP, no new reward edit. |

Notes:

- v8's 20k point remains promising, but the 30k regression means it is too early to call v8 the fix.
- Next useful evidence: v8 40k/50k stability and v7 210k/220k whether the 190k high-reward spike repeats.

### 2026-07-06 11:51 +0800

Decision: `CONTINUE`; v7 returned to max-length timeout at 210k, and v8 40k still has not repeated the 20k best.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 train-time eval | 210k eval reward `-1285.41 +/- 299.54`, length `4000.00 +/- 0.00`; no new best was emitted. | Keep v7 running to the planned 400k; current best remains the high-variance 190k checkpoint. |
| v7 quality | 210k is again full-length timeout, so the 190k spike has not yet repeated. | Do not run eval20 yet; wait for either a later stable best or final completion. |
| v8 train-time eval | 40k eval reward `-1228.05 +/- 933.77`, length `2164.40 +/- 1286.76`; no new best was emitted. | Keep v8 running; current best remains the 20k-aligned checkpoint. |
| v8 quality | Episode length remains shorter than v7 but reward/variance do not yet prove waypoint-chain success. | Continue to 50k/60k; require eval20 with `success_source=termination.success` before any usable-model claim. |
| Runtime | Both tmux sessions still exist and status reports both remote runs as `running`; no visible Traceback/OOM/NaN. | No STOP, no reward v9 yet. |

Notes:

- Current verdict is still monitor `CONTINUE`, not evidence `PASS`.
- The next decision point is whether v8's shorter-episode signal becomes stable; if it does not, the next reward iteration should be based on eval20 failure categories, not train-time reward alone.

### 2026-07-06 11:54 +0800

Decision: `CONTINUE`; v7 220k still looks like timeout-heavy training, and v8 has no new train-time eval yet.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 train-time eval | 220k eval reward `-1221.68 +/- 323.06`, length `3961.50 +/- 115.50`; no new best was emitted. | Keep v7 running; 190k remains the current aligned best/eval candidate. |
| v7 quality | 220k is not a repeat of the 190k high-reward spike and remains near max episode length. | No eval20 from 220k; wait for later best or final completion. |
| v8 status | Latest visible v8 rollout is 45,764 steps with `ep_len_mean=2.29e3`, `ep_rew_mean=-1.36e3`; latest eval remains 40k. | Wait for 50k eval before changing the v8 judgment. |
| Runtime | v7/v8 tmux sessions remain running; node check is readable; no visible Traceback/OOM/NaN. | No STOP, no reward change, no new launch. |

Notes:

- v7 is increasingly unlikely to become the reliable hard-policy branch unless it produces a later stable best, but stopping now is not justified because the planned budget is 400k and runtime is healthy.
- v8 remains the branch with the more useful episode-length signal; the next real decision point is v8 50k/60k.

### 2026-07-06 11:56 +0800

Decision: `CONTINUE`; v8 50k regressed strongly, so the 20k best is not yet a stable learning signal.

| Item | Evidence | Action |
| --- | --- | --- |
| v8 train-time eval | 50k eval reward `-1935.68 +/- 1167.32`, length `3218.90 +/- 1255.03`; no new best was emitted. | Keep v8 running, but downgrade confidence in the 20k best as a stable branch. |
| v8 best/VecNormalize | Current v8 best remains 20k reward `-728.82 +/- 752.66`, length `1102.70 +/- 1195.86`, with aligned `vec_normalize.pkl` from `2026-07-06 11:41:50 +0800`. | Do not run eval20 from 50k; only consider the 20k best later if no better stable point appears. |
| v7 status | v7 remains running after the 220k timeout-heavy eval; no later visible best in this check. | Continue v7 to planned budget unless runtime fails. |
| Runtime | v7/v8 status remains `running`; no visible Traceback/OOM/NaN. | No STOP, no reward v9 until eval evidence or repeated later train-time failure clarifies the failure mode. |

Notes:

- v8 no longer looks like a clear fix from train-time reward alone; it still needs later 60k/70k evidence or final eval.
- If both v7 and v8 finish without an eval20 pass, the next reward iteration should be based on failure categories from full evaluation, not another train-time-only guess.

### 2026-07-06 12:01 +0800

Decision: `INSPECT` via diagnostic eval; launched eval20 on v8's frozen 20k best while v8 training continues.

| Item | Evidence | Action |
| --- | --- | --- |
| Why eval now | v8 20k had the only short-episode best, but 30k/40k/50k did not repeat it and 50k regressed to `-1935.68`, length `3218.90`. | Run a diagnostic eval20 to distinguish real waypoint-chain success from early failure/attitude termination. |
| Remote eval | Submitted `go_20260706_115935_ouc-server_eval_wpn_hard_reward_reliability_v8_s11_sac_20k_` on OUC GPU3 without `--sync`, so running v7/v8 worktrees are not reset. | Monitor this eval run until `evaluation.json`/`episodes.tsv` appear. |
| Frozen snapshot | Before evaluation, copied `best_model.zip` and `vec_normalize.pkl` from `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v8_sac_seed11_20260706_113404` into `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_reliability_v8_sac_seed11_20260706_113404_eval20_20k_diag_20260706_1158/model_snapshot/`. | Use the snapshot paths as the eval evidence source; avoid ambiguity if training later refreshes `best_model.zip`. |
| Eval command | `evaluate.py --scenario waypoint_nav/trainability/hard_reward_reliability_v8 --n-episodes 20 --seed 11 --render matplotlib --save-plots --vec-normalize-path <snapshot>/vec_normalize.pkl`. | Require `success_source=termination.success` and `vecnormalize_loaded=true` before interpreting the result. |
| Startup | Log shows the frozen model and specified VecNormalize loaded; initial-state plot was saved. | Current status is running; no numeric verdict yet. |

Notes:

- This is diagnostic evidence, not confirmation. Passing eval20 would still need seed12/seed13 confirmation.
- If eval20 fails, use failure categories from `episodes.tsv` to design v9 or a curriculum step.

### 2026-07-06 12:03 +0800

Decision: `CONTINUE` for running training, `INSPECT` for v8 diagnostic eval; early eval evidence is already negative.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 train-time eval | 230k eval reward `-1325.97 +/- 526.26`, length `4000.00 +/- 0.00`; no new best was emitted. | Keep v7 running, but v7 remains timeout-heavy and 190k is still the only best spike. |
| v8 train-time eval | 60k eval reward `-875.68 +/- 1126.29`, length `1657.20 +/- 1760.58`; no new best was emitted. | Keep v8 running to see 70k/80k, but do not treat 60k as stable. |
| v8 diagnostic eval partial | Frozen 20k eval20 has completed episodes 1-6, all failed: lengths `1735, 1558, 48, 52, 223, 4000`, rewards `-628.85, -579.97, -25.91, 1.41, -241.69, -1770.73`. | Early evidence suggests 20k's short episodes are not reliable success; wait for full `episodes.tsv` before final failure classification. |
| Runtime | v7/v8 training and v8 diagnostic eval are still running; diagnostic eval process is CPU-active and has saved 31 media files. | No STOP, no new reward edit yet. |

Notes:

- The partial diagnostic pattern mixes early failures with max-step timeout, which points toward instability/termination behavior rather than a solved waypoint chain.
- If the full eval remains 0/20, the next reward/config iteration should target failure reason distribution, not only train-time reward magnitude.

### 2026-07-06 12:08 +0800

Decision: `INSPECT` / `FAIL` for v8 20k diagnostic eval; `CONTINUE` for running v7/v8 training until their planned budgets or a later stable best.

| Item | Evidence | Action |
| --- | --- | --- |
| v8 20k diagnostic eval | `go_20260706_115935_ouc-server_eval_wpn_hard_reward_reliability_v8_s11_sac_20k_` finished with `exit=0`; eval20 success rate `0/20`, mean reward `-765.59 +/- 705.58`, mean length `1460.6`. | Do not confirm v8 seed12/seed13 from the 20k checkpoint. |
| Eval consistency | `success_source=termination.success` for all 20 episodes; `vec_normalize_loaded=true`; model and VecNormalize were evaluated from the frozen snapshot under `..._eval20_20k_diag_20260706_1158/model_snapshot/`. | Treat the diagnostic failure as comparable and actionable. |
| Failure split | `attitude_exceeded=18`, `max_steps_exceeded=2`; no successes; 101 evaluation media files were generated. | Next reward/config iteration should target attitude stability first, while preserving arrival/progress signal. |
| v7 train-time eval | 240k eval reward `-1098.49 +/- 233.73`, length `4000.00 +/- 0.00`; no new best was emitted. | v7 remains timeout-heavy; keep running but do not eval from 240k. |
| v8 train-time eval | 70k eval reward `-1255.33 +/- 831.45`, length `2874.50 +/- 1432.21`; no new best was emitted. | v8 remains unstable; current best is still 20k, now proven not usable by eval20. |

Notes:

- The v8 20k short-episode signal was mostly early attitude failure, not waypoint-chain success.
- If no later v8 best passes eval20, the next branch should be a stability-first v9/curriculum variant based on this failure split.

### 2026-07-06 12:24 +0800

Decision: `CONTINUE`; launched v9 hard reward pilot with an explicit attitude-guard reward structure.

| Item | Evidence | Action |
| --- | --- | --- |
| Why v9 | v8 frozen 20k diagnostic eval failed `0/20` with `attitude_exceeded=18`, `max_steps=2`; v7 remains timeout-heavy after the 190k high-variance best spike. | Add a reward-side soft attitude guard while leaving success, termination, waypoint count and evaluator semantics unchanged. |
| Code/config commit | Local tests passed, then commit `d896026` (`feat: add waypoint nav attitude guard reward`) was pushed to `main`. | Remote run syncs only this committed HEAD via Git/Gitee. |
| Validation | `pytest tests/unit/envs/test_rewards.py::TestWaypointNavReward -q` passed `6`; `pytest tests/integration/test_config_preset_contracts.py -m "not slow" -q` passed `198`; `pytest tests/unit/envs/ tests/integration/test_info_contract.py -m "not slow" -q` passed `164`. | v9 reward structure and info/schema contracts are valid. |
| Random rollout | `validate_env.py --config waypoint_nav/trainability/hard_reward_reliability_v9 --episodes 20 --verbose` passed; mean reward `-3725.41 +/- 496.44`, mean step reward `-0.9314`, no crash/NaN. | Use env validation id `2026-07-06_hard_reward_reliability_v9_validation_pass`. |
| Remote launch | Submitted `go_20260706_122131_ouc-server_wpn_hard_reward_reliability_v9_s11_sac` on OUC GPU3. Command uses `--scenario waypoint_nav/trainability/hard_reward_reliability_v9`, SAC seed 11, 400k steps, v5 best warm-start, lr `0.00003`. | Monitor first 10k/20k/50k train-time eval; no seed12/13 until eval20 passes. |
| Startup health | Tail shows scenario loaded, output `algorithms/baseline/output/waypoint_nav/trainability/hard_reward_reliability_v9_sac_seed11_20260706_122135`, 45-dim FLS SAC model, pretrained model loaded, VecNormalize enabled, remote head `d896026`. | Runtime healthy; keep v7/v8/v9 running and compare failure modes. |

Notes:

- v9 remains a 4-waypoint / 3 target-leg hard FLS config selected from `gym_ocean/config/waypoint_nav`; it is not a two-waypoint diagnostic.
- The new `attitude_guard` is reward shaping only. It does not change the roll/pitch truncation thresholds, waypoint threshold, success source, evaluator or task semantics.

### 2026-07-06 12:26 +0800

Decision: `CONTINUE` / `WAIT`; v7 and v8 remain running but weak, while v9 is healthy and waiting for the first train-time eval.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 | Latest visible eval reached 270k: reward `-1160.48 +/- 419.31`, length `3992.10 +/- 23.70`; no new best after the high-variance 190k spike. | Keep running to planned 400k; do not eval or confirm from 270k. |
| v8 | Latest visible eval reached 100k: reward `-1375.07 +/- 232.77`, length `4000.00 +/- 0.00`; 20k best was already disproven by eval20. | Keep running for later evidence, but do not launch seed12/13. |
| v9 | Process `3861974` is CPU-active around `104%`; GPU3 uses about `365 MiB`; tmux/session and metrics status are `running`. No 10k eval has been emitted yet. | Wait for 10k/20k/50k train-time eval before any eval20 or reward change. |
| Runtime | v7/v8/v9 all have active `train.py` processes; no visible Traceback/OOM/NaN/Killed in logs. | No STOP. No code/config edits. |

Notes:

- Current evidence does not justify stopping healthy runs or making another reward edit before v9 produces a real learning signal.
- The next actionable branch is: if v9 creates a low-length/high-reward best, freeze best model + matching `vec_normalize.pkl` and run eval20 with visual media; if v9 repeats attitude failure or full-length timeout, use that failure split for v10/curriculum design.

### 2026-07-06 12:27 +0800

Decision: `CONTINUE`; v9 reached its first train-time eval, but the signal is still long-episode and not an eval20 candidate.

| Item | Evidence | Action |
| --- | --- | --- |
| v9 10k eval | Reward `-2180.69 +/- 951.56`, length `3461.80 +/- 921.20`; train log emitted `New best mean reward!` because this is the first v9 checkpoint. | Keep v9 running; do not run eval20 from 10k. |
| Quality read | Long mean length indicates the policy has not yet found reliable waypoint-chain completion under the attitude-guard reward. | Wait for 20k/50k; only freeze/eval if a later best has meaningfully shorter length and stronger reward. |

Notes:

- This does not invalidate v9 yet; it only says the first checkpoint is not useful evidence.
- The right comparison remains v9 later checkpoints vs v7/v8 timeout/attitude-failure patterns.

### 2026-07-06 12:33 +0800

Decision: `CONTINUE`; v9 20k improved over 10k and refreshed best, but still has long episodes and is not ready for eval20.

| Item | Evidence | Action |
| --- | --- | --- |
| v9 20k eval | Reward `-1759.10 +/- 807.63`, length `3308.70 +/- 1287.05`; `New best mean reward!` emitted. | Keep v9 running; do not eval20 from 20k. |
| v7/v8 context | v7 latest visible eval remains 280k reward `-1052.39 +/- 194.75`, length `4000.00 +/- 0.00`; v8 reached 120k reward `-1613.56 +/- 479.79`, length `3642.90 +/- 821.68`. | No confirmation branch from v7/v8. |
| Runtime | All three waypoint_nav hard runs remain `exit=running`; no visible Traceback/OOM/NaN/Killed. | No STOP and no new reward edit before v9 later checkpoints. |

Notes:

- v9's direction is mildly better than 10k, but the checkpoint still looks like incomplete navigation rather than solved waypoint-chain behavior.
- Next meaningful gate remains 50k or any later best with much shorter mean length.

### 2026-07-06 13:05 +0800

Decision: `CONTINUE` for running v7/v8/v9, `INSPECT/FAIL` for v9 30k diagnostic eval.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 train-time eval | Latest visible eval reached 340k: reward `-1378.24 +/- 350.90`, length `3947.10 +/- 158.70`; 310k-340k remain timeout-heavy and no new best was emitted after the 190k high-variance spike. | Continue v7 to planned 400k; do not launch seed12/seed13 or eval20 from the current checkpoint. |
| v8 train-time eval | Latest visible eval reached 170k: reward `-1529.42 +/- 354.07`, length `4000.00 +/- 0.00`; 20k best was already disproven by eval20. | Continue v8 to planned 400k as comparison evidence only; no confirmation branch. |
| v9 train-time eval | v9 refreshed best at 40k with reward `-1211.95 +/- 1043.04`, length `2519.10 +/- 1824.76`, then regressed to 80k reward `-1624.97 +/- 616.94`, length `3858.20 +/- 425.40`. | Continue v9; wait for later best or full-budget evidence before starting v10. |
| v9 30k diagnostic eval | Frozen 30k eval20 finished `exit=0`: success `0/20`, mean reward `-1408.55`, mean length `2473.5`; failures are `attitude_exceeded=11`, `max_steps_exceeded=8`, `collision_seafloor=1`. | Treat the 30k checkpoint as failed diagnostic evidence; do not confirm v9 seed12/seed13. |
| Eval consistency | `success_source=termination.success` for all episodes, `vec_normalize_loaded=true`, and the model/stat snapshot is frozen under `..._eval20_30k_diag_20260706_1238/model_snapshot/`. | Failure is actionable, not an evaluation wrapper mismatch. |
| Visual evidence | Pulled 101 media files locally and wrote `evaluations/media/visual_examples/VISUAL_EVIDENCE.md` plus `visual_manifest.json`; initial scene confirms `Waypoints: 4`, i.e. 3 target legs. | Use these figures to diagnose behavior, not as metric source. |
| Runtime | `remote_experiment status` still shows v7/v8/v9 tmux sessions active; no Traceback/OOM/NaN/Killed in tails. | No `STOP`; no code/config edit until later checkpoint or full-budget failure evidence. |

Notes:

- All three active runs are selected by `--scenario waypoint_nav/trainability/hard_reward_reliability_v{7,8,9}` from `gym_ocean/config/waypoint_nav/`; none is a two-waypoint main experiment.
- Current evidence points to mixed attitude instability, timeout, and occasional vertical/terrain failure. If v9 final or a later best still fails eval20, the next branch should be a v10 curriculum or first-leg stability design, not lowering waypoint count or relaxing success semantics.

### 2026-07-06 13:10 +0800

Decision: `WAIT` / `CONTINUE`; no new eval20 candidate yet.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 | Latest visible eval reached 350k: reward `-1535.13 +/- 471.89`, length `4000.00 +/- 0.00`; best model and `vec_normalize.pkl` are still the aligned 190k pair from `2026-07-06 11:37:57 +0800`. | Continue to 400k; do not confirm or run eval20 from current checkpoint. |
| v8 | Latest visible eval reached 180k: reward `-1331.95 +/- 303.04`, length `4000.00 +/- 0.00`; best remains the 20k pair already failed by eval20. | Continue as comparison evidence; no confirmation branch. |
| v9 | Latest visible eval reached 90k: reward `-1417.71 +/- 921.24`, length `2297.10 +/- 1716.06`; no `New best` after 40k, and the 30k diagnostic eval failed `0/20`. | Continue v9; wait for a later best or full-budget completion before deciding eval20 or v10. |
| Runtime | Run logs are fresh: v7 mtime `13:09:37`, v8 `13:06:29`, v9 `13:10:47`; all three remote runs have no `exit_code` and no visible Traceback/OOM/NaN/Inf/Killed/Error hits. | No `STOP`; no code/config edit. |

Notes:

- v9's 90k shorter mean length is not enough by itself because reward did not refresh best and the variance remains huge.
- The next hard action is either final/later-best eval20, or v10/curriculum design if the completed failure split still shows attitude/timeouts/seafloor mix.

### 2026-07-06 13:23 +0800

Decision: `CONTINUE` for v7/v8/v9 training; `INSPECT/WAIT` for v9 100k diagnostic eval, with confirmation already ruled out for that snapshot.

| Item | Evidence | Action |
| --- | --- | --- |
| Scenario/config audit | Active WaypointNav runs still use `--scenario waypoint_nav/trainability/hard_reward_reliability_v7`, `v8`, and `v9` from `gym_ocean/config/waypoint_nav/trainability/`; loaded config check gives `n_waypoints=4`, i.e. 3 target legs, `threshold=7.0`, `fls=True`, `max_steps=4000`. | Keep treating these as main hard multi-waypoint runs; do not promote or relaunch two-waypoint diagnostics. |
| v7 | Latest visible eval reached 370k: reward `-1671.23 +/- 534.41`, length `3798.60 +/- 604.20`; best remains the high-variance 190k pair aligned at `2026-07-06T11:37:57+08:00`. | Continue to 400k only; no eval20/confirmation from the current checkpoint. |
| v8 | Latest visible eval reached 200k: reward `-1331.58 +/- 494.79`, length `3653.10 +/- 1040.70`; best remains the 20k pair already failed by eval20. | Continue as comparison evidence; no current eval candidate. |
| v9 train-time eval | v9 refreshed best at 100k (`-1106.85 +/- 528.80`, length `3054.10 +/- 1241.57`) and again at 110k (`-1069.14 +/- 478.87`, length `3325.70 +/- 1252.73`). The 110k `best_model.zip` and `vec_normalize.pkl` mtimes match exactly at `2026-07-06 13:19:40 +0800`; sha256s are `b1c35390...86e84e` and `f9ec7a3a...b20487`. | Keep v9 running; 110k is a later-best candidate, but do not evaluate it until the already-running 100k diagnostic finishes or the training curve gives a clearer checkpoint. |
| v9 100k diagnostic eval | Run `go_20260706_131613_ouc-server_eval_wpn_hard_reward_reliability_v9_s11_sac_100k` is still running; current tail has 9 completed episodes, all failed. No final `episodes.tsv` or `evaluation.json` yet. | Let the eval finish for complete failure split and visuals, but do not launch seed12/seed13: after 9/9 failures, this 20-episode eval cannot reach the `success_rate>=0.80` confirmation gate. |
| Eval consistency | The 100k eval command loads the frozen `model_snapshot/best_model.zip` plus explicit matching `model_snapshot/vec_normalize.pkl`, and evaluates the same `waypoint_nav/trainability/hard_reward_reliability_v9` scenario. | Treat partial evidence as comparable for gating, but wait for final files before recording full metrics or failure counts. |
| Runtime | `remote_experiment status` shows v7/v8/v9 and the v9 100k eval tmux sessions still active; tails show no Traceback/OOM/NaN/Killed. | No `STOP`; no reward/config edit from partial eval alone. |

Notes:

- The current evidence keeps the hard task honest: all active waypoint runs are 4-waypoint configs, while two-waypoint configs remain diagnostic only.
- v9 is improving train-time reward, but the independent eval is still failing early/timeout episodes. If final v9 evidence remains `0/20`, the next branch should be a curriculum or reward redesign based on the completed termination split, not a success-threshold relaxation.

### 2026-07-06 13:33 +0800

Decision: `FAIL` for the v9 100k diagnostic snapshot; `CONTINUE` for v9 training, `WAIT` for later/full-budget evidence; no seed12/seed13 confirmation.

| Item | Evidence | Action |
| --- | --- | --- |
| v9 100k eval20 | `go_20260706_131613_ouc-server_eval_wpn_hard_reward_reliability_v9_s11_sac_100k` finished `exit=0` at `2026-07-06T13:30:22+08:00`. Result dir: `algorithms/baseline/result/waypoint_nav/trainability/hard_reward_reliability_v9_sac_seed11_20260706_122135_eval20_100k_diag_20260706_1314`. | Mark the 100k snapshot failed; do not confirm seed12/seed13. |
| Metrics | `episodes.tsv` has 20 episodes, success `0/20`, mean reward `-1079.64`, mean length `2560.8`. Failure split: `attitude_exceeded=11`, `max_steps_exceeded=8`, `collision_seafloor=1`. | Treat as mixed attitude/time-to-completion/terrain-safety failure. |
| Eval consistency | `success_source=termination.success`; `vec_normalize_loaded=true`; explicit snapshot model and matching `vec_normalize.pkl` were used. `evaluation.json`, `episodes.tsv`, `metrics/results_summary.json`, and 101 PNG media files were pulled locally. | Result is comparable and actionable; failure is not from eval wrapper mismatch. |
| Visual read | Initial-state figure confirms `Waypoints: 4`; episode 13 shows path progress followed by `collision_seafloor`; episode 20 shows local looping/over-correction near early waypoints before failure. | Next design should target vertical/attitude stability and safer waypoint approach, not reduce waypoint count or relax success thresholds. |
| v7/v8/v9 training context | v7 reached 380k with reward `-1323.10 +/- 196.65`, length `3979.30 +/- 62.10`; v8 last visible checkpoint remains 200k without new best; v9 120k regressed from the 110k best (`-1172.72 +/- 483.64`, length `3537.10 +/- 1103.47`). | Let active training finish planned budgets unless a later v9 checkpoint clearly improves; use final/later best for the next eval decision. |

Notes:

- The v9 attitude guard improved train-time reward relative to v7/v8 plateaus, but it has not solved the hard FLS 4-waypoint task.
- If the completed v9 run or later best still fails eval20, the next intervention should be a v10/curriculum branch that preserves hard-task semantics while improving first-leg approach, vertical safety, and attitude margin.

### 2026-07-06 13:38 +0800

Decision: `COMPLETED` / no eval20 candidate for v7; `CONTINUE` for v8/v9; launched v9 130k diagnostic eval20.

| Item | Evidence | Action |
| --- | --- | --- |
| v7 completion | `go_20260706_095636_ouc-server_wpn_hard_reward_reliability_v7_s11_sac` finished `exit=0` at `2026-07-06T13:35:43+08:00`. Final train-time eval at 400k is reward `-1540.30 +/- 331.48`, length `4000.00 +/- 0.00`; 310k-400k stayed timeout-heavy, and the best pair remains the high-variance 190k snapshot. | Close v7 as `train_completed_no_eval_candidate`; do not run eval20 or seed confirmation. |
| v8 monitor | Latest visible train-time eval reached 230k: reward `-1885.76 +/- 749.23`, length `3941.10 +/- 176.70`; best remains the 20k pair that already failed eval20. | Continue to planned budget as comparison evidence only. |
| v9 monitor | 130k train-time eval refreshed best: reward `-903.22 +/- 499.97`, length `3055.30 +/- 1539.21`; 140k regressed to `-1061.90 +/- 309.70`, length `3691.90 +/- 924.30`. The 130k `best_model.zip` and `vec_normalize.pkl` mtimes match at `2026-07-06 13:30:17 +0800`, sha256s `47775248...04e06` and `05654b13...3c061`. | Freeze 130k snapshot for diagnostic eval20, but do not treat it as confirmation unless eval20 passes. |
| v9 130k eval launch | Snapshot created under `..._eval20_130k_diag_20260706_1337/model_snapshot`; submitted `go_20260706_133755_ouc-server_eval_wpn_hard_reward_reliability_v9_s11_sac_130k` on OUC GPU1 without `--sync`. Startup tail shows same v9 scenario and explicit VecNormalize loaded. | Wait for eval20 result and compare failure split against 100k (`attitude=11`, `max_steps=8`, `seafloor=1`). |
| Runtime | Active WaypointNav tmux sessions are now v8, v9, and the v9 130k eval. No Traceback/OOM/NaN/Killed visible in tails. | No code/config edit yet; next edit depends on v9 130k/full-budget failure split. |

Notes:

- v9 130k is being evaluated because it is a new aligned best and GPU1 is free, not because it already looks solved.
- If 130k still fails `0/20` with the same termination mix, the evidence for a v10 curriculum/reward redesign becomes much stronger than waiting for v7/v8.

### 2026-07-06 13:52 +0800

Decision: `PAUSED_BY_USER`; stopped current WaypointNav mainline sessions.

| Item | Evidence | Action |
| --- | --- | --- |
| Stop scope | Stopped v8 train `go_20260706_113359_ouc-server_wpn_hard_reward_reliability_v8_s11_sac`, v9 train `go_20260706_122131_ouc-server_wpn_hard_reward_reliability_v9_s11_sac`, and v9 130k eval `go_20260706_133755_ouc-server_eval_wpn_hard_reward_reliability_v9_s11_sac_130k`. Post-stop tmux list contains only unrelated `tf_*` sessions. | WaypointNav experiments are paused; no new training/eval running. |
| v8 at pause | Latest visible eval reached 260k: reward `-1657.53 +/- 483.76`, length `4000.00 +/- 0.00`; best still 20k, already failed eval20 `0/20`. | No confirmation; treat as timeout-heavy failed candidate. |
| v9 at pause | Latest visible eval reached 160k: reward `-1832.77 +/- 1039.92`, length `3540.80 +/- 937.68`; best remains 130k train-time best `-903.22 +/- 499.97`, length `3055.30 +/- 1539.21`. | No confirmation; evidence still unstable. |
| v9 130k eval at pause | Stopped by user after 13 completed episodes, all failed; no final `episodes.tsv`/`evaluation.json`. | Partial result is enough to rule out confirmation gate, but not enough for final failure split. |
| Unrelated sessions | `tf_formal_guard_*` sessions remain running and were not touched. | This pause only applies to current WaypointNav mainline. |

Notes:

- Remote metadata may still show some stopped sessions with `exit=running`, because `remote_experiment.py stop` kills the tmux session but does not rewrite historical run metadata.
- No v8/v9 seed12/seed13 confirmation is justified from the current evidence.

### 2026-07-06 14:09 +0800

Decision: resume mainline through a 4-waypoint FLS bridge curriculum, not by restarting v8/v9.

| Item | Evidence | Action |
| --- | --- | --- |
| Diagnosis | `chain_long` already confirms 4-waypoint no-FLS navigation (`20/20`, `20/20`, `19/20` across seeds), while hard FLS v5-v9 fail through attitude, timeout and occasional seafloor collision. Directly using `chain_long` as hard warm start is unsafe because it lacks FLS observation dimensions. | Add a bridge scenario with 4 waypoints and FLS observation dimensions before hard FLS fine-tuning. |
| Code/config change | Commit `3128405` adds `waypoint_nav/robustness/chain_long_fls_bridge` and makes `train.py --pretrained` load matching `vec_normalize.pkl` by default, with `--pretrained-vecnormalize` as an explicit override. | Remote runs must use committed HEAD `3128405` or later for VecNormalize-correct transfer. |
| Validation | `test_config_preset_contracts.py` passed `200/200`; random rollout 20 episodes passed for bridge config with mean reward `-1996.73 +/- 478.57`, mean step reward `-0.5546`, no NaN/Inf. Loaded config is `n_waypoints=4`, `target_legs=3`, `enable_fls=true`, components `vehicle/current/fls/energy`. | Treat bridge as validated pilot input, not final hard evidence. |
| Launch | Submitted `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` on OUC GPU1 with `--sync`; remote HEAD reset to `3128405`. Command uses `--scenario waypoint_nav/robustness/chain_long_fls_bridge`, SAC, seed 11, `600000` timesteps, no pretrained model. | Monitor train-time eval; if bridge eval20 passes, fine-tune hard FLS from bridge with model and matching VecNormalize stats. |
| Startup | Tail shows `VecNormalize normalize_obs=True normalize_reward=False`, CUDA enabled, actor input dimension `45`, output dir `algorithms/baseline/output/waypoint_nav/robustness/chain_long_fls_bridge_sac_seed11_20260706_140905`. | `CONTINUE`; heartbeat `gym-ocean-fls-bridge-monitor` created for read-only monitoring. |

Notes:

- The bridge is deliberately not a two-waypoint diagnostic and not a final hard-FLS claim.
- It is also deliberately trained from scratch so the old two-waypoint FLS shortcut policy is not injected into the 4-waypoint bridge.

### 2026-07-06 14:15 +0800

Decision: `CONTINUE` / early bridge training is healthy.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux and recent metadata reports `exit=running`; `run.log` mtime `2026-07-06 14:14:39 +0800`. | Keep running; no restart or intervention. |
| First eval | 10k eval: reward `-1559.29 +/- 364.77`, length `3600.00 +/- 0.00`; rollout at 14.4k has mean reward about `-1.82e3`. | Treat as early learning only; not a failure or success gate. |
| VecNormalize gate | `best_model.zip` and `vec_normalize.pkl` both exist and have identical timestamp `2026-07-06 14:13:31.180767279 +0800`. | Transfer/eval evidence remains VecNormalize-consistent. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- The first checkpoint is expected to be timeout-heavy; bridge success should be judged by later train-time eval and a separate eval20 after training or a clearly strong checkpoint.

### 2026-07-06 14:18 +0800

Decision: `CONTINUE` / bridge reward is improving, but still timeout-heavy and not an eval20 candidate.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux and recent metadata reports `exit=running`; `run.log` mtime `2026-07-06 14:18:03 +0800`. | Keep running; no restart, no new experiment, no code/config edit. |
| 20k eval | Reward improved from 10k `-1559.29 +/- 364.77` to 20k `-690.79 +/- 133.26`; episode length remains `3600.00 +/- 0.00`; `New best mean reward!` emitted. | Treat as a healthy learning signal, not a success gate. Do not launch eval20 or hard-FLS fine-tune yet. |
| VecNormalize gate | `best_model.zip` and `vec_normalize.pkl` both exist and have identical timestamp `2026-07-06 14:18:03.782522643 +0800`. | Keep the model/stat pair coupled for any later eval or transfer. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- The reward jump says the bridge curriculum is not dead-on-arrival.
- The unchanged full-length episodes mean there is still no evidence that the policy can reliably finish the 4-waypoint FLS bridge task.
- Next decision remains: wait for later train-time eval or full completion, then run eval20 only from a clearly meaningful aligned best/final checkpoint.

### 2026-07-06 14:23 +0800

Decision: `CONTINUE` / bridge keeps improving in reward, but remains full-length and not eval20-ready.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; `run.log` mtime `2026-07-06 14:22:42 +0800`. | Keep running; no restart, no new experiment, no code/config edit. |
| 30k eval | Reward improved again to `-637.15 +/- 185.80`; episode length is still `3600.00 +/- 0.00`; `New best mean reward!` emitted. | Treat as incremental learning only. Do not run eval20 or hard-FLS fine-tune from this checkpoint. |
| VecNormalize gate | `best_model.zip` and `vec_normalize.pkl` both have timestamp `2026-07-06 14:22:42.444140798 +0800`. | The current best pair is aligned and can remain a candidate for later evidence, but not for immediate transfer. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- The bridge is moving in the right reward direction from 10k to 30k, but the policy has not yet shown reliable route completion.
- Next meaningful gate is a later checkpoint with shorter mean length / stronger reward, or full-budget completion followed by eval20 only if the best checkpoint is behaviorally plausible.

### 2026-07-06 14:32 +0800

Decision: `CONTINUE` / bridge has a real learning trend, but completion behavior is still unstable.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; 50k log mtime `2026-07-06 14:31:41 +0800`. | Keep running; no restart, no new experiment, no code/config edit. |
| 40k eval | Reward improved to `-419.80 +/- 292.74`; episode length dropped to `3311.70 +/- 864.90`. | First checkpoint with shorter mean length; treat as useful learning evidence, but not enough for eval20. |
| 50k eval | Reward improved again to `-333.30 +/- 211.64`; episode length returned to `3600.00 +/- 0.00`; `New best mean reward!` emitted. | Do not launch eval20 or hard-FLS fine-tune yet; wait for repeated shorter-length checkpoints or full-budget evidence. |
| VecNormalize gate | Current best `best_model.zip` and `vec_normalize.pkl` both have timestamp `2026-07-06 14:31:41.075809391 +0800`. | The 50k model/stat pair is aligned, but not behaviorally strong enough for transfer. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- 40k shows the bridge can sometimes shorten episodes; 50k shows that this has not stabilized yet.
- The next strong signal would be repeated shorter episode lengths, clear success-like rollouts, or a completed run whose aligned best passes eval20.

### 2026-07-06 14:36 +0800

Decision: `CONTINUE` / 60k is reward-only improvement; still not an eval20 or transfer checkpoint.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; 60k log mtime `2026-07-06 14:36:09 +0800`. | Keep running; no restart, no new experiment, no code/config edit. |
| 60k eval | Reward improved to `-249.82 +/- 222.29`; episode length remains `3600.00 +/- 0.00`; `New best mean reward!` emitted. | Treat as reward learning without stable route-completion evidence. Do not run eval20 or hard-FLS fine-tune. |
| VecNormalize gate | Current best `best_model.zip` and `vec_normalize.pkl` both have timestamp `2026-07-06 14:36:09.449667145 +0800`. | The 60k model/stat pair is aligned, but the behavioral gate is still unmet. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- Reward is monotonically improving from 30k to 60k, but 50k and 60k returning to full length means the policy is not yet reliably finishing the bridge task.
- Continue monitoring for repeated shorter lengths or a later best that is strong enough to justify eval20.

### 2026-07-06 14:45 +0800

Decision: `CONTINUE` / reward-length mismatch warning; no eval20.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; 80k log mtime `2026-07-06 14:44:46 +0800`. | Keep running; no restart, no new experiment, no code/config edit. |
| 70k eval | Reward reached `9.76 +/- 243.59`; episode length stayed `3600.00 +/- 0.00`; `New best mean reward!` emitted. | Mark as reward/length mismatch risk: positive reward without route-completion evidence. |
| 80k eval | Reward regressed to `-227.49 +/- 429.33`; episode length stayed `3600.00 +/- 0.00`; no new best emitted. | Do not run eval20 or hard-FLS fine-tune; continue waiting for behaviorally plausible checkpoints. |
| VecNormalize gate | Current best remains the 70k save event; `best_model.zip` and `vec_normalize.pkl` are both from `2026-07-06 14:40:31 +0800` within milliseconds. | Treat the pair as checkpoint-aligned for future inspection, but the behavioral gate is unmet. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- A positive train-time reward at full episode length is not a success signal for this task.
- The bridge should continue to 600k unless repeated later checkpoints confirm that reward improvement is detached from success/length, in which case the next intervention should be reward/curriculum redesign rather than evaluator relaxation.

### 2026-07-06 14:55 +0800

Decision: `CONTINUE` / sustained reward-length mismatch through 100k; no eval20.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; 100k log mtime `2026-07-06 14:53:36 +0800`. | Keep running; no restart, no new experiment, no code/config edit. |
| 90k eval | Reward `-1.85 +/- 229.52`; episode length stayed `3600.00 +/- 0.00`; no new best emitted. | Continue monitoring; still no behaviorally plausible checkpoint. |
| 100k eval | Reward improved to `128.36 +/- 548.79`; episode length stayed `3600.00 +/- 0.00`; `New best mean reward!` emitted. | Treat as stronger reward/length mismatch, not success evidence. Do not run eval20 or hard-FLS fine-tune. |
| VecNormalize gate | Current best `best_model.zip` and `vec_normalize.pkl` both have timestamp `2026-07-06 14:53:36.017766711 +0800`. | The 100k model/stat pair is aligned, but the behavioral gate is still unmet. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- 70k and 100k both produced positive train-time reward while episode length stayed full, so eval20 would mostly test a known mismatch rather than a candidate policy.
- If 120k/150k remain positive-reward/full-length, prepare a bridge reward/curriculum redesign that tightens completion/progress coupling instead of relaxing success or evaluator semantics.

### 2026-07-06 15:05 +0800

Decision: `CONTINUE` current run, but prepare bridge reward/curriculum v2.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; 120k log mtime `2026-07-06 15:04:16 +0800`. | Keep current run alive for more evidence; no restart or eval20. |
| 110k eval | Reward `-245.42 +/- 255.03`; episode length stayed `3600.00 +/- 0.00`; no new best emitted. | Confirms 100k positive reward was not stable. |
| 120k eval | Reward `-141.26 +/- 328.55`; episode length stayed `3600.00 +/- 0.00`; rollout length around `3520` but eval still full-length. | Behavioral gate remains unmet; no eval20 and no hard-FLS fine-tune. |
| VecNormalize gate | Current best remains 100k: `best_model.zip` and `vec_normalize.pkl` timestamp `2026-07-06 14:53:36.017766711 +0800`. | Aligned best exists, but should not be used for transfer/eval until behavior improves. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` / CUDA OOM patterns in `run.log`. | `CONTINUE`. |

Notes:

- The run is healthy, so it is worth letting it continue toward 150k/full budget for evidence.
- The repeated full-length evals from 70k to 120k are enough to start preparing bridge v2: reward/curriculum should tighten progress-to-next-waypoint and completion coupling, rather than relaxing success/evaluator semantics.

### 2026-07-06 15:10 +0800

Decision: `CONTINUE` v1, create bridge v2 reward-only candidate.

| Item | Evidence | Action |
| --- | --- | --- |
| Runtime | `go_20260706_140900_ouc-server_wpn_chain_long_fls_bridge_s11_sac` remains in tmux; latest visible train-time eval is 130k. | Keep v1 running for evidence; no stop/restart/eval20. |
| 130k eval | Reward `-140.34 +/- 242.60`; episode length stayed `3600.00 +/- 0.00`. | Sustained reward-length mismatch remains unresolved. |
| v2 config | Added `waypoint_nav/robustness/chain_long_fls_bridge_v2`: same 4 waypoint / 3 target-leg FLS bridge task, reward weights/configs only. | Validate locally, then submit as a parallel remote candidate if validation passes and a GPU slot is available. |
| Reward hypothesis | Increase time/completion pressure, lower far-distance speed/heading/proximity credit, keep success/termination/evaluator unchanged. | Use v2 to test whether reward-best can be pulled back toward route completion before hard-FLS fine-tuning. |

Validation:

- `pytest tests/integration/test_config_preset_contracts.py -q`: `202 passed, 1 warning`.
- `validate_env.py --config waypoint_nav/robustness/chain_long_fls_bridge_v2 --episodes 20 --verbose`: `PASSED`; mean reward `-2441.74 +/- 265.80`; mean step reward `-0.6783 +/- 1.1478`; all 20 random episodes reached `3600` steps, as expected for random policy.
- Config sanity: observation dimension `45`, `n_waypoints=4`, threshold `8.0`, FLS enabled, components `vehicle,current,fls,energy`.

### 2026-07-06 15:20 +0800

Decision: `CONTINUE` v1; hold v2 despite validation pass.

| Item | Evidence | Action |
| --- | --- | --- |
| 140k eval | Reward `172.15 +/- 236.94`; episode length still `3600.00 +/- 0.00`; new best emitted. | Still reward-length mismatch. |
| 150k eval | Reward `862.34 +/- 1058.72`; episode length improved to `3362.90 +/- 711.30`; new best emitted. | First strong behavioral signal from v1; wait for repeat at 160k/170k or fuller-budget evidence before eval20/fine-tune. |
| VecNormalize gate | `best_model.zip` and `vec_normalize.pkl` both timestamp `2026-07-06 15:16:02.587456426 +0800`. | The 150k checkpoint pair is aligned. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` patterns in `run.log`; tmux session remains alive. | `CONTINUE`; do not stop/restart. |
| v2 status | `chain_long_fls_bridge_v2` is committed and validation-passed, but not launched. | Hold v2 while v1 is improving; launch v2 only if v1 regresses to full-length mismatch or aligned best fails later eval20. |

### 2026-07-06 15:22 +0800

Decision: `CONTINUE` v1; keep v2 on standby.

| Item | Evidence | Action |
| --- | --- | --- |
| 160k eval | Reward `1006.01 +/- 1018.28`; episode length `3454.60 +/- 436.20`; new best emitted. | This repeats the shorter-episode signal from 150k, though variance is still high. |
| VecNormalize gate | `best_model.zip` and `vec_normalize.pkl` both timestamp `2026-07-06 15:20:39.785261077 +0800`. | The 160k checkpoint pair is aligned. |
| Error scan | No `Traceback` / `OOM` / `Killed` / `NaN` / `Inf` patterns in `run.log`. | `CONTINUE`; do not stop/restart or launch v2 yet. |
| Next decision | Need either repeated stable shorter lengths at 170k/180k, a fuller-budget aligned best, or a controlled eval20 snapshot before hard-FLS fine-tune. | Hold reward changes while the current reward is starting to work. |

### 2026-07-06 15:50 +0800

Decision: v1 partial success but `eval20` failed; launch v2 reward curriculum, keep v1 running as evidence.

| Item | Evidence | Action |
| --- | --- | --- |
| v1 train-time eval | 170k refreshed best: reward `1401.96 +/- 1428.62`, length `3303.40 +/- 598.00`; 180k stayed shorter at reward `361.20`, length `3275.10`; 190k/210k regressed to full-length windows. | Freeze 170k best for diagnostic eval20; do not hard-FLS fine-tune directly from train-time eval. |
| Snapshot | `model_snapshot/best_model.zip` and `vec_normalize.pkl` copied from the v1 output; source mtime for both was `2026-07-06 15:25:13.523099527 +0800`; sha256 recorded in `SNAPSHOT_MANIFEST.txt`. | Evaluation uses frozen snapshot paths, avoiding ambiguity if training later refreshes best. |
| Eval run | `go_20260706_153155_ouc-server_eval_wpn_chain_long_fls_bridge_170k_s11` finished exit `0`; result dir `algorithms/baseline/result/waypoint_nav/robustness/chain_long_fls_bridge_sac_seed11_20260706_140905_eval20_170k_diag_20260706_1530`. | Treat as diagnostic evidence, not confirmation. |
| Eval result | `6/20` success, success rate `0.30`, mean reward `1655.85 +/- 1474.30`, mean length `3184.95`; all 14 failures were `max_steps_exceeded`; no collisions or attitude failures in the split. | v1 has real partial arrival ability but is not usable enough for hard-FLS fine-tune or seed confirmation. |
| Eval consistency | `success_source=termination.success`; `vec_normalize_loaded=true`; 101 PNG visual evidence files generated. | Failure is an RL/trainability timeout issue, not evaluator/wrapper mismatch. |
| Next branch | `chain_long_fls_bridge_v2` is already committed and validation-passed. | Submit v2 as the next reward-curriculum pilot; keep v1 alive to full budget for later-best comparison. |

### 2026-07-06 15:52 +0800

Decision: v2 reward-only bridge pilot submitted; monitor v1 and v2 in parallel.

| Item | Evidence | Action |
| --- | --- | --- |
| Git sync | Submit used `--sync`; remote HEAD is `e6cef68` (`docs: record waypoint bridge eval20 failure`). | v2 runs from committed main, no remote-only code edits. |
| Launch | `go_20260706_155112_ouc-server_wpn_chain_long_fls_bridge_v2_s11_sac` on OUC GPU0; scenario `waypoint_nav/robustness/chain_long_fls_bridge_v2`; output `algorithms/baseline/output/waypoint_nav/robustness/chain_long_fls_bridge_v2_sac_seed11_20260706_155116`. | Treat as the next reward-curriculum pilot after v1 eval20 partial failure. |
| Command | `python algorithms/baseline/drl/train.py --scenario waypoint_nav/robustness/chain_long_fls_bridge_v2 --algo sac --timesteps 600000 --n-envs 1 --seed 11 --config algorithms/baseline/drl/configs/sac.yaml --env-validation-id 2026-07-06_chain_long_fls_bridge_v2_validation_pass`. | Scenario is config-driven; no environment difficulty is embedded in algorithm YAML or ad hoc command text. |
| Startup | Log confirms `VecNormalize: normalize_obs=True, normalize_reward=False`, SAC on CUDA, actor input dimension `45`, action output dimension `3`, and the expected output directory. Error scan is clean at startup. | `CONTINUE`; wait for train-time eval windows before deciding eval20 or another reward edit. |
| Monitoring rule | Compare early v2 windows against v1: reward alone is not enough; shorter episode length and later eval20 success are required. | Do not start hard-FLS fine-tune, seed confirmation, v3, or eval20 automatically. |

### 2026-07-06 15:56 +0800

Decision: `WAIT` for more v2 evidence; both bridge runs are healthy.

| Item | Evidence | Action |
| --- | --- | --- |
| v1 latest | v1 reached 230k. Recent windows: 220k reward `583.91 +/- 246.99`, length `3600.00`; 230k reward `612.93 +/- 1002.97`, length `3355.90 +/- 732.30`. | Still a high-variance partial signal after the 170k eval20 failure; keep running for later-best evidence, but do not fine-tune or confirm. |
| v1 gate | `best_model.zip` and `vec_normalize.pkl` remain aligned at `2026-07-06 15:25:13.523099527 +0800`, matching the 170k best snapshot. Error keyword scan is clean. | No runtime/evaluation mismatch; current failure mode remains trainability timeout/partial success. |
| v2 first eval | 10k eval reward `-748.49 +/- 155.73`, episode length `3600.00`; first best saved with aligned `best_model.zip` and `vec_normalize.pkl` timestamp `2026-07-06 15:55:51.825305300 +0800`. | Too early to judge. Use later 50k-150k length trend, not 10k reward alone. |
| v2 gate | Error keyword scan is clean; scenario, VecNormalize, CUDA, and 45-dim FLS observation were already confirmed at startup. | `WAIT`; automation will notify only if v2 produces a clear shorter-length trend, crashes, or completes. |

### 2026-07-06 16:03 +0800

Decision: `WAIT` / `CONTINUE`; no eval20, fine-tune, or v3 trigger yet.

| Item | Evidence | Action |
| --- | --- | --- |
| Resource state | OUC is busy: GPU0/1/2 have light Python training load and GPU3 is saturated by a large Python process; 5090/2080ti status checks closed the SSH connection. | Do not start another long run in this window; keep monitoring the two active bridge candidates. |
| v1 latest | v1 reached 240k. 220k reward `583.91 +/- 246.99`, length `3600.00`; 230k reward `612.93 +/- 1002.97`, length `3355.90`; 240k reward `485.49 +/- 549.56`, length `3600.00`. | The 170k eval20 failure still dominates; later train-time evals remain partial/unstable and are not a new eval20 candidate. |
| v1 gate | `best_model.zip` and `vec_normalize.pkl` are still aligned at `2026-07-06 15:25:13.523099527 +0800`; no error keywords in `run.log`. | Runtime healthy; continue to gather later-best evidence. |
| v2 latest | 20k eval reward `-893.36 +/- 114.14`, length `3600.00`; no new best after the 10k save. | Early v2 is still full-length. Wait for at least 50k-100k before judging reward design. |
| v2 gate | First best/model stats remain aligned at `2026-07-06 15:55:51.825305300 +0800`; error scan clean. | Continue; do not alter reward again until v2 has enough evidence. |

### 2026-07-06 16:11 +0800

Decision: launch one training-side warm-start candidate; still no eval20 or reward edit.

| Item | Evidence | Action |
| --- | --- | --- |
| v1 latest | v1 reached 250k: reward `761.97 +/- 1094.75`, length `3569.90 +/- 90.30`; best/stat pair still the 170k checkpoint from `2026-07-06 15:25:13 +0800`. | Continue v1 as later-best evidence only; no new eval20 candidate. |
| v2 latest | v2 reached 30k: reward `-798.13 +/- 214.31`, length `3600.00`; no new best after 10k. | Continue v2; still too early and full-length. |
| Warm-start preflight | `obstacle_sparse_static` FLS base has aligned `best_model.zip` and `vec_normalize.pkl` from `2026-07-05 01:26:31 +0800`; dry-load into `chain_long_fls_bridge_v2` succeeded with obs dim `45` and action dim `3`. | Use it as a training-side candidate, not as a claim or environment change. |
| Launch | Submitted `go_20260706_161037_ouc-server_wpn_chain_long_fls_bridge_v2_flsbase_s11_sac` on OUC GPU3 from main `f22c44e`. Command uses the same v2 scenario, SAC seed `11`, 600k steps, `--pretrained .../obstacle_sparse_static.../best_model.zip`, and `--pretrained-lr 0.00003`. | Compare warm-start against non-pretrained v2 on route-completion length and later eval20 success. |
| Startup gate | Tail confirms v2 scenario, pretrained model loaded, pretrained VecNormalize loaded, SAC 45-dim observation / 3-dim action architecture, and output `algorithms/baseline/output/waypoint_nav/robustness/chain_long_fls_bridge_v2_sac_seed11_20260706_161044`; error scan clean. | `CONTINUE`; automation should monitor this third bridge candidate. |

### 2026-07-06 16:16 +0800

Decision: `CONTINUE` warm-start candidate; promising length signal, not an eval20 candidate.

| Item | Evidence | Action |
| --- | --- | --- |
| v2_flsbase 10k | First eval reward `-1611.50 +/- 2299.61`, episode length `2409.60 +/- 1511.61`; rollout mean length around `1530` at 6k steps. | This is much shorter than non-pretrained v2's full-length 10k/20k/30k evals, but variance is too high and reward is worse. Keep running. |
| VecNormalize gate | `best_model.zip` and `vec_normalize.pkl` saved together at `2026-07-06 16:15:51.354053801 +0800`; error scan is clean. | Candidate is valid for later comparison if it repeats shorter lengths and improves reward. |
| Next decision | Need repeated shorter eval windows plus later eval20 success before hard-FLS fine-tune. | No eval20, v3, seed confirmation, or reward edit from this first checkpoint. |

### 2026-07-06 16:20 +0800

Decision: `INSPECT` v1 270k with frozen eval20; `CONTINUE` v2/v2_flsbase.

| Item | Evidence | Action |
| --- | --- | --- |
| v1 new best | v1 reached 270k: reward `1703.68 +/- 1424.52`, episode length `2980.30 +/- 905.20`; `best_model.zip` and `vec_normalize.pkl` refreshed together at `2026-07-06 16:18:38.330262403 +0800`. | Freeze and run diagnostic eval20, because this is stronger than the failed 170k snapshot. |
| v1 snapshot | Copied 270k `best_model.zip` and `vec_normalize.pkl` into `algorithms/baseline/result/waypoint_nav/robustness/chain_long_fls_bridge_sac_seed11_20260706_140905_eval20_270k_diag_20260706_1619/model_snapshot/`; sha256 `b5e8d891...911fe` and `7469fd53...6cea7`. | Snapshot prevents ongoing training from changing the evaluated checkpoint. |
| v1 eval20 launch | Submitted `go_20260706_162017_ouc-server_eval_wpn_chain_long_fls_bridge_270k_s11` on GPU2 with explicit snapshot model and snapshot VecNormalize; startup tail confirms VecNormalize loaded and initial-state plot saved. | Wait for final `evaluation.json` / `episodes.tsv`; do not hard-FLS fine-tune or confirm until eval20 result. |
| v2 latest | v2 reached 40k reward `-663.30 +/- 470.49`, length `2665.20`; 50k reward `-529.28 +/- 249.35`, length `3380.80`; best/stat pair aligned at `2026-07-06 16:15:01 +0800`. | v2 is starting to shorten episodes but reward remains negative; continue, no eval20. |
| v2_flsbase latest | 10k remains the only eval; rollout lengths stay around `1.5k` through 17.8k steps. | Continue to 20k/30k; early length signal is promising but not stable evidence. |

### 2026-07-06 16:36 +0800

Decision: `INSPECT` v1 latest-best eval20 failed; `CONTINUE` v2/v2_flsbase, no hard-FLS fine-tune.

| Item | Evidence | Action |
| --- | --- | --- |
| v1 eval20 completion | `go_20260706_162017_ouc-server_eval_wpn_chain_long_fls_bridge_270k_s11` finished exit `0`; result dir `algorithms/baseline/result/waypoint_nav/robustness/chain_long_fls_bridge_sac_seed11_20260706_140905_eval20_270k_diag_20260706_1619`. | Treat as diagnostic evidence only. Do not promote to confirmation, hard-FLS fine-tune, or multi-seed. |
| Snapshot note | Directory name says `270k`, but source snapshot mtime `2026-07-06 16:18:38 +0800` matches the later v1 `280k` train-time `New best` window (`2128.98 +/- 1582.43`, length `3045.90`). | Record by snapshot hash/path, not by the approximate step label. Do not duplicate another 280k eval20. |
| Eval result | `11/20` success, success rate `0.55`, mean reward `2367.57 +/- 1543.89`, mean length `3109.2`. Failure split: `11 success`, `9 max_steps_exceeded`; no collision/attitude failure in this eval20. | v1 has real partial route-completion ability, but is far below the `>=0.80` gate. |
| Eval consistency | `success_source=termination.success`; `vec_normalize_loaded=true`; `evaluation.json`, `episodes.tsv`, and `metrics/results_summary.json` are present; 101 PNG visual evidence files generated. Snapshot sha256: model `b5e8d8914f42046233da78fd42f854868b4a4b713bf94c37d988ae37c74911fe`, VecNormalize `7469fd535120fd95b1507339dcb945dcd8774a68cdd55f70e6c3c8f88a76cea7`. | Evaluation is trustworthy enough for a training-monitor verdict; failure is trainability/timeout, not evaluator mismatch. |
| Reward term read | Successful episodes have `r_waypoint_bonus=324` and `r_success=2560`; failed episodes average `r_waypoint_bonus=180`, `r_success=0`, `r_time=-180`, and much higher control penalty. | Failures usually reach some waypoints but time out before full-chain completion. Next reward/curriculum should strengthen later-leg completion and reduce non-completing dense credit, not relax success. |
| v1 later train-time windows | After the snapshot, v1 showed 290k reward `1351.55` length `3181.20`, 300k reward `-126.08` length `3247.10`, and 310k reward `1514.41` length `3112.20`. | Continue v1 to full budget for evidence, but do not start another eval20 until a substantially stronger aligned best appears. |
| v2 latest | v2 reached 80k with improving reward (`-479.53` at 60k, `-396.58` at 70k, `-288.13` at 80k) but length is still full at those windows; best/stat pair aligned at `2026-07-06 16:29:33 +0800`. | Keep running; wait for 100k-150k behavioral signal before eval20 or another reward edit. |
| v2_flsbase latest | Warm-start candidate reached 40k: 20k reward `-992.55`, length `3004.00`; 30k reward `-835.34`, length `2565.70`; 40k reward `-779.53`, length `2992.10`; best/stat pair aligned at `2026-07-06 16:28:56 +0800`. | Shorter-length signal is present but reward remains negative and high variance. Continue; do not evaluate yet. |
| Automation | `gym-ocean-fls-bridge-monitor` updated to remove the completed eval run and monitor only v1/v2/v2_flsbase. | Heartbeat should notify only on new best/clear judgment evidence, completion, runtime fault, or VecNormalize mismatch. |

Current verdict:

- `v1`: `INSPECT` for latest-best eval20 failure; continue only as a source of later evidence.
- `v2`: `WAIT/CONTINUE`; reward trend improves, but behavioral completion is not established.
- `v2_flsbase`: `WAIT/CONTINUE`; training-side warm-start has shorter episodes, but is not yet a usable policy.
- Next intervention, if all three plateau, should be a reward/curriculum v3 focused on later waypoint legs and non-completion dense-credit leakage.

### 2026-07-06 16:52 +0800

Decision: v2_flsbase short-length signal is attitude early-stop; launch v3 stability-first reward curriculum.

| Item | Evidence | Action |
| --- | --- | --- |
| v2_flsbase train-time signal | v2_flsbase reached 70k with reward `-573.78 +/- 921.02`, episode length `1274.80 +/- 1556.66`, and an aligned best/stat pair from `2026-07-06 16:42:00 +0800`. | The short length needed diagnosis before treating it as progress. |
| Snapshot eval5 | Frozen snapshot result dir `algorithms/baseline/result/waypoint_nav/robustness/chain_long_fls_bridge_v2_sac_seed11_20260706_161044_eval5_70k_diag_20260706_1644`; model sha `6ed41be581147c4464225cc5f015aa5ba246f8cb64906c7125eef148091ee492`, VecNormalize sha `24717ecb101dace43035d2b8b0697e760373902920d2714b9c405cd79b1082b6`. | Snapshot protects the diagnosis from ongoing best refreshes. |
| Eval5 result | `0/5` success, success rate `0.0`, mean reward `-720.50 +/- 624.42`, mean length `1665.4`. Failure split: `3 attitude_exceeded`, `2 max_steps_exceeded`; `success_source=termination.success`, `vec_normalize_loaded=true`, 26 PNG visual evidence files. | Do not run eval20 or hard-FLS fine-tune from v2_flsbase 70k; short episodes are mostly instability. |
| Failure detail | The attitude failures hit pitch around `70.2-70.4 deg` against max pitch `69.9 deg`. Reward excerpts show no waypoint/success bonus in the early-stop episodes and high stability/control penalties. | Next reward iteration should start attitude guard earlier and lower speed/heading drive, not relax termination. |
| v3 config | Added `waypoint_nav/robustness/chain_long_fls_bridge_v3`; same 4 waypoint / 3 target-leg / FLS bridge task, reward weights/configs only. Validation: `test_config_preset_contracts.py` passed `204/204`; random rollout 20 passed with mean reward `-2647.39 +/- 332.71`, mean step reward `-0.7354`, all random episodes `3600` steps, reward signal normal. | v3 is valid as a reward-curriculum pilot input. |
| v3 launch | Submitted `go_20260706_165228_ouc-server_wpn_chain_long_fls_bridge_v3_flsbase_s11_sac` on OUC GPU2 from main `a2d7168`; scenario `waypoint_nav/robustness/chain_long_fls_bridge_v3`; output `algorithms/baseline/output/waypoint_nav/robustness/chain_long_fls_bridge_v3_sac_seed11_20260706_165235`. Command uses FLS base warm-start and lower `--pretrained-lr 0.00002`. | Monitor 10k-100k windows; freeze eval only if stability improves and completion-like evidence appears. |
| Startup gate | Tail confirms pretrained model and pretrained VecNormalize loaded, `normalize_obs=True`, `normalize_reward=False`, SAC actor input dim `45`, action dim `3`, and CUDA active. | `CONTINUE`; no eval20, confirmation, or hard-FLS fine-tune yet. |

Monitoring rule:

- v3 success signal requires fewer attitude failures plus improving reward and shorter length; short length alone is now known to be unsafe.
- If v3 still attitude-fails, next change should reduce control saturation / pitch drive further or inspect vehicle-control dynamics.
- If v3 stays stable but full-length, next change should restore arrival pressure while keeping the earlier attitude guard.

### 2026-07-06 17:25 +0800

Decision: `INSPECT` v1 350k snapshot underperforms the 270k/280k snapshot; `WAIT/CONTINUE` v3.

| Item | Evidence | Action |
| --- | --- | --- |
| v1 350k train-time best | v1 reached 350k with train-time eval reward `2421.96 +/- 1964.57`, length `2807.30 +/- 586.57`; `best_model.zip` and `vec_normalize.pkl` were aligned at `2026-07-06 16:49:08 +0800`. | Freeze as diagnostic evidence because it looked stronger than the previous evaluated snapshot. |
| v1 350k snapshot | Frozen result dir `algorithms/baseline/result/waypoint_nav/robustness/chain_long_fls_bridge_sac_seed11_20260706_140905_eval20_350k_diag_20260706_1705`; model sha `34acda0aef17afae9cdf750d85b59dfa181ff74f80d95370acba652460da11a1`; VecNormalize sha `819d0d4d5226396140b232f61a1c5635cded04a52e3e4b5b39245897d212574e`. | Snapshot is valid and VecNormalize-matched; compare by snapshot hash, not just step label. |
| v1 350k eval20 partial | CPU eval20 had reached `18/20` episodes before SSH monitoring failed; visible result was `5/18` successes. Even if episodes 19 and 20 both succeed, the best possible final result is `7/20`, below the earlier evaluated `11/20` snapshot. | Do not promote 350k to confirmation or hard-FLS fine-tune. Wait for SSH recovery only to read final `evaluation.json` / `episodes.tsv`, not to change this decision. |
| v1 later train-time windows | 360k reward `33.18`, length `3600`; 370k reward `827.63`, length `3405`; 380k reward `998.87`, length `3258`. None exceeded the aligned 350k best. | Keep v1 running only for completion evidence; do not launch another eval20 without a substantially stronger aligned best. |
| v3 early trend | v3_flsbase train-time eval improved monotonically through the visible windows: 10k `-2108.42`, 20k `-1276.15`, 30k `-1111.72`, 40k `-882.13`; all refreshed aligned best/model stats. Episode length remained long/high-variance: 3091.90, 2411.40, 2857.40, 3008.10. | Continue v3 to at least 100k before deciding eval5/eval20 or another reward edit. This is an improving stability-first signal, not a usable model. |
| Runtime monitor | After the 18/20 eval read, repeated SSH checks to OUC failed with `Connection closed by 111.228.32.202 port 6000` or banner timeout. 5090 also closed SSH; 2080ti check succeeded but remote main was only at `881d571` and the node is unsuitable for the current long FLS bridge run. | Treat as monitor-chain `BLOCKED/INSPECT`, not training failure. Do not submit new remote work until OUC or another suitable host is reliably reachable. |

Next decision rule:

- If OUC SSH recovers, first read the 350k final `evaluation.json` / `episodes.tsv` for completeness, then resume normal monitor.
- If v3 reaches 100k with improving reward and fewer attitude failures, freeze a small diagnostic eval first; if it stays long/full-length, keep training; if it attitude-fails like v2_flsbase, design v4 by further reducing control saturation / pitch drive rather than relaxing termination.
