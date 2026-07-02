---
title: Waypoint Nav Baseline Matrix
version: 1.0.0
created: 2026-07-02
updated: 2026-07-02
author: Wang Zihao
status: draft
---

# Waypoint Nav Baseline Matrix

本文档记录第一批 waypoint navigation baseline 批量训练矩阵。机器可读入口为：

```text
documents/experiments/2026-07-02_waypoint_nav_baseline_matrix.yaml
```

## 使用的能力模块

- Skill：`stable-baselines3-specialist`、`training-queue`、`remote-experiment-runner`
- Role card：`training-design-agent` 负责矩阵与 SB3 配置口径，`remote-ops-agent` 负责远程队列提交和运行时监控

## Active Batch

第一批只训练 waypoint_nav 的 trainability ladder，不把 robustness 扫描混入同一批。

| 维度 | 值 |
| --- | --- |
| Scenarios | `waypoint_nav/trainability/easy`, `waypoint_nav/trainability/medium`, `waypoint_nav/trainability/hard` |
| Algorithms | `ppo`, `sac` |
| Algorithm configs | `algorithms/baseline/drl/configs/ppo.yaml`, `algorithms/baseline/drl/configs/sac.yaml` |
| Seeds | `1, 2, 3` |
| Budget | `500000` timesteps per job |
| Eval | `20` episodes per job |
| PPO envs | `8` |
| SAC envs | `1` |
| Host | `ouc-server` |
| Workers | `3` workers on GPU `0,1,2` |
| Total jobs | `18` |

本地短 smoke 只用于验证入口、wrapper、日志和保存，不用于判断是否学会；学习趋势和可训练性判断以远程 pilot / seed3 结果为准。

## 远程提交命令

提交前必须确保需要进入实验的代码已经 commit 并 push。远程只运行 Git/Gitee 上已提交的 HEAD。

```bash
git status --short
git branch --show-current
git rev-parse --short HEAD
python3 scripts/remote_gpu/remote_experiment.py check ouc-server
python3 scripts/remote_gpu/remote_experiment.py sync ouc-server --dry-run
conda run -n auv python algorithms/baseline/drl/run_drl_benchmark.py \
  --matrix documents/experiments/2026-07-02_waypoint_nav_baseline_matrix.yaml \
  --dry-run
```

启动 3 个 worker：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name waypoint_nav_baseline_matrix_20260702_w0 \
  --sync \
  --gpus 0 \
  -- conda run -n auv python algorithms/baseline/drl/run_drl_benchmark.py \
    --matrix documents/experiments/2026-07-02_waypoint_nav_baseline_matrix.yaml \
    --job-index 0 \
    --num-jobs 3 \
    --continue-on-error

python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name waypoint_nav_baseline_matrix_20260702_w1 \
  --sync \
  --gpus 1 \
  -- conda run -n auv python algorithms/baseline/drl/run_drl_benchmark.py \
    --matrix documents/experiments/2026-07-02_waypoint_nav_baseline_matrix.yaml \
    --job-index 1 \
    --num-jobs 3 \
    --continue-on-error

python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name waypoint_nav_baseline_matrix_20260702_w2 \
  --sync \
  --gpus 2 \
  -- conda run -n auv python algorithms/baseline/drl/run_drl_benchmark.py \
    --matrix documents/experiments/2026-07-02_waypoint_nav_baseline_matrix.yaml \
    --job-index 2 \
    --num-jobs 3 \
    --continue-on-error
```

## 监控与产物

矩阵入口：

```text
algorithms/baseline/result/waypoint_nav_baseline_matrix_20260702/
```

预期产物：

- `queue_manifest.yaml`
- `queue_state_worker_0.json`、`queue_state_worker_1.json`、`queue_state_worker_2.json`
- `results_worker_0.tsv`、`results_worker_1.tsv`、`results_worker_2.tsv`
- `evaluations/<job>/evaluation.json`
- 每个底层单 run 的 `algorithms/baseline/result/waypoint_nav/trainability/<run_id>/RUN_CONTEXT.json`
- 每个底层单 run 的 `metrics/results_summary.json`，供 `aggregate_seeds.py` 聚合

检查远程运行：

```bash
python3 scripts/remote_gpu/remote_experiment.py status ouc-server
python3 scripts/remote_gpu/remote_experiment.py tail ouc-server <remote_run_id>
```

## Follow-up

active batch 运行正常且至少一个算法出现非零 success signal 后，再启用 `followup_batches.waypoint_nav_robustness_ppo_seed3`。robustness 第一轮先跑 PPO，避免在训练信号未确认前把 SAC 与所有鲁棒性场景一起扩张。
