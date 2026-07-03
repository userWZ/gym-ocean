---
name: experiment-execution
description: >-
  把 Gym-Ocean 训练/评估/sanity 提交到远程 GPU 执行,并编排 pilot 候选搜索、多 seed/多配置队列
  和只读 heartbeat 监控生命周期。覆盖 5090/ouc-server/2080ti 节点选择、Git-only 同步、worktree
  映射、submit/status/tail、OOM retry、overnight。用户要求远程执行/不在本地训练时使用。
---
# Gym-Ocean Experiment Execution

## 治理元数据

```yaml
tier: daily
status: active
scope: 远程 GPU 执行为 daily;pilot 搜索 / 队列 / heartbeat 监控为 formal 子能力
tool_generated_artifacts:
  - ".remote_runs/<run> / status / tail : scripts/remote_gpu/remote_experiment.py"
  - "RUN_CONTEXT / metrics / config 快照(运行时,可能在远程) : algorithms/baseline/drl/train.py"
```

## 目标

本地只做编排、检查、同步和结果解读,重训练/长评估放远程。本 skill 不写代码,只调用已有入口、
通过 Git/Gitee 对齐已提交 HEAD、提交任务、查看日志和拉取结果。

## A. 远程执行(原 remote-experiment-runner,daily)

固定节点:

- `5090`(RTX 5090 D):单卡正式训练、快速强算力验证。默认 GPU `0`。
- `ouc-server`(4×RTX 3090):多 seed、多配置、批量队列。默认 GPU `0,1,2`,`3` 忙则避开。
- `2080ti`(RTX 2080 Ti):仅轻量 sanity / pipeline smoke / 小预算 pilot。默认 GPU `0`。

纪律:

- 远程只跑 Git/Gitee 已提交并同步的 HEAD;代码只在本地改,不 scp/rsync 代码、不在远程改代码。
- worktree → 远程目录自动映射;映射失败才用 `--remote-dir`。
- 先小预算 sanity,再完整训练(SANITY_FIRST)。
- 大产物写 `algorithms/<method>/output/`,result 目录只记 pointer;跨 worktree 默认只拉 result summary。

## B. Pilot 候选搜索(原 training-pilot-search,formal)

- 前提:`TRAINING_CONTRACT.md` + `ENV_DEPENDENCIES.json` 就绪(否则降级 exploratory)。
- 每个 candidate 一句 hypothesis;只改 contract 允许的训练侧参数 / 算法变体 / CLI 覆盖。
- 成功、失败、OOM、crash 都写 `results.tsv` 和 `metrics/results_summary.json`。
- 指标变好或持平但更简单/更省资源则 keep;胜出候选进入 `experiment-evidence` confirmation。
- 不把一次 pilot 的 CLI 覆盖提升为共享 `default.yaml`,不把 pilot 写成 claim。

## C. 多 job 队列(原 training-queue,formal)

- 使用条件:>5 个 job、多 seed/多配置 grid、baseline→candidate→ablation 阶段依赖、需要 OOM retry / overnight。
- 状态机:`planned → pending → running → completed`,`failed_oom → pending/stuck`,`failed_other → stuck`。
- 多 job 队列由编排器(`run_drl_benchmark.py` / 远程编排)在 benchmark run 根写
  `queue_manifest.yaml` + `queue_state_worker_<n>.json`;每 job 记录 scenario、algorithm_config、CLI 覆盖、seed、
  预算、`env_validation_id`、expected outputs。单 seed `train.py` run 不写 per-run 队列。细则见 `references/queue-and-automation.md`。

## D. 只读 heartbeat 监控生命周期(原 experiment-automation-manager,formal)

- 远程任务预计 >10-15 分钟时创建只读 heartbeat/cron;automation = 闹钟,判断交给 `training-monitor`。
- 维护 `reports/AUTOMATION_STATE.json`;连续 3 次 SSH/路径失败写 `blocked_reason` 并通知,不静默重试。
- automation prompt 必须只读:禁止启动新实验、同步代码、改代码/配置/evaluator/环境。
- `COMPLETED`/`BLOCKED` 时关闭或暂停 automation。细则见 `references/queue-and-automation.md`。

## 常用命令

```bash
python3 scripts/remote_gpu/remote_experiment.py inventory
python3 scripts/remote_gpu/remote_experiment.py check <host>
python3 scripts/remote_gpu/remote_experiment.py sync <host> --dry-run
python3 scripts/remote_gpu/remote_experiment.py submit <host> --name <run_id> --sync --gpus <ids> -- <command>
python3 scripts/remote_gpu/remote_experiment.py status <host>
python3 scripts/remote_gpu/remote_experiment.py tail <host> <remote_run_id>
```

## 硬规则

- 不把算法实现放回 `gym_ocean/`;训练/评估入口维护在 `algorithms/`。
- 禁止绕过 Git/Gitee 同步代码;远程目录只对齐已提交 HEAD。
- 禁止把环境定义写进远程命令或算法 config;远程命令只引用已有 scenario、算法 config、显式 CLI 覆盖。
- `2080ti` 不承担长时间稳定运行或高显存任务。
- 不为未批准实验或非标准 layout 的 run 创建 automation;automation 不做研究决策、不扩预算。
- 远程 `.remote_runs/<run_id>/` 只作日志/运行指针,本地标准 result layout 才是审计/claim 入口。
