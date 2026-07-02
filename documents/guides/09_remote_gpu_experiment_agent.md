---
title: 远程 GPU 实验操作指南
version: 1.0.0
created: 2026-04-20
updated: 2026-06-25
author: Wang Zihao
status: draft
---

# 远程 GPU 实验操作指南

本文档定义 Gym-Ocean 中 `remote_experiment.py` 的远程 GPU 操作方式。本地机器只负责同步代码、提交任务、查看日志和拉回结果；训练与评估默认在远程 GPU 服务器执行。

日常实验的完整纪律、预设模板、结果模板、监控模板、结果同步和分析模板见 `documents/guides/10_experiment_execution_standard.md`。本文只保留远程节点和脚本用法。

## 设计来源

参考 `Auto-claude-code-research-in-sleep` 的实验队列思想，Gym-Ocean 的远程实验应拆成：实验计划、远程提交、状态监控、结果同步和分析记录。每次正式训练前先做 sanity run，避免整夜实验消耗在入口错误或依赖错误上。

参考 `karpathy/autoresearch` 的训练经验，实验应坚持 baseline first、固定预算、固定评估协议和简单可审计的结果文件。训练脚本可以复杂，但实验记录必须能回答：跑了什么、在哪台机器、用哪个 commit/worktree、是否完成、结果在哪里。

## 节点定位

| 节点 | 定位 | 默认 GPU | 状态 |
| --- | --- | --- | --- |
| `5090` | 单卡正式训练、快速验证、强单卡实验 | `0` | 可作为主力单卡节点 |
| `ouc-server` | 多 seed、多配置、批量队列 | `0,1,2` | 可作为多 GPU 队列节点 |
| `2080ti` | 小规模 sanity/smoke test、小预算单卡队列 | `0` | tmux 已可用，但不作为长任务主力 |

`5090` 和 `ouc-server` 已配置 `auv` 环境、CUDA PyTorch、tmux 和仓库 DeployKey。`2080ti` 已配置用户级 tmux，能运行轻量 Python/CUDA 验证和小预算单卡队列，但因显存较小，不建议承担长时间或高显存自动队列。

## 调度入口

统一入口在：

```bash
python3 scripts/remote_gpu/remote_experiment.py
```

常用子命令：

```bash
# 查看节点清单
python3 scripts/remote_gpu/remote_experiment.py inventory

# 检查当前 worktree 对应远程目录的环境
python3 scripts/remote_gpu/remote_experiment.py check 5090
python3 scripts/remote_gpu/remote_experiment.py check ouc-server

# 用 Git 同步当前本地 worktree 的已提交 HEAD 到远程对应目录
python3 scripts/remote_gpu/remote_experiment.py sync 5090

# 提交远程实验
python3 scripts/remote_gpu/remote_experiment.py submit 5090 --name baseline_sanity --sync -- \
  python algorithms/baseline/drl/train.py \
    --scenario path_following/tests/test_path \
    --timesteps 10000 \
    --n-envs 2

# 查看状态和日志
python3 scripts/remote_gpu/remote_experiment.py status 5090
python3 scripts/remote_gpu/remote_experiment.py tail 5090 <run_id>
```

## Worktree 映射

脚本根据当前本地 worktree 目录名自动映射远程目录：

| 本地 worktree | `5090` | `ouc-server` | `2080ti` |
| --- | --- | --- | --- |
| `gym_ocean` | `/home/wzh/gym-ocean` | `/disk1/all_users_sed/yangwj/gym-ocean` | `/home/wzh/gym-ocean` |
| `gym_ocean_pinn` | `/home/wzh/gym_ocean_pinn` | `/disk1/all_users_sed/yangwj/gym_ocean_pinn` | `/home/wzh/gym_ocean_pinn` |
| `gym_ocean_residual_rl` | `/home/wzh/gym_ocean_residual_rl` | `/disk1/all_users_sed/yangwj/gym_ocean_residual_rl` | `/home/wzh/gym_ocean_residual_rl` |
| `gym_ocean_safe_rl` | `/home/wzh/gym_ocean_safe_rl` | `/disk1/all_users_sed/yangwj/gym_ocean_safe_rl` | `/home/wzh/gym_ocean_safe_rl` |
| `gym_ocean_terrain_following` | `/home/wzh/gym_ocean_terrain_following` | `/disk1/all_users_sed/yangwj/gym_ocean_terrain_following` | `/home/wzh/gym_ocean_terrain_following` |

如果某个临时 worktree 没有映射，可用 `--remote-dir` 显式指定远程目录。

## 实验运行规范

每个实验建议分三步：

1. `check`：确认 SSH、GPU、`auv`、PyTorch、`gym_ocean`、Git fetch 都正常。
2. `submit --sync`：先用 Git 对齐远程 worktree，再跑小预算 sanity run，例如 1 万到 5 万步。
3. `submit`：sanity run 通过后，再提交完整预算、多 seed 或多配置实验。

远程运行时，脚本会自动设置：

```bash
PATH=<remote auv env>/bin:$PATH
PYTHONPATH=$PWD
PYTHONUNBUFFERED=1
CUDA_VISIBLE_DEVICES=<selected gpus>
```

这可以避免多 worktree 场景下 editable install 指向错误目录。

## 产物约定

算法产物仍遵循仓库规范：

- 训练产物：`algorithms/<method>/output/`
- 评估与分析结果：`algorithms/<method>/result/`
- 远程调度日志：远程 worktree 下的 `.remote_runs/<run_id>/`

`.remote_runs/<run_id>/` 中包含：

- `run.sh`：实际提交的远程脚本
- `run.log`：标准输出和错误日志
- `command.txt`：原始实验命令
- `git_branch` / `git_head`：运行时分支和提交
- `started_at` / `finished_at` / `exit_code`：运行状态

## 推荐策略

- 需要快速单卡验证或 5090 显存优势时，优先用 `5090`。
- 需要多 seed、多配置并行时，优先用 `ouc-server`，默认避开已占用风险更高的 GPU 3。
- 需要入口 smoke test 或小预算单卡验证时，可以使用 `2080ti`，但不要默认提交长任务。
- 代码只在本机修改；远程设备只做验证和完整实验。
- 只用 Git/Gitee 同步已提交并推送的 HEAD；本地未提交改动不会进入远程实验。
- 不提供本地文件直拷同步或远程目录清理入口。

## Codex Automation 监控

远程任务预计超过 10-15 分钟时，可以让 Codex 做只读定时监控；监控可读取当前
`.agents/skills/` 的 daily monitor / watchdog 规则，但只能由主 Codex 或显式 role card
受控调用。automation 只能执行 `status`、`tail`、读取本地结果文件、追加
`reports/TRAINING_MONITOR.md`，不能启动新实验、同步代码、修改代码/配置/evaluator/metric/环境定义或删除远程产物。

监控记录统一写入：

```text
algorithms/<method>/result/<run_id>/reports/TRAINING_MONITOR.md
```

连续 3 次无法读取远程状态时，标记 `INSPECT` 并停止 automation，等待人工确认。
