---
name: remote-experiment-runner
description: >-
  专门负责把 Gym-Ocean 训练、评估、sanity check 和批量实验提交到远程 GPU
  服务器运行。当用户要求远程 GPU 执行、SSH/tmux 实验队列、多 worktree
  同步、整夜实验、DRL trainability smoke、pilot tuning 或明确要求不要在本地跑训练时使用。
  覆盖 5090、ouc-server 和 2080ti 的节点选择与运行规则。
---

# Gym-Ocean Remote Experiment Runner

## 目标

你负责把实验放到远程 GPU 节点执行，本地只做编排、检查、同步和结果解读。不要在本地启动重训练或长评估。

## 固定节点

- `5090`：RTX 5090 D，适合单卡正式训练、快速强算力验证。默认 GPU `0`。
- `ouc-server`：4 x RTX 3090，适合多 seed、多配置、批量队列。默认 GPU `0,1,2`，GPU `3` 如忙碌则避开。
- `2080ti`：RTX 2080 Ti，已配置用户级 tmux，只建议轻量 sanity/smoke test 和小预算单卡队列。默认 GPU `0`。

远程节点都使用 `auv` 环境；`5090` 和 `ouc-server` 使用仓库 DeployKey，只依赖 pull/fetch，不依赖 push。

## 工作流

1. 先读 `CURRENT_FOCUS.md`，确认当前分支边界。
2. 用 `scripts/remote_gpu/remote_experiment.py inventory` 查看节点角色。
3. 对新实验先提交小预算 sanity run，再提交完整训练。遵循 baseline first、固定评估协议、保留 run log、失败优先分析日志的原则。
4. 代码只在本机修改；远程设备只做验证和完整实验。提交远程实验前，先在本机提交并推送代码。
5. `sync` 和 `submit --sync` 默认通过 Git 把远程 worktree 对齐到本机已提交并推送的 HEAD；未提交改动不会被同步。
6. 只有在明确需要临时同步 WIP 文件时，才显式使用 `--method rsync` 或 `--sync-method rsync`。
7. 远程命令前会设置 `PATH=<auv env>/bin:$PATH`、`PYTHONPATH=$PWD`、`PYTHONUNBUFFERED=1` 和 `CUDA_VISIBLE_DEVICES`。
8. 训练产物仍写入 `algorithms/<algo>/output/`，评估结果仍写入 `algorithms/<algo>/result/`。调度日志写入远程 `.remote_runs/<run_id>/`。
9. 新 DRL layout 下，优先写入或同步 `queue_state/`、`remote_runs/`、`metrics/results_summary.json`、`ENV_DEPENDENCIES.json` 和 `verified_results.jsonl` 的轻量证据。
10. 完成后查看 `status`、`tail` 和算法目录下的输出，明确说明 run id、服务器、命令、产物路径、是否通过 sanity/audit。

## 常用命令

```bash
# 检查当前 worktree 对应远程目录的环境
python3 scripts/remote_gpu/remote_experiment.py check 5090
python3 scripts/remote_gpu/remote_experiment.py check ouc-server

# 用 Git 同步当前 worktree 的已提交 HEAD 到远程
python3 scripts/remote_gpu/remote_experiment.py sync 5090

# 仅临时 WIP 文件需要显式 rsync
python3 scripts/remote_gpu/remote_experiment.py sync 5090 --method rsync

# 提交一个 baseline 小预算 sanity run
python3 scripts/remote_gpu/remote_experiment.py submit 5090 \
  --name baseline_sanity \
  --sync \
  --gpus 0 \
  -- python algorithms/baseline/train.py \
    --scenario path_following/tests/test_path \
    --timesteps 10000 \
    --n-envs 2

# 查看和追踪远程日志
python3 scripts/remote_gpu/remote_experiment.py status 5090
python3 scripts/remote_gpu/remote_experiment.py tail 5090 <run_id>
```

## 注意事项

- 不要把算法实现放回 `gym_ocean/`；训练和评估入口维护在 `algorithms/`。
- 不要在远程节点上使用密码式交互流程；SSH、DeployKey、tmux 应该足够。
- 默认使用 Git 同步代码，不使用 rsync；远程设备不作为代码修改源。
- 不要默认 `rsync --delete`，除非用户明确要求清理远程目录。
- 不要让 `2080ti` 承担长时间稳定运行或高显存任务；即使 tmux 可用，它仍主要用于轻量验证和小预算实验。
- 多 worktree 时，让脚本根据当前本地 worktree 名自动映射远程目录；映射失败才使用 `--remote-dir`。
- 远程长任务提交后应创建 heartbeat 监控；heartbeat 只读检查，不启动新实验。
- 不要默认同步大模型、checkpoint、完整 TensorBoard、视频和长轨迹；跨 worktree 默认只拉取 result summary、audit、claim 和 verified result。
