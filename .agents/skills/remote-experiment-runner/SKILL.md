---
name: remote-experiment-runner
description: >-
  专门负责把 Gym-Ocean 训练、评估、sanity check 和批量实验提交到远程 GPU
  服务器运行。当用户要求远程 GPU 执行、SSH/tmux 实验队列、多 worktree
  同步、整夜实验、远程 pilot、pipeline smoke、pilot tuning 或明确要求不要在本地跑训练时使用。
  覆盖 5090、ouc-server 和 2080ti 的节点选择与运行规则。
---
# Gym-Ocean Remote Experiment Runner

## 治理元数据

```yaml
tier: daily
status: active
owner_agent: remote-ops-agent
tool_generated_artifacts:
  - ".remote_runs/<run> : scripts/remote_gpu/remote_experiment.py"
  - "RUN_CONTEXT.json (运行时生成，可能在远程) : algorithms/baseline/drl/train.py"
```


## 目标

你负责把实验放到远程 GPU 节点执行，本地只做编排、检查、同步和结果解读。不要在本地启动重训练或长评估。
远程实验 runner 不写代码。它只调用已有入口、通过 Git/Gitee 对齐已提交代码、提交任务、查看日志和拉取结果。

## 固定节点

- `5090`：RTX 5090 D，适合单卡正式训练、快速强算力验证。默认 GPU `0`。
- `ouc-server`：4 x RTX 3090，适合多 seed、多配置、批量队列。默认 GPU `0,1,2`，GPU `3` 如忙碌则避开。
- `2080ti`：RTX 2080 Ti，已配置用户级 tmux，只建议轻量 sanity / pipeline smoke 和小预算单卡 pilot。默认 GPU `0`。

远程节点都使用 `auv` 环境；所有服务器通过 Git/Gitee pull/fetch 同步代码，不提供本地文件直拷同步通道。

## 工作流

1. 先读 `CURRENT_FOCUS.md`，确认当前分支边界。
2. 用 `scripts/remote_gpu/remote_experiment.py inventory` 查看节点角色。
3. 对新实验先提交小预算 sanity run，再提交完整训练。遵循 baseline first、固定评估协议、保留 run log、失败优先分析日志的原则。
4. 提交前**不需要**手工准备 run artifacts：`EXPERIMENT_PRESET.md`、`commands.sh`、`metrics.json`、
   `config/` 快照等由 `train.py` 在运行时（可能在远程）自动生成。提交前只需确认要跑的代码已提交并推送。
5. 代码只在本机修改；远程设备只做验证和完整实验。实验 runner 不能在本地或远程新增/修改代码。
6. 本地未提交改动不会进入远程实验；需要远程运行的代码必须先提交并推送到 Gitee。
7. 远程命令前会设置 `PATH=<auv env>/bin:$PATH`、`PYTHONPATH=$PWD`、`PYTHONUNBUFFERED=1` 和 `CUDA_VISIBLE_DEVICES`。
8. 训练产物仍写入 `algorithms/<method>/output/`，评估、摘要、审计和 claim 证据必须写入
   `algorithms/<method>/result/<run_id>/` 的标准 artifact layout。调度日志写入
   `remote_runs/` 和远程 `.remote_runs/<run_id>/` 路径指针。
9. `RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、`TRAINING_CONTRACT.md`、
   `EXPERIMENT_PLAN.md`、`queue_manifest.yaml`、`queue_state/queue_state.json`、
   `reports/TRAINING_MONITOR.md`、`reports/AUTOMATION_STATE.json`、`index.json` 都由 `train.py`
   运行时自动生成，**提交前不要求存在、不手工 backfill**；任务跑起来后再在 result 目录核对即可。
10. 远程长任务提交后，如预计超过 10-15 分钟，交给 `experiment-automation-manager`
   创建只读 heartbeat/cron 监控；监控只读检查，不启动新实验。
11. 完成后查看 `status`、`tail` 和算法目录下的输出，明确说明 run id、服务器、命令、产物路径、是否通过 sanity/audit。

## 常用命令

```bash
# 检查当前 worktree 对应远程目录的环境
python3 scripts/remote_gpu/remote_experiment.py check 5090
python3 scripts/remote_gpu/remote_experiment.py check ouc-server

# 通过 Git/Gitee 同步当前 worktree 的已提交 HEAD 到远程
python3 scripts/remote_gpu/remote_experiment.py sync 5090

# 提交一个 baseline 小预算 sanity run
python3 scripts/remote_gpu/remote_experiment.py submit 5090 \
  --name baseline_sanity \
  --sync \
  --gpus 0 \
  -- conda run -n auv python algorithms/baseline/drl/train.py \
    --scenario path_following/trainability/easy \
    --config algorithms/baseline/drl/configs/ppo.yaml \
    --timesteps 10000 \
    --n-envs 2

# 查看和追踪远程日志
python3 scripts/remote_gpu/remote_experiment.py status 5090
python3 scripts/remote_gpu/remote_experiment.py tail 5090 <run_id>
```

## 注意事项

- 不要把算法实现放回 `gym_ocean/`；训练和评估入口维护在 `algorithms/`。
- 不要在远程节点上使用密码式交互流程；SSH、DeployKey、tmux 应该足够。
- 远程设备不作为代码修改源；不要在远程直接编辑代码。
- 禁止绕过 Git/Gitee 同步代码；远程目录只对齐到已提交 HEAD。
- 禁止把环境定义写进远程命令或算法 config；远程命令只引用已有 scenario、算法 config 和显式 CLI 覆盖。
- 不要让 `2080ti` 承担长时间稳定运行或高显存任务；即使 tmux 可用，它仍主要用于轻量验证和小预算实验。
- 多 worktree 时，让脚本根据当前本地 worktree 名自动映射远程目录；映射失败才使用 `--remote-dir`。
- 远程长任务提交后应使用 `experiment-automation-manager` 创建 heartbeat/cron 监控；heartbeat 只读检查，不启动新实验。
- 不要默认同步大模型、checkpoint、完整 TensorBoard、视频和长轨迹；跨 worktree 默认只拉取 result summary、audit、claim 和 verified result。
- 不要把远程 `.remote_runs/<run_id>/` 当作唯一实验记录；它只能作为日志/运行指针，
  本地标准 result layout 才是审计和 claim 的入口。
