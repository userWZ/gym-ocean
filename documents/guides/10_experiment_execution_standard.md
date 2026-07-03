---
title: Gym-Ocean 实验执行规范
version: 1.3.0
created: 2026-06-25
updated: 2026-07-04
author: Wang Zihao
status: draft
---

# Gym-Ocean 实验执行规范

本文定义 Gym-Ocean 日常 DRL 实验的固定流转纪律。目标是把实验从“聊天里说过”
变成“路径固定、命令固定、结果可找回、下一轮可接上”，并与当前 `.agents/skills/`
（8 个功能域 skill）保持一致。

训练环境、远程执行、监控、失败诊断和结果记录对应的能力模块见
`documents/guides/11_training_skills_standard.md`。这些模块是主 Codex 的检查清单；
需要隔离上下文或并行时由主 Codex 显式调用通用 subagent，不做隐藏自治流程。

实验配置的分层、命名、冻结和验证规则见
`documents/guides/12_experiment_configuration_standard.md`。

适用范围：

- baseline / safe_rl / residual_rl / pinn 等 `algorithms/<method>/` 下的训练与评估。
- 环境改动后的 random rollout、pipeline smoke、远程 pilot / 正式训练。
- 远程 GPU 上的 sanity、单 seed、3 seed、多配置和 overnight 实验。

不适用范围：

- 投稿、论文 claim、长期引用数字的完整审计流程。那类场景应基于当前结果目录升级到
  claim 档，由工具生成 `audit/`、`verified_results.jsonl` 和 `claims/`，不手工补账。

## 1. 固定目录

每个方法固定使用以下目录：

```text
algorithms/<method>/
├── output/                 # 模型、checkpoint、TensorBoard、VecNormalize、大日志指针
└── result/
    └── <run_id>/           # 本次实验摘要、指标、监控、可视化、分析文档
```

环境验证记录固定使用：

```text
analysis/env_validation/result/<env_id>/
```

远程调度日志固定由远程脚本写入远程 worktree：

```text
<remote_worktree>/.remote_runs/<remote_run_id>/
```

本地 `result/<run_id>/` 是实验入口。远程 `.remote_runs/<remote_run_id>/` 只是运行日志指针，
不能替代本地结果目录。

## 2. Run ID 命名

`run_id` 必须在提交实验前确定，推荐：

```text
<method>_<scenario_short>_<algo>_<stage>_<yyyymmdd>_<short_commit>
```

示例：

```text
baseline_path_following_simple_ppo_sanity_20260625_a1b2c3d
baseline_path_following_simple_sac_seed3_20260625_a1b2c3d
safe_rl_terrain_following_lagrangian_smoke_20260625_a1b2c3d
```

`stage` 建议取值：

```text
sanity | smoke | pilot | seed3 | full | eval | ablation
```

多 seed 可以在子任务或远程 `--name` 中附加 `seed42`、`seed43`、`seed44`，但本地汇总目录仍使用同一个
`run_id`。

## 3. 结果目录模板

标准 result layout 以 `.agents/skills/artifact-layout/references/artifact-layout.md`
和 verifier 为准。日常 `train.py` / `evaluate.py` 是主生成器；模板只作为 schema 参考。

每个 formal / gated 实验至少应形成：

```text
algorithms/<method>/result/<run_id>/
├── RUN_NOTE.md             # run 摘要(含 preset 要点:total_timesteps/n_envs/seed + commands.sh 指针)
├── commands.sh
├── metrics.json
├── RUN_CONTEXT.json
├── METHOD_CONTEXT.json
├── ENV_DEPENDENCIES.json   # env_validation_id + validation_verdict + config_hashes
├── TRAINING_CONTRACT.md
├── config/
│   ├── algorithm.yaml
│   ├── env_preset.yaml
│   ├── resolved_env.yaml
│   ├── cli_overrides.yaml
│   └── config_sources.md
├── remote_runs/
├── evaluations/            # evaluate.py episode evidence / summaries
├── metrics/
│   └── results_summary.json
├── reports/
│   ├── TRAINING_MONITOR.md
│   └── AUTOMATION_STATE.json   # 仅监控/automation 工具产出,train.py 不写(automation 档才检查)
├── seeds_summary.json      # aggregate_seeds.py;confirmation/claim 必需(n_seeds>=3)
├── plots/                  # reward / success / loss / trajectory 图
├── index.json
└── ANALYSIS.md             # 结果分析和下一步决策(可选,人写)
```

其中 `train.py` 只产单 run 证据(不含 queue / automation);`evaluations/` + `results_summary`
(status=evaluated) 由 `evaluate.py` 写;`seeds_summary.json` 由 `aggregate_seeds.py` 写;
`AUTOMATION_STATE.json` 由监控工具写。per-run 不再产 `EXPERIMENT_PRESET.md` /
`EXPERIMENT_PLAN.md` / `queue_manifest.yaml` / `queue_state/`(多 job 队列由
`run_drl_benchmark.py` / 远程编排在 benchmark run 根自持)。

daily 档至少保留（人类摘要，呼应硬规则）：

```text
RUN_NOTE.md
metrics.json
commands.sh
```

`RUN_CONTEXT.json`、`index.json`、`config/` 快照、`metrics/results_summary.json`、
`reports/` 等由工具在运行和评估时自动生成；缺失时优先修工具或重跑，不要求人手工补账。

可复制模板固定放在：

```text
documents/experiments/templates/
```

创建人工记录或补充说明时可参考：

```text
RUN_NOTE_TEMPLATE.md -> RUN_NOTE.md
METRICS_TEMPLATE.json -> metrics.json
TRAINING_MONITOR_TEMPLATE.md -> reports/TRAINING_MONITOR.md
ANALYSIS_TEMPLATE.md -> ANALYSIS.md
CODEX_AUTOMATION_PROMPT_TEMPLATE.md -> 按需作为只读监控 prompt
```

模型、checkpoint、TensorBoard 不复制到 `result/<run_id>/`，只在 `metrics.json` 和
`RUN_NOTE.md` 中记录路径。

## 4. 设备分配

默认使用远程 GPU 资源。只有本地 < 15 分钟的工程检查可以直接本地跑；它们不用于判断模型是否学会。

| 设备 | 默认用途 | 默认 GPU | 规则 |
| --- | --- | --- | --- |
| `5090` | 单卡正式训练、快速强算力验证、单 seed full run | `0` | 默认主力单卡节点 |
| `ouc-server` | 4x3090，多 seed、多配置、队列实验 | `0,1,2`；GPU 3 需先确认空闲 | 默认批量节点 |
| `2080ti` | 入口 sanity、pipeline smoke、小预算远程 pilot | `0` | 不承担长训练或高显存任务 |

选择规则：

- 单个 run，预计 > 15 分钟：优先 `5090`。
- 3 seed 或多配置：优先 `ouc-server`。
- 只验证入口、依赖、pipeline smoke：可本地或用 `2080ti`。想看学习趋势时使用远程 pilot，不用本地短步数曲线下判断。
- 不确定时先跑 `check`，再决定节点。

## 5. 代码同步纪律

远程只运行 Git/Gitee 上已提交的本地 HEAD。禁止在远程直接改代码。

提交远程前固定执行：

```bash
git status --short
git branch --show-current
git rev-parse --short HEAD
```

如果本地有未提交改动：

- 需要进入实验的改动：先提交并 push。
- 不应进入实验的改动：不要提交该实验，或切到干净 worktree。

固定同步流程：

```bash
# 1. 检查节点和当前 worktree 映射
python3 scripts/remote_gpu/remote_experiment.py check <host>

# 2. 只展示同步动作
python3 scripts/remote_gpu/remote_experiment.py sync <host> --dry-run

# 3. 同步远程 worktree 到本地已提交 HEAD
python3 scripts/remote_gpu/remote_experiment.py sync <host>
```

提交任务时默认使用 `--sync`，让脚本在启动前再次对齐远程：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit <host> \
  --name <run_id> \
  --sync \
  --gpus <gpu_ids> \
  -- <experiment_command>
```

远程脚本会自动写入 `.remote_runs/<remote_run_id>/git_head` 和 `git_branch`。`RUN_NOTE.md`
和 `metrics.json` 必须记录本地 `commit` 与远程 `git_head`，两者不一致时该实验不能作为有效结果解释。

## 6. 实验流转

每个实验按以下顺序执行：

```text
确定 run_id / scenario / algo / seed
-> git commit/push
-> remote check
-> remote sync dry-run
-> sanity / pipeline smoke
-> full run 或 seed3
-> monitor
-> 同步结果回本地
-> evaluate / visualize
-> 确认工具产物 + 写 RUN_NOTE / ANALYSIS
-> 决定下一步
```

硬规则：

- 新环境或 reward / termination / observation 改动后，先 random rollout 20 episodes；只改 reward 数值即可直接上远程，改动观测/动作空间/wrapper/config/train.py 时再补一次可选 pipeline smoke 排除接线错误。不要从 1k/5k 步短训判断可训练性。
- 批量实验前必须先跑 sanity。
- 单 seed 只能作为观察，不写“算法有效/无效”。
- 正式比较默认 3 seeds。
- 不为了让结果好看而改 evaluator、success 阈值或 wrapper 顺序；如果确实要改，先把它作为环境定义变更记录。

## 7. 实验计划与分析模板（可选，人写）

`train.py` 会自动把 preset 要点(total_timesteps / n_envs / seed + `commands.sh` 指针)写进
`RUN_NOTE.md`,不需要人再手写 preset 文件。需要更完整的目标 / 假设 / keep-discard 记录时,
把下面模板写入该 run 的分析文档(不覆盖自动生成的 `RUN_NOTE.md`)：

```text
algorithms/<method>/result/<run_id>/ANALYSIS.md
```

模板：

```markdown
# <run_id>

## 目标
- 问题：<这次要验证什么>
- 预期信号：<成功时应看到什么>
- 不做的事：<本次明确不验证什么>

## 代码状态
- branch：
- commit：
- git status：clean | dirty（dirty 时说明哪些文件不进入远程）
- 远程同步方式：remote_experiment.py --sync

## 环境与任务
- method：baseline | safe_rl | residual_rl | pinn
- scenario / preset：`gym_ocean/config/<task>/<category>/<preset>.yaml` 对应的加载名
- matrix id：无 | `gym_ocean/config/<task>/matrix.md::<id>`
- env 变更：无 | 有（列出文件）
- env 验证：random rollout | smoke | 已有记录 <env_id>

## 算法与预算
- algo：PPO | SAC | TD3 | DDPG | other
- algorithm config：algorithms/<method>/drl/configs/<algo>.yaml
- timesteps：
- n_envs：
- seeds：
- eval episodes：
- VecNormalize / wrapper：

## 配置快照
- env preset source：`gym_ocean/config/<task>/<category>/<preset>.yaml`
- algorithm config source：
- CLI overrides：
- resolved env snapshot：config/resolved_env.yaml
- output config snapshot：algorithms/<method>/output/<...>/config.yaml

## 设备
- host：5090 | ouc-server | 2080ti
- gpus：
- 预计时长：
- 选择理由：

## 产物位置
- output：algorithms/<method>/output/<...>
- result：algorithms/<method>/result/<run_id>/
- remote run：<提交后回填>

## 通过标准
- runtime：无 OOM / 无 Traceback / 日志持续增长
- training：reward 趋势 / success_rate / loss
- eval：mean_reward / success_rate / mean_length

## 风险
- 可能失败点：
- 若失败，优先诊断方向：runtime | training | env_definition | rl_eval | algorithm
```

## 8. 提交命令模板

单卡 sanity：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit 5090 \
  --name <run_id> \
  --sync \
  --gpus 0 \
  -- conda run -n auv python algorithms/baseline/drl/train.py \
    --scenario <scenario> \
    --algo ppo \
    --timesteps 30000 \
    --n-envs 4
```

SAC pipeline smoke：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit 5090 \
  --name <run_id> \
  --sync \
  --gpus 0 \
  -- conda run -n auv python algorithms/baseline/drl/train.py \
    --scenario <scenario> \
    --algo sac \
    --timesteps 1000 \
    --n-envs 1
```

3090 多 seed 建议使用多个明确命名的 run：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name <run_id>_seed42 \
  --sync \
  --gpus 0 \
  -- conda run -n auv python algorithms/baseline/drl/train.py \
    --scenario <scenario> --algo ppo --timesteps <steps> --seed 42

python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name <run_id>_seed43 \
  --sync \
  --gpus 1 \
  -- conda run -n auv python algorithms/baseline/drl/train.py \
    --scenario <scenario> --algo ppo --timesteps <steps> --seed 43

python3 scripts/remote_gpu/remote_experiment.py submit ouc-server \
  --name <run_id>_seed44 \
  --sync \
  --gpus 2 \
  -- conda run -n auv python algorithms/baseline/drl/train.py \
    --scenario <scenario> --algo ppo --timesteps <steps> --seed 44
```

`commands.sh` 必须记录实际执行命令，包含 `check`、`sync`、`submit`、`status`、`tail`、`rsync`、`evaluate`。

## 9. 监控流程

提交后立即记录：

```bash
python3 scripts/remote_gpu/remote_experiment.py status <host>
python3 scripts/remote_gpu/remote_experiment.py tail <host> <remote_run_id> -n 120
```

监控频率：

- sanity / pipeline smoke：5-10 分钟查一次。
- 1-2 小时训练：15-20 分钟查一次。
- overnight：30-60 分钟查一次，或使用 Codex automation 定时唤醒。

每次监控追加到：

```text
algorithms/<method>/result/<run_id>/reports/TRAINING_MONITOR.md
```

监控模板：

```markdown
## <timestamp> <remote_run_id>

Decision: CONTINUE | WAIT | STOP | INSPECT | COMPLETED

Runtime:
- host / gpu：
- tmux / process：
- log growth：
- GPU util / memory：
- error tail：无 | 有（摘录）

Training:
- timesteps / progress：
- mean_reward：
- success_rate：
- loss / entropy / critic：
- 异常：NaN | plateau | reward 高但 success 0 | train/eval mismatch | 无

Artifacts:
- remote log：
- output dir：
- eval result：

Action:
- 继续等待 | 停止 | 需要诊断 | 已完成进入同步
```

五档判断：

- `CONTINUE`：运行和学习信号健康。
- `WAIT`：训练太早，信息不足。
- `STOP`：OOM、Traceback、进程死、持续 NaN、明显发散。
- `INSPECT`：reward 和 success 矛盾、eval 不一致、结果异常，需要人工判断。
- `COMPLETED`：训练结束且产物可读。

## 10. Codex Automation 规则

若使用 Codex automation / 定时唤醒，只允许做只读监控。automation 可按当前
`.agents/skills/` 的 daily monitor / watchdog 规则检查状态，但不能启动隐藏自治流程。

automation prompt 必须包含：

```text
只读监控 Gym-Ocean 远程实验。
run_id: <run_id>
host: <host>
remote_run_id: <remote_run_id>
result_dir: algorithms/<method>/result/<run_id>/

每次只执行：
1. python3 scripts/remote_gpu/remote_experiment.py status <host>
2. python3 scripts/remote_gpu/remote_experiment.py tail <host> <remote_run_id> -n 120
3. 读取 result_dir 中已有 metrics / monitor 文件
4. 追加 result_dir/reports/TRAINING_MONITOR.md

禁止：
- 启动新实验
- sync 代码
- 修改代码、配置、reward、termination、success、evaluator
- 删除远程产物
- 写论文 claim

输出 CONTINUE / WAIT / STOP / INSPECT / COMPLETED。
连续 3 次无法读取远程状态时标记 INSPECT，并停止 automation。
```

automation 的存在不改变实验结论。它只是定时检查，不负责做研究判断。

## 11. 结果同步回本地

同步对象分两类：

- 远程调度日志：`.remote_runs/<remote_run_id>/`
- 算法结果目录：`algorithms/<method>/output/` 和 `algorithms/<method>/result/` 中本次 run 相关路径

代码同步只能走 Git/Gitee；结果同步可以用 `rsync` 从远程拉回本地。

固定命令模板：

```bash
# 拉远程调度日志
rsync -avz <ssh_host>:<remote_worktree>/.remote_runs/<remote_run_id>/ \
  algorithms/<method>/result/<run_id>/remote_runs/<remote_run_id>/

# 拉轻量 result 目录（如果远程训练脚本写了 result）
rsync -avz <ssh_host>:<remote_worktree>/algorithms/<method>/result/<run_id>/ \
  algorithms/<method>/result/<run_id>/

# 拉模型和 TensorBoard 指针对应目录；大目录按需执行
rsync -avz <ssh_host>:<remote_worktree>/algorithms/<method>/output/<output_run_dir>/ \
  algorithms/<method>/output/<output_run_dir>/
```

同步后必须检查：

```bash
ls -lah algorithms/<method>/result/<run_id>/
find algorithms/<method>/result/<run_id>/remote_runs -maxdepth 2 -type f
```

## 12. 可视化与评估

训练完成后固定执行 evaluate：

```bash
conda run -n auv python algorithms/baseline/drl/evaluate.py \
  --model algorithms/baseline/output/<output_run_dir>/best_model.zip \
  --scenario <scenario> \
  --n-episodes 10 \
  --save-plots \
  --run-dir algorithms/<method>/result/<run_id>
```

`--run-dir` 必须是 run 根目录(`result/<run_id>`),不要带 `/evaluations` 后缀:
`evaluate.py` 会在其下自动写 `evaluation.yaml`、`evaluation.json`、`episodes.tsv`、
`metrics/results_summary.json` 与 `evaluations/evaluation.json`;formal gate 从 run 根目录的
`metrics/results_summary.json` 读评估指标。图片/视频才写入 `--media-dir`。

需要 3D 截图或视频时：

```bash
conda run -n auv python algorithms/baseline/drl/evaluate.py \
  --model algorithms/baseline/output/<output_run_dir>/best_model.zip \
  --scenario <scenario> \
  --n-episodes 3 \
  --render pyvista \
  --save-plots \
  --save-screenshot \
  --run-dir algorithms/<method>/result/<run_id> \
  --media-dir algorithms/<method>/result/<run_id>/evaluations/media
```

可视化结果统一放：

```text
algorithms/<method>/result/<run_id>/evaluations/media/
algorithms/<method>/result/<run_id>/plots/
```

`ANALYSIS.md` 中必须引用关键图路径，而不是只说“曲线看起来不错”。

## 13. RUN_NOTE 模板

保存为：

```text
algorithms/<method>/result/<run_id>/RUN_NOTE.md
```

模板：

```markdown
# <run_id>

## 目标
<为什么跑这次实验>

## 执行摘要
- host：
- remote_run_id：
- command：
- commit：
- started_at：
- finished_at：
- exit_code：

## 关键变量
- scenario：
- algo：
- timesteps：
- n_envs：
- seed(s)：
- 相对上次改变：

## 结果
- mean_reward：
- success_rate：
- mean_length：
- best_model：
- final_model：
- tensorboard：
- evaluation：

## 监控结论
- runtime：
- training signal：
- 异常：

## 结论
- 本次是否达到预期：
- 失败分类：runtime | training | env_definition | rl_eval | algorithm | none
- 下一步：
```

## 14. metrics.json 模板

保存为：

```text
algorithms/<method>/result/<run_id>/metrics.json
```

模板：

```json
{
  "run_id": "<run_id>",
  "method": "baseline",
  "stage": "sanity",
  "scenario": "<scenario>",
  "algo": "ppo",
  "commit": "<short_hash>",
  "host": "5090",
  "remote_run_ids": [],
  "command": "",
  "timesteps": 30000,
  "n_envs": 4,
  "seeds": [42],
  "status": "planned",
  "started_at": null,
  "finished_at": null,
  "metrics": {
    "mean_reward": null,
    "std_reward": null,
    "success_rate": null,
    "mean_length": null
  },
  "artifacts": {
    "output_dir": "",
    "best_model": "",
    "final_model": "",
    "tensorboard": "",
    "evaluations_dir": "",
    "remote_log": ""
  },
  "decision": {
    "verdict": "pending",
    "failure_type": null,
    "next_step": ""
  }
}
```

`status` 建议取值：

```text
planned | running | completed | failed | stopped | superseded
```

`decision.verdict` 建议取值：

```text
continue | rerun | inspect | stop | promote_to_seed3 | promote_to_full | hold
```

## 15. ANALYSIS 模板

保存为：

```text
algorithms/<method>/result/<run_id>/ANALYSIS.md
```

模板：

```markdown
# <run_id> 结果分析

## 结论先行
- 一句话结论：
- 是否值得继续：
- 下一步动作：

## 指标
| 指标 | 数值 | 说明 |
| --- | --- | --- |
| mean_reward | | |
| success_rate | | |
| mean_length | | |
| wall_clock | | |

## 曲线与可视化
- reward curve：
- success curve：
- trajectory / rollout：
- 3D screenshot / video：

## 现象解释
- 学到了什么：
- 没学到什么：
- 是否存在 reward 高但 success 低：
- 是否存在 train/eval mismatch：

## 失败分类
- runtime：
- training：
- env_definition：
- rl_eval：
- algorithm：

## 下一轮候选
1. <最小改动候选>
2. <备选候选>
3. <如果失败继续查什么>
```

## 16. 遗漏检查清单

提交前：

- [ ] `run_id`、scenario、algo、seed 和预算已确定。
- [ ] 本地改动已提交并 push，或确认不进入实验。
- [ ] 已跑 `remote_experiment.py check <host>`。
- [ ] 已跑 `sync <host> --dry-run`。
- [ ] 已记录 `commands.sh`。

运行中：

- [ ] 记录 `remote_run_id`。
- [ ] 至少检查一次 `status` 和 `tail`。
- [ ] 长任务有 `reports/TRAINING_MONITOR.md` 记录或 automation 只读 prompt。

完成后：

- [ ] 远程 `.remote_runs` 已同步回本地。
- [ ] 模型 / TensorBoard / output 路径已记录。
- [ ] evaluate 输出已放到 `result/<run_id>/evaluations/`。
- [ ] `RUN_NOTE.md` 已写。
- [ ] `metrics.json` 已更新。
- [ ] `ANALYSIS.md` 已写。
- [ ] 下一步是继续、重跑、诊断、seed3 还是停止，已经明确。
