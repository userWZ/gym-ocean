---
title: Codex 自动实验使用指南
version: 1.0.0
created: 2026-04-22
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# Codex 自动实验使用指南

本文面向 Gym-Ocean 后续所有自动实验。它回答一个实际问题：

```text
我以后想开启一个实验，应该怎样和 Codex 沟通，才能让它自己规划、调度、监控、
分析结果，并在必要时继续下一轮？
```

Gym-Ocean 不是单纯的训练仓库。它同时是 Gymnasium 环境仓库和 DRL 工程研究仓库。
因此 Codex 开实验时必须遵守双轨证据流程：

```text
Environment Track:
环境定义 -> API/配置/不变量 -> random rollout -> trainability smoke -> env_validation_id

Training Track:
training contract -> sanity -> baseline -> pilot -> confirmation -> audit -> claim
```

最重要的原则：

- 环境未验证时，训练只能标记为 exploratory，不能支撑正式算法 claim。
- pilot 只负责发现候选，不直接写成“方法有效”。
- evaluator、success metric、环境真值、任务定义和 claim 数字来源默认不可被自动修改。
- 长训练、多 seed、overnight 和 GPU 密集实验默认在远程机器运行，本地只做编排。
- 默认不落盘、不启动实验。除非用户明确批准 `WRITE_SET`，Codex 只能规划、dry-run
  和检查已有状态。
- 实验目录结构是强制 contract：环境验证必须写入
  `analysis/env_validation/result/<env_validation_id>/`，训练实验必须写入
  `algorithms/<method>/result/<run_id>/`，并包含标准 context、contract、queue、
  metrics、reports、audit、claims、registry 和 `index.json`。

## 0. 默认安全流程

自动实验默认分三阶段：

```text
Plan Only -> Dry Run -> Execute With Approved WRITE_SET
```

### 0.1 Plan Only

默认阶段。Codex 只能输出计划，不得创建文件、不得写脚本、不得启动远程任务。

必须输出：

```text
1. 实验目标
2. 使用已有入口或缺口
3. 预计命令
4. 预计远程机器
5. 标准 artifact layout 和预计写入文件清单
6. 必须保留的 evidence
7. 临时产物和清理策略
8. 需要用户批准的 WRITE_SET
```

### 0.2 Dry Run

允许读取文件、检查已有 CLI、检查远程机器状态和做 `--dry-run`。禁止新建脚本、禁止写入
`analysis/`、`algorithms/*/result/`、`algorithms/*/output/`、`scripts/`、`gym_ocean/`
或 `tests/`。

如果缺少执行入口，只报告缺口；不要自动生成 helper `.py`。

### 0.3 Execute With Approved WRITE_SET

只有用户明确说“批准执行”并给出写入范围后，才允许运行实验。示例：

```text
批准执行。
WRITE_SET 仅限：
- analysis/env_validation/result/<env_validation_id>/
- algorithms/<method>/result/<run_id>/
- 远程 <worktree>/.remote_runs/<run_id>/

禁止新增 .py 文件。
禁止保存 model.zip、checkpoint、tensorboard、视频和长轨迹。
缺少工具时停止并报告，不要自建脚本。
```

执行阶段仍然禁止默认写入：

```text
analysis/env_validation/scripts/
scripts/
gym_ocean/
tests/
documents/
algorithms/*/output/
algorithms/*/result/
```

除非用户逐项批准。

执行前 Codex 必须用 `artifact-layout-manager` 检查或初始化标准目录。缺少标准文件时，
不得启动训练、创建 queue、创建 automation 或解释结果。

### 0.4 默认禁止产物

以下文件不得默认落入环境验证或训练 result 目录：

```text
task-specific helper .py
__pycache__/
*.pyc
model.zip
checkpoint*
tensorboard/
events.out.tfevents*
视频
完整长轨迹
完整大日志副本
```

如必须保留，只登记远程路径或 artifact pointer。

### 0.5 角色分离

实验执行 agent 和工程修改 agent 必须分开。实验执行只负责运行与收集证据；训练侧候选实现、
环境修复、脚本修复和配置修改必须进入单独的 Engineering / Tuning Change 流程。

实验执行 agent 只允许：

```text
1. 读取已有代码、配置、文档和结果。
2. 调用已有 CLI、训练入口、评估入口和远程调度脚本。
3. 同步已存在的代码到远程机器。
4. 提交远程实验、查看状态、拉取轻量结果。
5. 写入已批准 WRITE_SET 内的 JSON/TSV/MD 证据文件。
```

实验执行 agent 默认禁止：

```text
1. 新增或修改 .py/.sh/.yaml 等代码或配置文件。
2. 新增 helper script。
3. 修改 gym_ocean/、algorithms/、scripts/、tests/。
4. 为了让实验跑通而改 evaluator、metric、success condition 或环境定义。
```

如果实验发现缺少入口、脚本有 bug、配置错误或环境定义问题，执行 agent 必须停止并输出
`ENGINEERING_HANDOFF`：

```text
ENGINEERING_HANDOFF
Problem:
Evidence:
Required code/config changes:
Suggested files:
Suggested tests:
Why execution cannot continue safely:
```

只有用户明确切换到工程修改流程并批准 `WRITE_SET` 后，才允许使用 `env_architect`、
`tdd_guardian`、`yaml_master` 或普通代码编辑能力修复问题。训练侧 pilot 候选也遵守
这个边界：主 Codex 可以在批准的 editable tuning surface 内实现候选，pilot execution
skill path 只能运行已批准候选。修复或候选提交完成后，再回到实验执行流程。

### 0.6 Codex Automation 监控模型

Codex automation 只负责定时唤醒，不负责研究判断。Gym-Ocean 的长期实验监控固定采用：

```text
automation = 闹钟
skills = 判断逻辑
artifacts = 记忆
verdict / stop condition = 刹车
```

创建 heartbeat/cron 前，必须先有：

```text
1. run_id
2. server / GPU
3. result dir
4. remote run id 或 remote log path
5. 预期输出文件
6. 监控间隔
7. 停止/阻塞条件
```

automation 每次唤醒后只允许：

```text
1. 读取 RUN_CONTEXT、TRAINING_CONTRACT、ENV_DEPENDENCIES、index。
2. 调用 remote_experiment status/tail 或只读 SSH 检查。
3. 使用 runtime-watchdog 判断进程健康。
4. 使用 training-quality-monitor 判断学习信号。
5. 使用 training-monitor 汇总 CONTINUE/WAIT/STOP/INSPECT/COMPLETED。
6. 追加 reports/TRAINING_MONITOR.md。
7. 更新 reports/AUTOMATION_STATE.json。
```

automation 禁止：

```text
1. 启动新实验。
2. 同步代码。
3. 修改代码、配置、测试、evaluator、metric、success condition 或环境定义。
4. 删除远程产物。
5. 写正式 claim。
6. 扩大预算或新增研究方向。
```

如果 run 没有 `reports/TRAINING_MONITOR.md` 或 `reports/AUTOMATION_STATE.json`，
先 backfill 标准 layout；不要写旧式根目录 monitor 文件。

连续 3 次 SSH、权限、路径或状态读取失败时，必须写入 `blocked_reason`，通知用户并暂停或关闭
automation。全部完成时，关闭 automation，并建议进入 `verified-result-registry` 和
`training-audit`。

## 1. 一句话启动方式

最推荐的开头是：

```text
进入实验规划模式。使用 training-research-loop 和 remote-experiment-runner。
不要创建文件，不要启动实验。先输出 artifact plan、命令、远程机器、临时产物、
清理策略和需要我批准的 WRITE_SET。
```

如果只想让 Codex 执行一个明确实验，可以说：

```text
使用 training-research-loop，按我指定的任务和预算运行实验。不要自主扩展方向。
```

如果希望 Codex 像研究员一样自己探索，可以说：

```text
进入自主实验研究规划模式。目标是 <研究目标>。先不要执行。
你可以设计诊断实验、远程提交方案、监控方案和下一轮决策规则。
最多 <N> 轮，总预算不超过 <X> 小时。等我批准 WRITE_SET 后再执行。
```

## 2. 推荐 Prompt 模板

### 2.1 通用自动实验模板

```text
进入有边界的自主实验规划模式，使用 training-research-loop。

研究目标：
<说明要验证的问题，例如：分析 path_following hard 任务为什么 success_rate=0>

当前现象：
<已有结果、异常、猜测或最近 run_id>

实验对象：
- 方法：baseline / safe_rl / residual_rl / pinn / environment validation
- 任务：path_following / trajectory_tracking / target_tracking / terrain_following / ...
- 配置：<scenario/config path>
- 环境验证：env_validation_id=<ID>，如果没有则先做 env-validation-loop

授权范围：
1. 可以自行设计诊断实验、sanity、random rollout、短预算训练、baseline。
2. 可以自行选择 5090、ouc-server、2080ti，但要遵守节点选择规则。
3. 执行前必须输出 WRITE_SET，并等待批准。
4. 不要修改 evaluator、success metric、环境真值、任务定义和 claim 数字来源。
5. 如果判断需要改代码，先输出 ENGINEERING_HANDOFF 或 patch plan，等批准切换工程流程后再实施。
6. 禁止默认新增 helper .py、model.zip、checkpoint、tensorboard、视频和长轨迹。
7. 跑实验的 agent 不允许写额外代码；需要代码修改时输出 ENGINEERING_HANDOFF 并停止。

预算：
- 最多 <N> 轮
- 每轮最多 <timesteps>
- 总时长不超过 <X> 小时
- seed policy：pilot 1 seed，confirmation 默认 3 seeds

产物：
每轮记录 hypothesis、command、run_id、机器、GPU、结果路径、关键指标、
failure taxonomy、verdict、next action。
最终输出报告和下一步建议。
```

### 2.2 只读诊断模板

用于你还不确定问题来自算法、环境、评估还是运行时。

```text
进入只读诊断模式，不改代码，不启动长训练。
使用 failure-diagnosis、rl-eval-auditor、training-quality-monitor。

基于 run_id=<run_id>，诊断当前失败属于：
- runtime failure
- training failure
- environment definition failure
- evaluation/claim integrity failure
- budget insufficient

检查 reward、success、termination_reason、episode evidence、evaluation JSON、
训练日志、queue_state 和 GPU/runtime 状态。
输出 evidence、verdict 和下一轮最小实验。
```

### 2.3 环境验证模板

用于新任务、新 preset、reward/termination 修改后。

```text
使用 env-validation-loop 和 env-trainability-gate。
为 <task> 的 <scenario/config> 建立环境验证。
先进入 Plan Only，不创建文件，不启动远程任务。

要求：
1. 检查 Gymnasium reset/step API 和 observation/action space。
2. 记录 config path、config hash、env class、seed policy。
3. 检查 reward components、termination/truncation reason、success condition。
4. 说明 random policy rollout 将如何运行。
5. 说明 PPO/SAC 短预算 trainability smoke 将如何运行。
6. 输出预计 env_validation_id、WRITE_SET 和会保留/会丢弃的文件。

环境未通过时，不进入正式 training claim。
```

### 2.4 Baseline 矩阵模板

用于 PPO/SAC/TD3/DDPG 在多个任务上跑基线。

```text
使用 training-research-loop、remote-experiment-runner、training-queue。

引用 env_validation_id=<ID>，规划 baseline DRL 矩阵：
- algorithms: PPO, SAC, TD3, DDPG
- tasks: path_following, trajectory_tracking, target_tracking, terrain_following
- budget: <timesteps>
- seeds: <seed list>

要求：
1. 本地只做编排，训练在远程 GPU。
2. 批量 job 优先 ouc-server，单个重任务优先 5090，2080ti 只跑轻量小预算。
3. 先输出 sanity 命令和 WRITE_SET，批准后才提交。
4. 写入 RUN_CONTEXT、ENV_DEPENDENCIES、metrics/results_summary.json、
   reports/TRAINING_MONITOR.md、audit/ 和 verified_results.jsonl。
5. 完成后汇总 mean_reward、success_rate、termination 分布、失败项和产物路径。
```

### 2.5 Pilot Tuning 模板

用于让 Codex 自动做短预算调参搜索。

```text
使用 training-pilot-search 和 stable-baselines3-specialist。

对象：
- algorithm: <PPO/SAC/TD3/DDPG>
- task: <task>
- env_validation_id: <ID>
- baseline run_id: <run_id>

目标：
优先提高 success_rate，其次看 mean_reward、稳定性和资源成本。

允许修改：
- learning rate
- batch size
- PPO n_steps / n_epochs
- SAC/TD3/DDPG buffer_size / learning_starts / action_noise
- normalization / reward scale
- seed 扩展

禁止修改：
- evaluator
- success metric
- environment ground truth
- task definition
- frozen scenario config
- claim 数字来源

每轮必须记录 hypothesis、候选、命令、metric、OOM/NaN/Traceback、keep/fail 理由；
如主 Codex 工程流程执行了 revert，也必须记录理由和隔离分支/worktree。
胜出候选写入 PILOT_CANDIDATES.md，不直接写 claim。
```

### 2.6 Confirmation 与 Claim 模板

用于把 pilot winner 升级为可防守结果。

```text
使用 training-confirmation、training-audit、verified-result-registry、
training-result-to-claim。

把 pilot run_id=<run_id> 的候选升级为 confirmation。

要求：
1. baseline 和 candidate 使用相同 evaluator、相同 env_validation_id、相同预算。
2. 默认 3 seeds；如果方差大或 delta 小，建议增加 seeds。
3. 设计 decisive ablation，证明关键组件贡献。
4. 不报告 best seed，只报告完整 seed 分布。
5. 所有 claim 数字必须进入 verified_results.jsonl。
6. 审计失败时，结论标记为 unsupported_due_to_integrity_concern。
```

### 2.7 环境改进模板

用于根据实验结果优化某个 task env。

```text
进入 task env 自主诊断循环。

目标：
根据实验结果分析 <task> 是否存在 reward、termination、success condition、
observation、action scaling 或难度配置问题。

你可以自行启动：
1. random policy rollout
2. fixed-seed episode trace
3. PPO/SAC trainability smoke
4. small-budget baseline
5. easy/medium/hard difficulty sweep
6. evaluation JSON 与 training log 一致性检查

每轮判断失败类型：
- runtime failure
- training failure
- environment definition failure
- evaluation/claim integrity failure
- budget insufficient

如果连续证据指向 environment definition failure，先输出最小修改方案。
获得许可后，才修改 gym_ocean/envs、gym_ocean/config 和 tests。
修改后必须重新生成 env_validation_id。
```

### 2.8 Overnight 模板

用于睡前交给 Codex 自己监控。

```text
进入 overnight autonomous loop 规划模式。

今晚你可以规划最多 <N> 轮实验，每轮必须基于上一轮结果选择下一步。
先输出 heartbeat/cron 监控计划和 WRITE_SET，批准后才创建 automation 或提交任务。

检查内容：
- remote_experiment status
- run.log 尾部
- GPU memory/utilization
- queue_state
- metrics/results_summary.json
- reports/AUTOMATION_STATE.json
- OOM、NaN、Traceback、日志停滞、result 文件不增长

规则：
1. 不启动超出预算的新方向。
2. automation 只负责唤醒；判断必须交给 training-monitor。
3. 单个 worker 健康运行时只记录 WAIT/CONTINUE。
4. 发现 OOM/NaN/Traceback/stale session 时 STOP 或 INSPECT。
5. 连续 3 次无法读取远程状态时写入 blocked_reason 并暂停/关闭 automation。
6. 全部完成后汇总每个算法-任务的 mean_reward、success_rate、失败项、
   产物路径和下一步建议。
```

### 2.9 单独监控 Automation 模板

用于已经有远程 run，只想让 Codex 定时监控。

```text
使用 experiment-automation-manager、training-monitor、runtime-watchdog、
training-quality-monitor，为 run_id=<run_id> 创建只读监控。

输入：
- server: <5090 / ouc-server / 2080ti>
- result dir: algorithms/<method>/result/<run_id>/
- remote run/log path: <path>
- expected outputs: queue_state, metrics/results_summary.json, evaluation JSON/TSV

规则：
1. automation 只负责定时唤醒。
2. 每次检查追加 reports/TRAINING_MONITOR.md。
3. 每次检查更新 reports/AUTOMATION_STATE.json。
4. 禁止启动新实验、同步代码、修改代码/配置/evaluator/metric/环境定义。
5. COMPLETED 时关闭 automation，并建议进入 verified-result-registry 和 training-audit。
6. 连续 3 次检查失败时写 blocked_reason，通知我并暂停/关闭 automation。
```

## 3. 权限分层

Codex 自动实验必须有权限边界。推荐三档：

| 权限等级 | Codex 可以做 | Codex 不可以做 | 适用场景 |
| --- | --- | --- | --- |
| Level 1：只读诊断 | 读取日志、结果、配置、状态；提出下一步实验 | 改代码、启动长训练、写 claim | 不确定失败来源 |
| Level 2：实验执行 | 同步 worktree、提交远程 sanity/baseline/pilot、监控和分析 | 改 evaluator、环境定义、success metric | baseline、pilot、overnight |
| Level 3：受限修改 | 在明确 patch plan 下修改训练侧或环境侧文件，并补测试 | 改旧结果、篡改 metric、混合不同 env 版本结果 | 环境修复、训练 pipeline 修复 |

推荐默认从 Level 2 开始。环境定义修改应单独授权。

## 4. 机器选择规则

Codex 可以自动选择远程机器，但必须记录选择理由。

| 节点 | 默认用途 | 注意事项 |
| --- | --- | --- |
| `ouc-server` | 多 seed、多算法、多任务、小到中等预算队列 | 默认 GPU `0,1,2`，GPU `3` 忙时避开 |
| `5090` | 单个重任务、强单卡、confirmation 或较大模型 | 默认 GPU `0` |
| `2080ti` | 轻量 sanity/smoke、小预算单卡实验 | 11GB 显存，不适合高显存和长时间主队列 |

Codex 提交远程实验前应先运行：

```bash
python3 scripts/remote_gpu/remote_experiment.py inventory
python3 scripts/remote_gpu/remote_experiment.py check <host>
```

提交实验时优先使用：

```bash
python3 scripts/remote_gpu/remote_experiment.py submit <host> --name <run_name> --sync -- \
  <experiment command>
```

查看状态：

```bash
python3 scripts/remote_gpu/remote_experiment.py status <host>
python3 scripts/remote_gpu/remote_experiment.py tail <host> <run_id>
```

同步规则：

- 代码同步只走 Git/Gitee：本地提交并推送后，远程 fetch 对应分支并对齐到目标 commit。
- 本地未提交改动不会进入远程实验；需要远程运行的改动必须先进入 Git/Gitee。
- 远程实验脚本不提供本地文件直拷同步，也不提供远程目录清理入口。
- 大 checkpoint、完整 TensorBoard、视频和长轨迹默认保留在远程，只记录路径或 artifact pointer。
- 跨 worktree 共享的轻量证据应先落在批准的 result/run 目录，并通过审计后的结果登记流程引用。

## 4.1 从远程服务器取回结果

默认不做目录级拉取。优先通过远程状态、日志和轻量 summary 判断实验是否可继续。

远程 run 日志只取摘要时：

```bash
python3 scripts/remote_gpu/remote_experiment.py status <host>
python3 scripts/remote_gpu/remote_experiment.py tail <host> <run_id> -n 200
```

需要长期保留的轻量证据，应在批准的 result/run 目录中生成 JSON/TSV/MD 摘要，
并通过 result registry、audit 或后续明确批准的 artifact 流程引用。训练大产物只在需要复现、
继续训练或人工查看曲线时登记远程路径，并且必须单独批准取回方式。

Codex 拉取结果前必须先说明：

```text
1. 从哪台机器拉取
2. 远程路径
3. 本地目标路径
4. 排除哪些大文件
5. 是否会覆盖已有文件
```

## 5. Codex 每轮实验必须写什么

自动实验每轮建议使用固定记录格式：

```text
Round <N>

Hypothesis:
<这一轮要验证的单句假设>

Experiment:
<命令、机器、GPU、run_id、预算、seed>

Evidence:
<metric、日志、episode evidence、termination、resource、异常>

Verdict:
CONTINUE / WAIT / STOP / INSPECT / COMPLETED
失败类型：runtime / training / environment definition / evaluation integrity / budget

Next action:
<下一轮最小动作，或停止理由>
```

这个格式比“跑完了，结果如下”更重要。它能让第二天接手时知道为什么跑、跑了什么、
证据是什么、下一步为什么合理。

## 6. Artifact 读取位置

环境验证结果：

```text
analysis/env_validation/result/<env_validation_id>/
  ENV_CONTEXT.json
  ENV_CONTRACT.md
  rollout_checks/random_policy_summary.json
  trainability_smoke/results_summary.json
  reports/ENV_VALIDATION_REPORT.md
  audit/ENV_AUDIT.json
  index.json
```

训练结果：

```text
algorithms/<method>/result/<run_id>/
  RUN_CONTEXT.json
  METHOD_CONTEXT.json
  ENV_DEPENDENCIES.json
  TRAINING_CONTRACT.md
  EXPERIMENT_PLAN.md
  queue_manifest.yaml
  queue_state/
  remote_runs/
  evaluations/
  metrics/results_summary.json
  reports/TRAINING_MONITOR.md
  reports/AUTOMATION_STATE.json
  audit/EXPERIMENT_AUDIT.json
  claims/
  verified_results.jsonl
  index.json
```

训练大产物：

```text
algorithms/<method>/output/
```

远程调度日志：

```text
<remote worktree>/.remote_runs/<run_id>/
  run.sh
  run.log
  command.txt
  git_branch
  git_head
  started_at
  finished_at
  exit_code
```

## 7. 何时停止自动循环

Codex 应在以下情况停止或请求人工判断：

- 连续两轮出现相同 OOM、NaN、Traceback 或日志停滞。
- 结果显示 evaluator、success metric、环境定义或数据来源可能不可信。
- 实验需要修改环境真值、success condition 或正式 metric。
- 预算已用完，继续跑只会扩大成本。
- 远程服务器不可达、GPU 被占用或磁盘空间不足。
- pilot 正结果需要升级到 confirmation，而不是继续调参。
- 环境 validation verdict 是 `failed` 或 `exploratory_only`，但任务目标要求正式 claim。

停止不是失败。对研究 agent 来说，及时 STOP/INSPECT 是保护证据质量。

## 8. 常见实验类型速查

| 你想做什么 | 推荐说法 | 主要 skills |
| --- | --- | --- |
| 验证新环境 | “为 `<task/config>` 做 env-validation-loop” | `env-validation-loop`, `env-trainability-gate` |
| 找训练失败原因 | “进入只读诊断，分类 failure taxonomy” | `failure-diagnosis`, `rl-eval-auditor` |
| 跑 DRL baseline | “引用 env_validation_id，跑 PPO/SAC/TD3/DDPG baseline 矩阵” | `training-research-loop`, `training-queue` |
| 自动调参 | “开启 pilot tuning，限制可改训练侧参数” | `training-pilot-search`, `stable-baselines3-specialist` |
| 正式验证 | “把 pilot winner 升级为 confirmation，多 seed + audit” | `training-confirmation`, `training-audit` |
| 写结论 | “从 verified_results 生成 result-to-claim verdict” | `verified-result-registry`, `training-result-to-claim` |
| 环境改进 | “根据实验诊断 task env，但修改前先给 patch plan” | `env_architect`, `yaml_master`, `tdd_guardian` |
| 整夜监控 | “创建 heartbeat，每 30 分钟检查状态，不启动新方向” | `experiment-automation-manager`, `training-monitor`, `runtime-watchdog`, `training-quality-monitor` |

## 9. Subagent 兼容说明

默认不使用 subagents。Gym-Ocean 自动实验的主要功能由 skills 承载，主 Codex 直接串联
`training-research-loop`、`env-validation-loop`、`training-contract`、`remote-experiment-runner`、
`training-audit` 等 skills。

只有你明确要求“使用 subagents / 并行代理 / 隔离审计代理”时，才会把
`.agents/subagents/<name>.md` 当作薄包装 prompt 使用。即使启用 subagent，也不改变权限：

```text
默认优先使用 skills。
subagent 只能包装已有 skill workflow。
需要代码/配置/测试修改时，返回 ENGINEERING_HANDOFF。
写入范围超出批准 WRITE_SET 时，返回 WRITE_SET_VIOLATION。
```

日常推荐说法仍然是直接点名 skill：

```text
使用 training-audit 和 training-result-to-claim 审计这个 run。
使用 runtime-watchdog 和 training-quality-monitor 监控远程训练。
使用 training-pilot-search 运行已批准的候选。
```

## 10. 推荐的日常用法

### 白天短实验

```text
进入自主实验循环，最多 2 轮。
目标是诊断 <task> 的训练失败原因。
每轮只跑小预算 sanity 或 smoke。
如果需要改环境或正式长训练，先停下来给我方案。
```

### 晚上长实验

```text
进入 overnight autonomous loop。
你可以运行最多 3 轮远程实验，总预算不超过今晚。
每 30 分钟 heartbeat 监控一次。
不要改环境定义，不要写正式 claim。
明早汇总 evidence、失败项、run_id、结果路径和下一步建议。
```

### 写论文/报告前

```text
进入 result-to-claim 审计。
只使用 verified_results.jsonl 中的数字。
检查 env_validation_id、config hash、seed、metric source、evaluation JSON 和 audit。
输出每条 claim 的 supported / partially_supported / not_supported verdict。
```

## 11. 最小安全开关

如果只想记一段话，就用这个：

```text
进入有边界的自主实验循环。你可以自己设计和运行远程实验，并根据结果决定下一轮。
但必须先确认环境验证状态；必须记录 hypothesis/evidence/verdict/next action；
不得自动修改 evaluator、success metric、环境真值、任务定义或 claim 数字来源；
环境修改前必须证明是 environment definition failure 并给出 patch plan。
```

这段话是 Gym-Ocean 自动实验的安全默认模式。
