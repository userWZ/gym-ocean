---
title: Gym-Ocean 训练 Skills 规范
version: 1.0.0
created: 2026-06-25
updated: 2026-06-25
author: Wang Zihao
status: draft
---

# Gym-Ocean 训练 Skills 规范

本文定义 Gym-Ocean 当前训练迭代中应具备的 **skills**。这里的 skill 指主 Codex
在训练环境、算法实验、远程运行、监控和诊断时应使用的能力模块与检查清单，不是恢复
`.agents/skills`、subagent 或旧 automation 工作流。

archive 中的很多规则仍然有价值：例如 sanity-first、baseline-first、random rollout、
短 smoke、多 seed、远程只跑已提交代码、训练监控分层、失败分类和评估一致性检查。但旧体系把日常训练
绑定到 `TRAINING_CONTRACT.md`、`ENV_DEPENDENCIES.json`、`verified_results.jsonl`、
`claims/`、完整 audit 和 queue registry 上，已经不适合当前“快速迭代到可用模型”的主线。

当前规范的原则：

- 保留训练工程纪律，删除论文级重流程。
- 保留可解释的检查项，删除内部 agent / subagent 路由。
- 保留固定目录和模板，拒绝向旧目录和旧字段做兼容。
- 环境只暴露真实物理量；观测 / 奖励 / 物理状态的归一化放在训练代码或 wrapper 中，不写进环境真值。
- 先确认环境可训练，再做长训练；先确认 pipeline 能跑，再做批量远程实验。

## 1. 最终 Skill 集合

当前 Gym-Ocean 训练迭代保留 11 个能力模块：

| Skill | 中文名 | 主要解决的问题 |
| --- | --- | --- |
| `env-iteration` | 环境迭代 | reward / termination / observation / wrapper / preset 怎么改、改完怎么验证 |
| `env-trainability-gate` | 环境可训练性闸门 | 环境是否值得进入正式 DRL 训练 |
| `experiment-runner` | 实验执行 | 从目标到命令、设备、run_id、目录和结果记录 |
| `remote-experiment-runner` | 远程 GPU 执行 | 5090 / 3090x4 / 2080ti 的提交、同步和日志 |
| `stable-baselines3-specialist` | SB3 训练专员 | PPO / SAC / TD3 / DDPG 的训练参数、VecEnv、VecNormalize 和评估一致性 |
| `training-monitor` | 训练监控 | 运行中训练是否继续、等待、停止、介入或完成 |
| `runtime-watchdog` | 运行时看门狗 | SSH、tmux、GPU、日志增长、OOM、进程死锁 |
| `training-quality-monitor` | 训练质量监控 | reward、loss、success_rate、NaN、plateau、reward-success mismatch |
| `failure-doctor` | 失败诊断 | 训练崩溃、不学、指标异常时定位下一步 |
| `rl-eval-auditor` | RL 评估一致性检查 | evaluate 输出、success、termination、wrapper、episode 聚合是否可信 |
| `result-recorder` | 结果记录与分析 | `RUN_NOTE.md`、`metrics.json`、曲线、可视化和下一步结论 |

辅助能力不单独成为主 skill，但在相关任务中必须被主 Codex 使用：

- `yaml-config-maintainer`：维护 YAML 层级、配置键、默认值和加载测试。
- `test-guardian`：维护单元测试、集成测试、sanity 和 smoke 验证。
- `visualization-debugger`：维护轨迹、渲染、视频和图表诊断。

## 2. 全局硬规则

所有 skill 共享以下规则：

1. 不恢复内部 agent / subagent / `.agents/skills` 路由；主 Codex 直接执行。
2. 不为旧入口、旧参数、旧目录、旧 wrapper 顺序、旧 result layout 做兼容层。
3. 不写 `verified_results.jsonl`、`claims/`、旧 `ENV_CONTRACT.md`、旧 `TRAINING_CONTRACT.md`
   作为日常训练必需文件。
4. 训练产物固定在 `algorithms/<method>/output/`。
5. 结果摘要固定在 `algorithms/<method>/result/<run_id>/`。
6. 环境验证记录按需写入 `analysis/env_validation/result/<env_id>/`。
7. 每个正式 run 至少保留 `RUN_NOTE.md` 和 `metrics.json`。
8. 本地只跑 15 分钟以内的 sanity / smoke；更长训练走远程 GPU。
9. 单 seed 只能形成观察，不形成“有效 / 无效”的最终判断。
10. 修改环境 reward / termination / success / observation 后，必须先 random rollout 20 episodes
    和短 PPO/SAC smoke。
11. 不为了让训练看起来成功而反推 success 阈值、evaluator、wrapper 顺序或环境真值。
12. 远程只运行 Git/Gitee 上已提交并同步的代码；禁止在远程直接改代码。
13. 发现旧文档、旧模板、旧字段仍被当前路径引用时，优先迁移或删除引用，不做兼容。

## 3. `env-iteration`

### 触发场景

- 修改 `gym_ocean/envs/` 中的 reward、termination、success、observation、wrapper 或 task preset。
- 训练结果异常，需要判断是不是环境定义导致。
- 用户明确要求优化 Gym-Ocean benchmark 环境。

### 负责内容

- 明确这次环境改动的假设：为什么改、改什么、预期信号是什么。
- 检查 Gymnasium API：`reset` 返回 `(obs, info)`，`step` 返回 5 元组。
- 检查 task env 只负责任务定义，不把车辆动力学、海流、地形真值重写到 task env 中。
- 检查 reward terms、termination reason、success condition 是否能解释训练曲线。
- 检查 observation 是否暴露真实物理量；需要归一化时放到训练代码或 wrapper。
- 同步修改配置、测试和文档。

### 必做验证

环境改动后的最低验证：

```bash
conda run -n auv pytest tests/unit/envs/ tests/integration/test_info_contract.py -m "not slow"
conda run -n auv python algorithms/baseline/validate_env.py --config <scenario> --episodes 20 --verbose
conda run -n auv python algorithms/baseline/drl/train.py --scenario <scenario> --algo ppo --timesteps 5000 --n-envs 2
```

如果改动影响 SAC 更敏感的连续控制行为，再追加短 SAC smoke。

### 禁止事项

- 不把物理量在环境内部归一化成训练尺度。
- 不把 success 阈值改成适配当前训练曲线的事后规则。
- 不为旧 reward key、旧 `info` 字段、旧 termination reason 保兼容。
- 不新增新的 env id 来规避迁移；当前规范下直接迁移调用方、测试和文档。

## 4. `env-trainability-gate`

### 触发场景

- 新环境、新 scenario、reward 大改或 termination 大改后，准备进入正式训练前。
- random rollout 或短训练表现异常，需要判断是否值得继续烧 GPU。

### 检查项

- API 和 space 是否稳定：reset/step、obs shape、action bound、dtype。
- seed 是否可控：相同 seed 下初始状态和关键随机过程可复现。
- reward 尺度是否可学：不是全 0、全常数、终端奖励压倒所有 shaping、单步量级失控。
- termination 是否合理：不是大部分 episode 立即终止，也不是永远只 timeout。
- success 是否来自环境定义，而不是从 reward 猜测。
- random rollout 20 episodes 的 reward、长度、termination 分布是否合理。
- PPO/SAC 短 smoke 是否至少能完成训练并产出可解析日志。

### 输出

输出轻量 verdict：

- `PASS`：可以进入正式训练。
- `WARN`：可以做探索训练，但结论必须标记风险。
- `FAIL`：先修环境，不进入长训练。
- `UNVERIFIABLE`：缺少关键日志或指标，先补验证。

如需留档，写入：

```text
analysis/env_validation/result/<env_id>/
```

但不要求旧版 `ENV_CONTEXT.json`、`ENV_CONTRACT.md`、`audit/` 和 `index.json`。

## 5. `experiment-runner`

### 触发场景

- 用户要启动训练、评估、多 seed、远程提交或比较不同算法。
- 用户说“跑一下 PPO/SAC/TD3/DDPG”“做一个 baseline”“跑三种 seed”。

### 负责内容

- 确定 method、scenario、algo、stage、timesteps、n_envs、seeds、eval episodes。
- 确定 run_id 和固定目录：

```text
algorithms/<method>/output/
algorithms/<method>/result/<run_id>/
```

- 先写实验预设，再跑命令。
- 本地 sanity 通过后再进入 full run 或 seed3。
- 训练前确认当前代码状态、commit、branch、远程同步方式。
- 训练后同步结果、评估、可视化并写 `RUN_NOTE.md` 和 `metrics.json`。

### 默认流程

```text
EXPERIMENT_PRESET
-> git status / commit / push
-> local sanity 或 remote sanity
-> full run / seed3
-> monitor
-> result sync
-> evaluate / visualize
-> RUN_NOTE + metrics.json + ANALYSIS
```

### 禁止事项

- 不凭一个单 seed 下结论。
- 不跳过 sanity 直接提交批量远程训练。
- 不把远程 `.remote_runs/<run_id>/` 当成本地 result 目录。
- 不把训练日志全文复制进聊天上下文；只读关键尾部、错误、指标和路径。

## 6. `remote-experiment-runner`

### 触发场景

- 预计运行超过 15 分钟。
- 需要 5090、3090x4 或 2080ti。
- 需要多 seed、多配置、overnight 或远程 tmux。

### 节点规则

| 节点 | 用途 | 默认 GPU |
| --- | --- | --- |
| `5090` | 单卡正式训练、快速强算力验证、单 seed full run | `0` |
| `ouc-server` | 4x3090，多 seed、多配置、队列实验 | `0,1,2`，GPU 3 先确认 |
| `2080ti` | sanity、smoke、小预算单卡实验 | `0` |

### 固定命令

```bash
python3 scripts/remote_gpu/remote_experiment.py inventory
python3 scripts/remote_gpu/remote_experiment.py check <host>
python3 scripts/remote_gpu/remote_experiment.py sync <host> --dry-run
python3 scripts/remote_gpu/remote_experiment.py sync <host>
python3 scripts/remote_gpu/remote_experiment.py submit <host> --name <run_id> --sync --gpus <gpu_ids> -- <command>
python3 scripts/remote_gpu/remote_experiment.py status <host>
python3 scripts/remote_gpu/remote_experiment.py tail <host> <remote_run_id>
```

### 禁止事项

- 不在远程编辑代码、配置或测试。
- 不提交本地 dirty worktree 中尚未确认进入实验的改动。
- 不用 scp/rsync 同步代码；代码同步只走 Git/Gitee。
- 不把 2080ti 当长训练默认节点。

## 7. `stable-baselines3-specialist`

### 触发场景

- 训练 PPO、SAC、TD3、DDPG。
- 调整 learning rate、batch、n_steps、n_epochs、buffer、learning_starts、action noise、VecNormalize。
- 训练和评估出现 wrapper、seed、归一化统计不一致。

### 负责内容

- PPO 默认使用合理的 `n_envs`、`n_steps`、batch 和 evaluation interval。
- SAC/TD3/DDPG 关注 replay buffer、warmup、action noise、target update 和 eval frequency。
- 确保训练和评估使用同一 scenario、同一环境定义和兼容 wrapper。
- 如果使用 VecNormalize，训练保存统计，评估加载统计；归一化属于训练侧，不属于环境真值。
- 对 TD3/DDPG 这类 deterministic policy 检查 action noise、seed 和模型加载逻辑，避免不同算法结果异常一致。

### 禁止事项

- 不通过改环境 reward / success 来“修复”算法训练曲线。
- 不在环境内部实现训练归一化。
- 不用更多预算掩盖 pipeline 错误；baseline 跑不通先修 pipeline。

## 8. `training-monitor`

### 触发场景

- 用户要求查看训练状态、远程日志、TensorBoard 或决定是否继续。
- Codex 需要对长训练做只读监控。

### 决策枚举

- `CONTINUE`：运行健康，学习信号没有明确问题。
- `WAIT`：训练太早或信息不足，稍后再看。
- `STOP`：明确浪费资源或污染结果，例如 OOM loop、反复 NaN、进程死亡、日志停滞。
- `INSPECT`：需要人工判断，例如 reward 上升但 success 为 0、评估口径异常。
- `COMPLETED`：训练完成且结果文件可读。

### 监控记录

记录写入：

```text
algorithms/<method>/result/<run_id>/monitor/TRAINING_MONITOR.md
```

每次追加：

```markdown
## <timestamp> <run_id / remote_run_id>

- Decision:
- Runtime evidence:
- Training evidence:
- Log path:
- Result path:
- Reason:
- Action:
```

### 禁止事项

- 监控只读，不启动新实验，不同步代码，不改代码/配置/evaluator/metric/环境定义。
- 不因单个噪声点停止训练；`STOP` 要有明确证据。
- 连续 3 次 SSH、权限或路径失败时，停止静默重试并标记 `INSPECT`。

## 9. `runtime-watchdog`

### 触发场景

- 远程训练无输出、疑似卡死、OOM、tmux 消失、GPU 空转或日志停滞。

### 检查项

- SSH 是否可用。
- tmux/session 是否存在。
- Python 进程是否还在。
- GPU 利用率、显存、进程是否匹配本次 run。
- `run.log` 是否增长。
- `exit_code`、`finished_at`、checkpoint、TensorBoard 是否更新。
- 是否出现 OOM、CUDA error、ImportError、文件路径错误。

### 输出

给 `training-monitor` 提供 runtime verdict：

- `runtime_healthy`
- `runtime_wait`
- `runtime_failed`
- `runtime_stale`
- `runtime_unverifiable`

## 10. `training-quality-monitor`

### 触发场景

- 训练还在跑，但需要判断曲线是否值得继续。
- reward、success、loss、entropy、value loss、Q loss 或 evaluation 指标异常。

### 检查项

- episode reward 是否完全不变、爆炸、持续 NaN/Inf。
- episode length 是否异常短或只 timeout。
- success_rate 是否长期为 0，且 reward 已经很高。
- PPO 的 approx_kl、clip_fraction、entropy、value_loss 是否失控。
- SAC/TD3/DDPG 的 critic loss、Q value、action saturation 是否异常。
- evaluation 指标和 training reward 是否方向相反。

### 输出

给 `training-monitor` 提供 quality verdict：

- `learning_signal_ok`
- `too_early`
- `plateau_warning`
- `diverged`
- `metric_mismatch`
- `needs_eval_audit`

## 11. `failure-doctor`

### 触发场景

- 训练崩溃、不学、结果离谱或远程运行异常。
- 用户问“为什么不收敛 / 为什么 success 为 0 / 为什么不同算法一样”。

### 失败分类

当前保留 5 类失败：

1. `runtime_failure`：依赖、CUDA、OOM、路径、远程、权限、tmux、进程。
2. `training_pipeline_failure`：训练入口、wrapper、VecNormalize、Monitor、模型保存/加载、评估脚本。
3. `environment_definition_failure`：reward、termination、success、observation、物理不变量。
4. `algorithm_or_hyperparam_failure`：算法选择、学习率、batch、探索噪声、预算、seed 方差。
5. `result_recording_failure`：结果目录、metrics、RUN_NOTE、评估文件、图表或路径缺失。

### 工作方式

- 先读最小证据：报错尾部、配置、命令、最近改动、关键 result 文件。
- 给出最可能类别和备选类别。
- 给出一个最小可验证下一步。
- 如果需要改代码，主 Codex 直接按当前规范修复，不转交 subagent。

### 禁止事项

- 不把“训练不学”直接归咎于算法，必须先排除环境、pipeline 和评估。
- 不用大范围重构代替最小诊断。
- 不为旧 claim / registry / contract 补兼容。

## 12. `rl-eval-auditor`

### 触发场景

- reward 很高但 success_rate 为 0。
- evaluation JSON、episode summary、success、termination reason 或 wrapper 结果互相矛盾。
- 训练和评估曲线不可比较。

### 检查项

- success condition 是否来自环境定义。
- termination/truncation reason 是否完整记录。
- `evaluation.json`、episode TSV/JSON 和 `metrics.json` 聚合是否一致。
- mean_reward、success_rate、mean_length 的计算是否正确。
- reward_terms 是否能解释最终指标。
- train/eval wrapper、VecEnv、Monitor、VecNormalize 是否一致。
- TD3/DDPG 等结果异常一致时，检查 seed、action noise、模型加载和实现路径。

### 输出

- `PASS`：评估可信。
- `WARN`：结果可看，但结论要标风险。
- `FAIL`：先修评估或重跑。
- `UNVERIFIABLE`：缺原始评估文件或 episode 证据。

## 13. `result-recorder`

### 触发场景

- 训练完成、同步远程结果、生成曲线、写分析或准备下一轮实验。

### 必须维护

```text
algorithms/<method>/result/<run_id>/
├── EXPERIMENT_PRESET.md
├── RUN_NOTE.md
├── metrics.json
├── commands.sh
├── remote_runs.md
├── monitor/TRAINING_MONITOR.md
├── evaluation/
├── plots/
└── ANALYSIS.md
```

轻量 sanity 至少写：

```text
RUN_NOTE.md
metrics.json
commands.sh
remote_runs.md
```

模板固定在：

```text
documents/experiments/templates/
```

### 记录原则

- `metrics.json` 只写可机器读取的指标、路径、commit、scenario、seed、设备和状态。
- `RUN_NOTE.md` 写人类可读的执行过程、异常、结论和下一步。
- `ANALYSIS.md` 写曲线解释、失败分类、是否值得 seed3 / full / 环境修改。
- 大模型、checkpoint、TensorBoard、视频只记录路径，不复制到 result 目录。

## 14. 辅助能力

### `yaml-config-maintainer`

使用场景：

- 修改 `gym_ocean/config/`。
- 新增 scenario / preset。
- 训练命令读不到配置或覆盖顺序异常。

要求：

- 配置键和 dataclass / loader 同步。
- 删除不用的旧键，不做兼容别名。
- 修改配置后跑配置加载测试和目标 scenario sanity。

### `test-guardian`

使用场景：

- 修改主库代码、训练入口、reward、termination、observation 或远程脚本。

要求：

- 有功能改动就补对应测试。
- 先跑最相关测试，再按风险扩大。
- 环境 reward / termination / observation 改动不能只跑单元测试，还要 random rollout + short smoke。

### `visualization-debugger`

使用场景：

- trajectory、terrain、current、渲染、视频或 plots 不可信。

要求：

- 可视化只读物理状态，不改变训练环境。
- 图表用于解释结果，不替代 metrics。
- 改可视化后跑对应 demo、测试或最小渲染检查。

## 15. 常见流程组合

### 环境 reward / termination 调整

```text
env-iteration
-> yaml-config-maintainer
-> test-guardian
-> env-trainability-gate
-> experiment-runner sanity/smoke
-> result-recorder
```

### 正式 baseline 训练

```text
experiment-runner
-> stable-baselines3-specialist
-> remote-experiment-runner
-> training-monitor
-> rl-eval-auditor
-> result-recorder
```

### 远程长训练监控

```text
training-monitor
-> runtime-watchdog
-> training-quality-monitor
-> result-recorder
```

### 训练失败诊断

```text
failure-doctor
-> runtime-watchdog 或 training-quality-monitor
-> env-iteration / stable-baselines3-specialist / rl-eval-auditor
-> test-guardian
```

### 多 seed 确认

```text
experiment-runner
-> remote-experiment-runner
-> training-monitor
-> rl-eval-auditor
-> result-recorder
```

## 16. Archive 内容取舍

| Archive skill | 保留内容 | 删除或替换内容 |
| --- | --- | --- |
| `env-iteration` | 改动假设、random rollout、短 smoke、不要反推 success | Arbor Lite、handoff 到内部 skills、旧 `reward_info` 字段 |
| `env-validation-loop` | API/space/seed/reward/termination/random rollout/smoke 检查 | `ENV_CONTRACT.md`、强制 artifact gate、旧 index/audit |
| `env-trainability-gate` | 可训练性 verdict、reward/length/termination 分布、PPO/SAC smoke | 旧 trainability_smoke 目录强制结构 |
| `experiment-runner` | baseline-first、run plan、本地/远程选择、多 seed | `.agents` 脚本、旧 contract 字段、完整 audit 门槛 |
| `remote-experiment-runner` | 远程节点定位、Git-only 同步、tmux/log/status | 旧 artifact layout、claim/audit 串联 |
| `stable-baselines3-specialist` | PPO/SAC/TD3/DDPG、VecEnv、VecNormalize、action noise、eval 一致性 | 把环境归一化写入 env、旧 baseline 路径 |
| `training-monitor` | CONTINUE/WAIT/STOP/INSPECT/COMPLETED 决策 | `reports/AUTOMATION_STATE.json` 强制依赖 |
| `runtime-watchdog` | SSH/tmux/GPU/log/OOM/stale 检查 | 旧 automation state contract |
| `training-quality-monitor` | reward/loss/success/NaN/plateau/mismatch 诊断 | verified registry 和 claim 风险输出 |
| `failure-diagnosis` | 失败分类、最小下一步 | `claim_integrity_failure` 分类 |
| `rl-eval-auditor` | success、termination、reward_terms、wrapper、聚合一致性 | claim 风险语言 |
| `training-pilot-search` | 短预算候选、单句 hypothesis、crash/OOM 也记录 | `TRAINING_CONTRACT.md` 强制、registry、claim promotion |
| `training-confirmation` | 多 seed、baseline、candidate、ablation、成本检查 | 论文级 audit/verifier |
| `training-queue` | 多 seed / 多配置队列思路、状态机 | `queue_state/` 作为强制日常 layout |
| `experiment-automation-manager` | 只读 heartbeat 思路、连续失败停止 | 创建内部 automation agent |
| `artifact-layout-manager` | 固定 result 路径、轻量摘要、大产物只记路径 | 旧完整目录树、`index.json` 强制、claims/registry |
| `training-audit` | 评估一致性、seed cherry-pick、metric mismatch 警惕 | 正式 claim audit 流程 |
| `verified-result-registry` | 字段级可追溯思想 | `verified_results.jsonl` 日常输出 |
| `training-result-to-claim` | 不夸大结论、pilot 不写 robust/general | `claims/` 目录和 claim verdict 流程 |

## 17. 当前结论

Gym-Ocean 当前需要的不是一套可执行的内部 skills 系统，而是一套稳定、轻量、可重复的训练能力纪律。

保留的核心是：

- 环境定义严格；
- 训练执行固定；
- 远程同步严格；
- 监控只读；
- 失败诊断分类；
- 结果位置固定；
- 分析不夸大；
- 不向旧流程兼容。

后续如果需要论文级证据，再基于当前 `result/<run_id>/`、`metrics.json`、evaluation 原始文件和
多 seed 结果补充一套新的轻量审计流程，不恢复 archive 的 contract / registry / claim 体系。
