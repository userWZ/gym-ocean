---
name: training-research-loop
description: >-
  在 Gym-Ocean 中做深度强化学习工程研究时使用。覆盖 Gymnasium 环境验证、
  trainability gate、远程 GPU 训练、pilot tuning、多 seed confirmation、消融、
  监控、审计、verified result registry 和 result-to-claim。适用于用户要求设计或执行
  DRL 实验体系、baseline/safe_rl/residual_rl/pinn 训练、环境可训练性验证、
  agent/skill/automation 工作流，或提到 ARIS、autoresearch、ResearchClaw。
---

# Gym-Ocean DRL Research Loop

> **Canonical sources:** artifact 与字段 contract 见 `.agents/skills/_shared/artifact-layout.md`；
> verdict 词表见 `.agents/skills/_shared/verdicts.md`；failure 分类见 `.agents/skills/_shared/failure-taxonomy.md`；
> WRITE_SET 三档与角色分离见 `.agents/skills/_shared/write-set-policy.md`。
> 本 SKILL.md 是流程与阶段编排入口，规则细节以 shared references 为准。

## 目标

Gym-Ocean 既是 Gymnasium 环境仓库，也是 DRL 算法实验仓库。任何训练结论都必须同时
满足环境可信和训练可信：

```text
Environment Track:
env contract -> API/config preflight -> invariants -> random rollout
-> trainability smoke -> env validation verdict

Training Track:
training contract -> bridge/preflight -> sanity -> baseline
-> pilot tuning -> confirmation/ablation -> audit -> result-to-claim
```

核心边界：

- 实验相关请求默认是 Plan Only：除非用户明确批准执行和 `WRITE_SET`，不得创建文件、
  生成脚本、提交远程任务或启动训练。
- 所有环境验证和训练实验必须先进入 `artifact-layout-manager` 定义的标准目录结构；
  不允许临时自造 result 目录、散落日志或只保留远程 tmux 状态。
- 环境验证先于训练结论。
- `autoresearch` 风格 pilot 只负责发现候选。
- ARIS 风格 confirmation/audit/result-to-claim 才能把候选升级为可防守证据。
- 所有 claim 数字必须能追溯到 env validation、run context、episode evidence 和
  `verified_results.jsonl`。

## 使用边界

使用本 skill：

- 用户要设计、执行、监控或审计 DRL 训练实验。
- 用户要把 baseline / safe_rl / residual_rl / pinn 结果升级为可防守证据。
- 用户要把环境验证、训练 contract、远程执行、审计和 claim 串成完整研究流程。

不要使用本 skill：

- 用户只是在讨论或维护 skill/subagent/AGENTS 设计；这种情况使用 `skill-creator` 和相关协作文档。
- 用户只修改单个环境、配置、测试或可视化模块且没有训练研究目标；优先使用对应专用 skill。
- 用户没有明确要求 subagent/并行代理；主 agent 应直接按 skills 执行。

## 执行权限模型

所有实验相关请求默认分三阶段：

```text
Plan Only -> Dry Run -> Execute With Approved WRITE_SET
```

- Plan Only：只输出目标、命令、远程机器、artifact plan、临时产物和清理策略。
- Dry Run：只允许读取文件、检查已有 CLI、检查远程状态和运行 `--dry-run`。
- Execute：必须有用户明确批准的 `WRITE_SET`。只能写入 `WRITE_SET` 中的路径。

`artifact plan` 必须列出将创建或更新的标准文件，至少包括：

- 环境验证：`ENV_CONTEXT.json`、`ENV_CONTRACT.md`、`rollout_checks/`、
  `trainability_smoke/`、`reports/`、`audit/` 和 `index.json`。
- 训练 run：`RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、
  `TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、`queue_manifest.yaml`、
  `queue_state/queue_state.json`、`metrics/results_summary.json`、`reports/`、
  `audit/`、`claims/`、`verified_results.jsonl` 和 `index.json`。

未获批准时禁止：

- 新增 task-specific helper `.py`。
- 写入 `analysis/env_validation/scripts/`、`scripts/`、`gym_ocean/`、`tests/`、`documents/`。
- 保存 `model.zip`、checkpoint、完整 TensorBoard、视频、长轨迹和完整大日志副本。
- 启动远程训练或创建 heartbeat automation。

## 角色分离

实验执行 agent 不写代码。它只能读取已有文件、调用已有入口、提交远程实验、监控状态和
收集轻量结果。工程修改或训练侧候选实现必须进入单独的 Engineering / Tuning Change
流程，由主 Codex 在用户批准的 `WRITE_SET` 内完成。

默认禁止实验执行 agent：

- 新增或修改 `.py`、`.sh`、`.yaml`、环境代码、训练代码、测试或文档。
- 为了让实验跑通而改 evaluator、metric、success condition、环境定义或配置真值。
- 生成 helper script 或把临时代码写入仓库。

如果实验需要代码或配置变更，必须停止并输出：

```text
ENGINEERING_HANDOFF
Problem:
Evidence:
Required code/config changes:
Suggested files:
Suggested tests:
Why execution cannot continue safely:
```

只有用户明确切换到工程修改流程后，才可以使用 `env_architect`、`tdd_guardian`、
`yaml_master` 或普通代码编辑能力。

主 Codex 的 Engineering / Tuning Change 流程可以编辑代码，但必须同时满足：

- 用户明确批准 `WRITE_SET` 和 editable tuning surface。
- 修改范围只限 contract 声明的训练侧文件或明确批准的工程修复文件。
- 不修改 evaluator、success metric、environment ground truth、任务定义、termination 语义、
  claim 数字来源或已冻结环境配置。
- 修改后运行与风险匹配的测试、sanity 或 dry-run。
- 若要远程运行，候选改动必须先提交并推送；远程只拉取已提交代码。

## 必读顺序

1. 先读仓库根目录 `CURRENT_FOCUS.md` 和 `AGENTS.md`，确认当前分支边界。
2. 若任务涉及新建/修改/验证环境，同时使用 `env-validation-loop`；修改 `gym_ocean/envs/`
   或 `gym_ocean/environment/` 时同时使用 `env_architect` 和 `tdd_guardian`。
3. 若任务涉及 `config/` YAML 层级覆盖，同时使用 `yaml_master`；训练引用新 preset 前必须有
   环境验证记录或明确标记 exploratory。
4. 若任务涉及远程 GPU、tmux、overnight 队列或用户明确说不要本地训练，同时使用
   `remote-experiment-runner`、`experiment-automation-manager`、`runtime-watchdog` 和
   `training-quality-monitor`。
5. 若任务涉及 PPO/SAC/TD3/DDPG、VecEnv、action noise、EvalCallback 或 seed，可同时使用
   `stable-baselines3-specialist`。
6. 若任务涉及 success_rate、termination、reward/eval 不一致，使用 `rl-eval-auditor`。
7. 若任务涉及跨 skill 衔接、artifact gate、audit/claim gate 或自动化队列，读取
   `references/integration-contract.md`。

## Gym-Ocean 边界

- 算法训练、评估和实验入口放在 `algorithms/<algo>/`，不要把算法实现放回 `gym_ocean/`。
- 训练产物写入 `algorithms/<algo>/output/`。
- 评估、图表、轨迹、视频、审计和 claim 结果写入
  `algorithms/<method>/result/<run_id>/`。
- 环境验证结果写入 `analysis/env_validation/result/<env_validation_id>/`，不归属于某个算法。
- 长期维护文档才放 `documents/architecture/` 或 `documents/guides/` 并原位更新。
- 历史实验总结如需进入 `documents/experiments/`，文件名使用 `YYYY-MM-DD_topic.md`，并带 YAML front matter。

## 产物约定

环境验证 run 优先维护：

- `ENV_CONTEXT.json`
- `ENV_CONTRACT.md`
- `config_snapshot/`
- `rollout_checks/random_policy_summary.json`
- `rollout_checks/random_policy_episodes.tsv`
- `trainability_smoke/results_summary.json`
- `reports/ENV_VALIDATION_REPORT.md`
- `audit/ENV_AUDIT.json`
- `index.json`

训练 run 优先在 `algorithms/<method>/result/<run_id>/` 维护：

- `RUN_CONTEXT.json`
- `METHOD_CONTEXT.json`
- `ENV_DEPENDENCIES.json`
- `TRAINING_CONTRACT.md`：锁定 evaluator、数据划分、指标、预算、editable tuning surface。
- `EXPERIMENT_PLAN.md`：claim-driven 正式实验计划。
- `results.tsv`：pilot search 每轮结果，通常不提交。
- `EXPERIMENT_TRACKER.tsv`：正式实验状态表。
- `PILOT_SEARCH_NOTES.md` 与 `PILOT_CANDIDATES.md`：pilot 经验和待确认候选。
- `CONFIRMATION_PLAN.md`：多 seed / full budget 验证与消融矩阵。
- `queue_manifest.yaml` 与 `queue_state/queue_state.json`：多 job 队列配置和状态。
- `reports/TRAINING_MONITOR.md`：训练健康检查记录。
- `reports/AUTOMATION_STATE.json`：Codex heartbeat/cron 监控状态、连续失败次数、最后决策和阻塞原因。
- `audit/EXPERIMENT_AUDIT.md` / `audit/EXPERIMENT_AUDIT.json`：完整性审计。
- `claims/CLAIMS_FROM_RESULTS.md`：结果到 claim 的 verdict。
- `verified_results.jsonl`：claim 可引用数字的唯一可信来源。
- `index.json`：run 的机器可读入口。

以上不是建议目录，而是默认强制 layout。旧 run 缺失这些文件时，先 backfill 或显式降级为
legacy/exploratory；不要在旧 layout 上继续创建 automation、audit 或正式 claim。

模板在本 skill 的 `templates/` 目录；初始化训练 run 时优先从模板复制
`RUN_CONTEXT.json`、`METHOD_CONTEXT.json`、`ENV_DEPENDENCIES.json`、`EXPERIMENT_PLAN.md`、
`queue_manifest.yaml`、`queue_state.json`、`AUTOMATION_STATE.json`、`index.json`、
`results_summary.json` 和相关 Markdown/TSV 文件；复制时必须放入标准位置，例如
`queue_state.json` -> `queue_state/queue_state.json`、
`AUTOMATION_STATE.json` -> `reports/AUTOMATION_STATE.json`、
`results_summary.json` -> `metrics/results_summary.json`，再填入真实路径、commit、seed、
server 和指标。确定性脚本在
`scripts/` 目录。

## 跨 Skill 集成门槛

参考 ARIS 的 integration contract 思路：任何“一个 skill 的输出触发另一个 skill”
的关键衔接，都不能只靠自然语言提醒，必须具备：

- activation predicate：明确哪个文件、字段、状态或命令结果允许进入下一阶段。
- canonical helper：优先调用脚本/命令，不让 agent 凭记忆重写判断逻辑。
- concrete artifact：写出 JSON/JSONL/TSV/Markdown/log/index 证据。
- visible checklist：长流程要有可见 checklist 或 tracker。
- backfill path：旧 run 缺证据时有修复或降级路径。
- verifier：进入 claim 前有确定性校验命令。

最小 verifier 支持五档 mode：

```bash
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun|pilot|confirmation|claim|automation
```

各 mode 的最低 artifact 门槛见 `.agents/skills/_shared/artifact-layout.md` §3。
`status == "FAIL"` 时退出码为 1，pipeline 应直接卡断后续阶段。

## 阶段流程

### Phase Q：Exploratory Quickrun（可选，新增）

适用于"先跑个 PPO 看曲线"、"测试任务能否 step"、"看 reward 量级"等探索性场景，
避免完整 contract 门槛劝退后被用户私下绕过。

最低门槛：

```text
algorithms/<method>/result/<run_id>/
├── RUN_CONTEXT.json   ("mode": "exploratory_quickrun" + run_id + 简短描述)
└── index.json
```

允许：

- 跑训练、看 reward / loss / success_rate 曲线
- 在 result 目录写 scratch JSON / 临时 plot
- 决定要不要 promote 成 pilot

禁止：

- 写非空 `verified_results.jsonl`
- 创建 `reports/AUTOMATION_STATE.json` / 任何 automation
- 写 `claims/`
- 把 quickrun 数字写入论文 / 报告 / 组会 PPT

verifier：

```bash
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun
```

需要升级时：去掉 `RUN_CONTEXT.json.mode` 字段或改为正式值，补齐 pilot 最低门槛文件，
再跑 `--mode pilot` 通过后进入 Phase T1。

### Phase E0：Environment Contract

任何正式训练前，先锁定任务环境定义：

- scenario/config path 与 SHA256。
- env class 与 Gymnasium id。
- observation/action space 语义。
- reward components。
- termination/truncation reasons。
- success condition。
- 物理、安全、约束和边界不变量。
- random rollout 和 trainability smoke 通过标准。

### Phase E1：Environment Validation

执行：

- API/space/reset/step 检查。
- 配置加载和 seed 确定性检查。
- 物理/安全不变量检查。
- reward/termination/success 审计。
- random policy rollout。
- PPO/SAC 短预算 trainability smoke。

输出 verdict：`validated`、`validated_with_warnings`、`exploratory_only`、`failed`。

### Phase T0：Training Contract

冻结比较口径，防止 metric hacking、evaluator 漂移和环境漂移。

必须记录：

- primary metric、方向、最小有意义 delta 和解析方式。
- secondary metrics：VRAM、吞吐、参数量、wall-clock、稳定性。
- `env_validation_id`、`ENV_DEPENDENCIES.json`、scenario/config hash 和 known warnings。
- immutable files：eval、metric、数据 split、tokenizer、参考配置。
- editable tuning surface：主 Codex 可在批准 `WRITE_SET` 内修改的训练侧文件、参数或配置。
- baseline / pilot / confirmation 命令。
- pilot 与 confirmation 预算、timeout、seed policy。
- keep / fail / crash / simplicity policy；如需 revert，限定在隔离分支或专用 worktree。

有 immutable files 后，使用：

```bash
python .agents/skills/training-research-loop/scripts/check_immutable_hashes.py \
  --contract algorithms/<algo>/result/<run_id>/TRAINING_CONTRACT.md \
  --root .
```

若 run 目录已经创建，先用 artifact verifier 做早期检查：

```bash
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<algo>/result/<run_id> \
  --mode pilot
```

如果 verifier 报缺标准目录或标准文件，不要继续启动训练或解释结果；先让
`artifact-layout-manager` backfill layout，或向用户请求批准新的 `WRITE_SET`。

### Phase T1：Bridge And Baseline

先用 `drl-experiment-bridge` 将计划转成 argparse/config/queue/sanity/remote submit。
训练第一件事永远是原始 baseline，不直接改代码。

要求：

- 命令必须来自 `TRAINING_CONTRACT.md`。
- 环境依赖必须来自 `ENV_DEPENDENCIES.json`；环境未验证时 run 标记为 exploratory。
- 日志重定向到文件，不把完整训练日志灌入上下文。
- 解析 primary metric、episode-level evidence 和关键资源指标。
- 记录到 `results.tsv` 和 `EXPERIMENT_TRACKER.tsv`。
- baseline 跑不通时，先修 setup / pipeline bug，不进入研究改动。

### Phase T2：Pilot Tuning

采用 autoresearch 风格短预算搜索，但先区分两个 workflow：

- Pilot execution skill path：只运行已批准的候选命令或配置，写入批准的结果文件；
  若需要改代码或配置，返回 `ENGINEERING_HANDOFF`。
- 主 Codex 的 Engineering / Tuning Change 流程：在用户批准的 `WRITE_SET` 内实现候选，
  然后交给对应 execution skill 或远程 runner 执行。

候选实现阶段只允许 contract 允许的 DRL 调参：

1. 记录起点 commit 和 git 状态。
2. 形成一个单句 hypothesis。
3. 主 Codex 只能编辑 contract 允许且已批准的训练侧文件或参数。
4. 提交候选改动，或把纯参数候选记录到批准的 run manifest。
5. execution skill path 运行 pilot 命令，日志写入 `logs/pilot/` 或批准的结果目录。
6. 用机械规则解析 metric。
7. 把成功、失败、OOM、crash 都写入 `results.tsv`。
8. 指标变好或性能持平但更简单/更省资源则 keep；否则标记失败。
9. 需要 revert 时只在隔离分支或专用 worktree 中由主 Codex 非交互执行，不覆盖用户未提交改动。

解析日志可用：

```bash
python .agents/skills/training-research-loop/scripts/extract_metrics.py \
  --log path/to/run.log \
  --metric-name success_rate \
  --metric-regex '^success_rate:\s*([0-9.]+)' \
  --memory-regex 'peak_vram_mb:\s*([0-9.]+)' \
  --json-out path/to/metric.json
```

注意：如果当前 worktree 有用户未提交改动，不要使用 `git reset --hard` 覆盖它们。只在干净的专用分支或明确隔离的候选 commit 上执行 revert；pilot execution path 不自行 revert。

允许调参包括 learning rate、batch size、PPO n_steps/n_epochs、SAC/TD3/DDPG
buffer/learning_starts/action noise、reward scale、normalization 和 seed 扩展。
禁止修改 evaluator、success metric、environment ground truth、任务定义和已冻结环境配置。

### Phase T3：Candidate Promotion

把 pilot winner 升级成 confirmation 候选：

- best metric candidate。
- best simplicity candidate。
- best cost / VRAM candidate。
- 机制上最可信的 candidate。
- 值得组合的 near miss。

写入 `PILOT_CANDIDATES.md` 和 `CONFIRMATION_PLAN.md`，并明确每个候选需要哪些 ablation 才能支持 claim。

### Phase T4：Confirmation And Ablation

正式验证围绕 claim，而不是围绕“多跑一些 benchmark”。

默认实验块：

- sanity：最终预算设置下管线不坏。
- baseline：相同预算和 evaluator 下重跑。
- main candidate：候选方法。
- decisive ablation：移除关键组件、替换为简单替代、控制参数/算力。
- simplicity / cost check：同等指标下是否更简单、更省。
- failure analysis：负例、压力场景或定性诊断。

seed policy：

- pilot 默认 1 seed。
- confirmation 在随机性显著且预算允许时默认 3 seeds。
- delta 小或方差大时增加 seeds。
- 不允许只报告 best seed。

### Phase T5：Queue, Watchdog And Monitor

超过 5 个 job、有多 seed/grid、阶段依赖、OOM retry 或远程 overnight 时，使用 manifest 队列。

队列必须持久化：

- `queue_manifest.yaml`：计划。
- `queue_state/queue_state.json`：状态机。
- per-job log：stdout/stderr。
- expected output：JSON/CSV 可解析结果。

监控分两层：

- `runtime-watchdog`：SSH、tmux、GPU、log growth、result file growth、OOM、stale session。
- `training-quality-monitor`：reward、loss、eval metric、success_rate、NaN/Inf、plateau、发散。

长任务、overnight run 或预计超过 10-15 分钟的远程训练，使用 `experiment-automation-manager`
创建或维护 Codex heartbeat/cron。automation 只负责定时唤醒，不负责研究决策。每次唤醒必须：

1. 读取 `RUN_CONTEXT.json`、`TRAINING_CONTRACT.md`、`ENV_DEPENDENCIES.json` 和
   `reports/AUTOMATION_STATE.json`。
2. 执行只读 runtime 和 quality 检查。
3. 追加到 `reports/TRAINING_MONITOR.md`。
4. 更新 `reports/AUTOMATION_STATE.json`。
5. 在 `COMPLETED`、`STOP`、`INSPECT` 或 `BLOCKED` 时通知主 Codex，停止、暂停或降频 automation。

监控返回五类判断：

- `CONTINUE`：健康或噪声可接受。
- `WAIT`：信号不足，需要稍后再看。
- `STOP`：NaN/Inf、反复发散、OOM loop、进程死、日志停滞等。
- `INSPECT`：需要主 agent 或用户判断。
- `COMPLETED`：全部 job 完成，进入 result ingest/audit。

automation 硬边界：

- 不启动新实验。
- 不同步代码。
- 不修改代码、配置、evaluator、metric、success condition、环境定义或 claim 数字来源。
- 不写正式 claim。
- 不隐藏 automation 自身失败；连续 3 次 SSH/权限/路径失败时写入 `blocked_reason`。

### Phase T6：Integrity Audit

执行者不能自己给自己背书。审计默认由主 Codex 切换到独立审计 skill pass 只读完成；
只有用户明确要求并行隔离时才使用 subagent 包装。

检查：

- 环境验证 verdict 是否允许当前 claim。
- `ENV_DEPENDENCIES.json` 是否存在且 hash 匹配。
- immutable file hash 是否变化。
- ground truth 来源是否真实、是否使用模型输出冒充 GT。
- metric 是否正确计算，是否自归一化。
- episode-level evidence 是否存在。
- `verified_results.jsonl` 是否覆盖 claim 数字。
- claim 中的数字是否能在 result/log 中逐项找到。
- metric 函数是否真的被调用。
- planned seeds、crash、OOM 是否被完整记录。
- 叙事范围是否超过实际任务、数据、seed 和预算。
- reward 高但 success_rate 为 0、TD3/DDPG 异常一致、termination reason 异常等 RL-specific warning 是否标记。

审计失败时，不要删除结果；要标记 non-comparable 或 integrity concern，并进入修复/重跑。
审计 reviewer 只能依据原始 artifact 路径、日志、JSON/TSV 和 registry 判断；不要把执行者的
口头总结当证据。

### Phase T7：Result-To-Claim

每个 claim 使用以下 verdict：

- `supported`
- `partially_supported`
- `not_supported`
- `unsupported_due_to_integrity_concern`
- `not_evaluable_yet`

只允许写证据支持的结论。一个短预算正结果不能写成 “robust / general / comprehensive / SOTA”。
未进入 `verified_results.jsonl` 的数字不能写入 claim。环境 verdict 为 `failed` 或
`exploratory_only` 时，正式算法 claim 必须降级。
写 `claims/CLAIMS_FROM_RESULTS.md` 前必须运行 `verify_research_artifacts.py --mode claim`；
失败则先补 evidence 或把 verdict 降级。

## Subagent 兼容说明

Gym-Ocean 的默认执行单元是 skill，不是 subagent。主 Codex 直接按本 skill 串联
`env-validation-loop`、`training-contract`、`remote-experiment-runner`、`training-audit`
等阶段入口。

`.agents/subagents/` 只作为兼容角色卡保留：只有用户明确要求“使用 subagents”、
“并行代理”或“隔离审计代理”时，才把角色卡作为 delegation prompt 的薄包装。没有明确要求时，
不要主动拆 subagent，也不要把 subagent 白名单当作必须维护的主流程。

## 参考方法

更完整的方法抽取见 `references/method-extraction.md`。跨 skill artifact gate 见
`references/integration-contract.md`。DRL 双轨架构见
`documents/guides/11_drl_research_agent_architecture.md`。需要复查设计来源时再读取，避免平时占用上下文。
