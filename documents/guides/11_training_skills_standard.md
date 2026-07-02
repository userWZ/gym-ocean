---
title: Gym-Ocean 训练工作流与 Skills / Agents 规范
version: 2.2.0
created: 2026-06-25
updated: 2026-07-02
author: Wang Zihao
status: draft
---

# Gym-Ocean 训练工作流与 Skills / Agents 规范

本文是 Gym-Ocean DRL 训练迭代的**唯一流程入口**。它先定义"谁负责什么"（四层模型），
再给出主循环和证据分档，最后用**分层治理**说明 21 个 `.agents/skills/` 与 6 个 `.agents/agents/`
的 tier、归属和调用边界（保留全部，不砍、不休眠）。

当前主线目标（决定了本规范的取舍）：

1. 在各任务环境上**训练出有效 baseline**。
2. reward 不好时做**奖励塑形（reward shaping）**。
3. 在不同 worktree 里**训练和比较不同算法**（PPO / SAC / TD3 / DDPG）。

这三件事都落在 **daily / formal** 两档，几乎不触及 claim 档。论文级证据（claim 档）只在真正
写论文 / 对外报数字时启用，且必须由工具生成，不让人事后补账。

---

## 0. 混乱的根源与统一心智模型

过去的混乱来自四个层次被搅在一起。分开后每层职责清晰：

| 层 | 是什么 | 谁执行 | 载体 | 治理方式 |
| --- | --- | --- | --- | --- |
| ① 工具层 | 确定性代码，跑一次产出固定结果，是唯一"真相源" | 直接运行 | `train.py`、`evaluate.py`、`validate_env.py`、`aggregate_seeds.py`、`remote_experiment.py` | 唯一证据来源 |
| ② 规范层 | 目录边界、纪律、证据分档 | 人 + AI 读了遵守 | `AGENTS.md`、`CLAUDE.md`、本文件 | 薄 |
| ③ Skill 层 | 判断型检查清单（怎么调、怎么验、怎么诊断） | 主 Codex 读了照做 | `.agents/skills/`（21 个，按 tier 分层） | 分层治理，不砍 |
| ④ Agent 层 | 角色卡（role card），供显式调用 subagent 时作提示词 | 主 Codex 显式调用 | `.agents/agents/`（6 个 role card） | 只作 role card，不自治 |

核心原则（分层治理，而非大规模砍/休眠）：

- **工具是真相源**：run layout、config 快照、metrics、evaluation evidence、VecNormalize 对齐、
  多 seed 聚合由工具自动生成；skill 和文档不重复定义这些格式。
- **规范薄**：只保留目录边界、证据分档、DRL gate 检查项和工程纪律。
- **skill 分层不分砍**：21 个 skill 全部保留；`SKILL.md` frontmatter 只放 `name` /
  `description`，`tier` / `status` / `owner_agent` / `tool_generated_artifacts`
  放在正文 `## 治理元数据` 中，标清"什么时候用、归哪个 agent、哪些产物由工具生成"。
- **agent 是 role card**：6 个 agent 保留为角色卡，由主 Codex 在需要时显式调用，不做隐藏自治流程、
  不自行串联。它们的价值是让 Codex 按 skill 类型快速进入某个角色，而不是自动编排。

---

## 1. 证据三档

| 档 | 触发场景 | 应产出 | 由谁产出 |
| --- | --- | --- | --- |
| **daily** | 本地 sanity / smoke、单次调参、reward 迭代 | `RUN_NOTE.md` + `metrics.json` + `commands.sh` + reward 曲线 | `train.py`（daily 模式，轻量） |
| **formal** | 3 seed、远程长训练、要下"算法有效/比较"结论 | daily 全部 + `config/` 快照 + `RUN_CONTEXT.json` + `evaluations/` + `metrics/results_summary.json` | `train.py` + `evaluate.py` 自动 |
| **claim** | 写论文 / 报告 / 对外结论 | formal 全部 + `verified_results.jsonl` + `audit/` + `claims/` | claim 档工具（按需启用，不日常触发） |

daily 不强制 audit / claims / registry；formal 由工具补齐 gate 产物；claim 只在需要时升级。

---

## 2. 主循环

三个目标 = 一个内循环（reward shaping）+ 外层的正式训练与算法比较：

```text
[改环境 reward/termination]  gym_ocean/envs/<env>/rewards.py + config
        │
        ▼
[环境验证]  validate_env.py --config <scenario> --episodes 20     ← random rollout
        │
        │  只改 reward 数值 → 跳过本地 smoke，直接远程
        ▼
[(可选) 本地 pipeline smoke]  train.py --scenario <s> --algo ppo --timesteps 1000 --n-envs 1
        │                    仅当改了观测/动作空间/wrapper/config/train.py 时
        ▼
[远程 pilot / 正式训练]  remote_experiment.py submit <host> ...
        │
        ▼
[看曲线]  tensorboard --logdir algorithms/baseline/output/.../logs   ← 学习趋势只看远程训练，重点看 reward 分项
        │
   可学 / 分项合理？── 否 ──▶ 回到"改环境 reward"（内循环 = reward shaping）
        │ 是
        ▼
[正式训练 3 seeds]  remote_experiment.py submit <host> ...           ← formal 档
        │
        ▼
[评估]  evaluate.py --model .../best_model.zip --scenario <s> --output-dir <result_dir>
        │
        ▼
[多 seed 聚合]  aggregate_seeds.py --glob '<...>_seed*' --label <run>  → seeds_summary.json
        │
   baseline 有效（mean±std）？── 否 ──▶ 回到"改环境 reward" 或 调参
        │ 是
        ▼
[换算法比较]  worktree + td3.yaml/ddpg.yaml，同一 scenario / eval 协议 / seed 集 → 各自 aggregate
```

- **内循环（目标 ②）**：改 reward → random rollout →（只改 reward 数值直接）远程 pilot 看分项曲线 → 再改；
  只有改了观测/动作空间/wrapper/config/train.py 时才在中间补一次可选本地 pipeline smoke 排除接线错误。
- **拿 baseline（目标 ①）**：内循环收敛后 → 3 seed 正式训练 + 评估 + `aggregate_seeds.py` 聚合。
- **算法比较（目标 ③）**：不同 worktree / 不同算法 config，走同一评估口径与 seed 集，
  各算法分别 `aggregate_seeds.py`，比较 mean±std，不比 best seed。

---

## 3. Skill 分层治理（21 个全部保留）

不砍 skill。每个 `SKILL.md` 的 YAML frontmatter 保持 `skill-creator` 兼容，只放
`name` 和 `description`；分层治理信息放在正文开头的 `## 治理元数据` 块里，让
"什么时候用、归哪个 agent、哪些产物由工具生成"一目了然。

### 3.1 统一 SKILL.md 元数据

```yaml
---
name: <skill-id>
description: >-
  ...
---
```

```text
## 治理元数据
```

```yaml
tier: daily | formal | claim | subcheck | reference
status: active            # 当前是否为规范内技能
owner_agent: <agent-id>   # 主要归属的 role card
used_by_agents: [...]     # 可选：跨 agent 复用
tool_generated_artifacts: # 该 skill 相关、由工具自动生成的产物（不手工补）
  - "<artifact> : <生成工具>"
```

tier 含义：

- **daily**：日常主循环必用，用户直接暴露的入口。
- **formal**：3 seed / 正式比较 / 队列时启用。
- **claim**：写论文 / 对外报数字时启用，产物必须工具生成。
- **subcheck**：不单独暴露，作为某个 daily skill 的内部子检查。
- **reference**：被其他 skill 调用或作为 schema/verifier 参考，不独立驱动流程。

### 3.2 21 个 skill 分层表

| Skill | tier | owner_agent | 可取之处（保留的检查/纪律） |
| --- | --- | --- | --- |
| `env-validation-loop` | daily | environment-agent | 改环境后 API/space/seed/reward/termination 审计 + random rollout |
| `env-trainability-gate` | daily | environment-agent | PASS/WARN/FAIL 工程可运行性、reward/length/termination 分布、pipeline smoke |
| `stable-baselines3-specialist` | daily | training-design-agent | PPO/SAC/TD3/DDPG 参数、VecEnv、VecNormalize 一致性、action noise |
| `training-monitor` | daily | monitor-diagnosis-agent | CONTINUE/WAIT/STOP/INSPECT/COMPLETED 决策 |
| `rl-eval-auditor` | daily | monitor-diagnosis-agent | success 来源、termination、eval 一致、reward 高但 success=0 |
| `failure-diagnosis` | daily | monitor-diagnosis-agent | runtime/pipeline/environment/algorithm/recording 五类失败 + 最小下一步 |
| `remote-experiment-runner` | daily | remote-ops-agent | 节点选择、Git-only 同步、worktree→远程映射、submit/status/tail |
| `env-architect` | reference | environment-agent | Gymnasium API、与底层物理解耦、space/dtype（由 env-validation-loop 调用） |
| `drl-experiment-bridge` | reference | training-design-agent | scenario 可加载、config 来源正确、sanity-first preflight 清单 |
| `artifact-layout-manager` | reference | research-orchestrator | schema 参考 + `verify_research_artifacts.py` 校验器 |
| `runtime-watchdog` | subcheck | remote-ops-agent | SSH/tmux/GPU/log/OOM/stale（training-monitor 的运行时子检查） |
| `training-quality-monitor` | subcheck | monitor-diagnosis-agent | reward/loss/success/NaN/plateau/mismatch（training-monitor 的质量子检查） |
| `training-contract` | formal | training-design-agent | 比较前冻结 evaluator/metric/seed 口径（hash 契约属 claim） |
| `training-confirmation` | formal | evidence-audit-agent | 多 seed、baseline vs candidate、ablation、不报 best seed |
| `training-pilot-search` | formal | training-design-agent | 短预算候选、单句 hypothesis、crash/OOM 也记录 |
| `training-queue` | formal | remote-ops-agent | 多 job / 多 seed / 阶段依赖状态机 |
| `experiment-automation-manager` | formal | remote-ops-agent | 只读 heartbeat、连续失败即停 |
| `training-research-loop` | formal | research-orchestrator | 端到端阶段路由（成体系 campaign 时） |
| `training-audit` | claim | evidence-audit-agent | 评估一致性、seed cherry-pick、metric mismatch 警惕 |
| `verified-result-registry` | claim | evidence-audit-agent | "每个数字可追溯到 source" |
| `training-result-to-claim` | claim | evidence-audit-agent | 不夸大、pilot≠robust/general |

小结：**daily 7 + reference 3 + subcheck 2 + formal 6 + claim 3 = 21**。日常主循环只需 daily 7 个
（reference/subcheck 由它们自动带出）；formal / claim 在升级证据强度时按 tier 启用。

---

## 4. 日常必用 Skills（A 组细则）

以下 skill 在对应场景**必须**被主 Codex 使用；输出为轻量 verdict + 证据路径，不新增重文件。

### 4.1 `env-validation-loop`（调用 `env-architect`）

- 触发：改 `gym_ocean/envs/<env>/` 的 reward / termination / success / observation / wrapper / preset。
- 关键检查：`reset` 返回 `(obs, info)`、`step` 返回 5 元组；space/dtype/shape/seed 稳定；
  任务环境不重写车辆 / 海流 / 地形真值；reward 分项、termination reason、success 条件可解释；
  observation 暴露真实物理量（归一化在训练侧）。
- 最低验证：
  ```bash
  conda run -n auv pytest tests/unit/envs/ tests/integration/test_info_contract.py -m "not slow"
  conda run -n auv python algorithms/baseline/validate_env.py --config <scenario> --episodes 20 --verbose
  ```
- 输出：环境是否可进入训练；不通过时给出最小修复点，不为让曲线好看而反推 success 阈值。

### 4.2 `env-trainability-gate`

- 触发：新环境 / 改了观测/动作空间/wrapper/config/train.py，进入远程训练前需确认管线能起跑；
  只改 reward 数值时不需要本 gate，直接 random rollout → 远程。
- 关键检查：random policy 稳定 reset/step 无 NaN/Inf；reward 尺度合理（非全 0/常数、终端奖励未压垮
  shaping、单步量级不失控）；termination 合理（非大量瞬间终止、非永远 timeout）；
  （可选）PPO/SAC pipeline smoke 能启动、保存模型、产出可解析日志。短步数结果不作为“可训练/不可训练”的证据。
- 输出 verdict：`PASS` / `WARN`（可探索但结论标风险）/ `FAIL`（先修环境）/ `UNVERIFIABLE`（缺日志先补）。

### 4.3 `stable-baselines3-specialist`

- 触发：训练 / 调参 PPO / SAC / TD3 / DDPG，或 train/eval 出现 wrapper、seed、归一化不一致。
- 关键检查：算法超参来自 `algorithms/baseline/drl/configs/<algo>.yaml` 或 CLI，不写进
  `gym_ocean/config/`；PPO(on-policy) 与 SAC/TD3/DDPG(off-policy) 的 `n_envs` 差异有记录；
  VecEnv / Monitor / EvalCallback 一致；seed 同时作用于 env / action space / model；
  **VecNormalize**：训练开启则评估加载同一统计，`vec_normalize.pkl↔best_model.zip`、
  `vec_normalize_final.pkl↔final_model.zip` 时点对应；TD3/DDPG 结果异常一致时先查 action noise / seed / 加载逻辑。
- 输出：可比较 / 可复现的训练配置；改超参记为调参候选，不改 evaluator。

### 4.4 `training-monitor`（子检查 `runtime-watchdog` + `training-quality-monitor`）

- 触发：查看训练状态 / 远程日志 / TensorBoard，决定是否继续。
- 运行时子检查：SSH / tmux / GPU / `run.log` 增长 / result 文件 / OOM / stale。
- 质量子检查：reward、eval mean reward、success_rate、episode length、termination、
  NaN/Inf、plateau、发散、reward 高但 success=0、train/eval wrapper mismatch。
- 输出：`CONTINUE` / `WAIT` / `STOP` / `INSPECT` / `COMPLETED`；`STOP` 必须有明确证据；
  连续 3 次 SSH/路径失败标 `INSPECT`，不静默重试；监控只读，不改代码/配置/evaluator/环境。

### 4.5 `rl-eval-auditor`

- 触发：reward 高但 success=0；evaluation 与 episode 证据 / termination / wrapper 互相矛盾；train/eval 不可比较。
- 关键检查：success 来自环境 `info` 明确字段（`termination.success` / `episode_summary.success` /
  `episode.success`），评估记录 success 来源（`evaluate.py` 已写 `success_source`）；termination reason 完整；
  `evaluation.json` 与 `episodes.tsv` 聚合一致；mean_reward / success_rate / mean_length 计算正确；
  reward 分项能解释最终指标；train/eval wrapper / VecEnv / VecNormalize 一致。
- 输出：`PASS` / `WARN` / `FAIL` / `UNVERIFIABLE`；WARN/FAIL 不删结果，只标风险与下一步。

### 4.6 `failure-diagnosis`

- 触发：训练崩溃 / 不学 / 结果离谱 / 远程异常；"为什么不收敛 / success 为 0 / 不同算法一样"。
- 五类失败：`runtime` / `training_pipeline` / `environment_definition` / `algorithm_or_hyperparam` /
  `result_recording`。
- 工作方式：先读最小证据（报错尾部、config、命令、最近改动、关键 result）；给最可能类别 + 备选；
  给一个最小可验证下一步。不把"不学"直接归咎算法，先排除 runtime / pipeline / environment / evaluation。

### 4.7 `remote-experiment-runner`

- 触发：预计 > 15 分钟；需要 5090 / ouc-server(3090x4) / 2080ti；多 seed / 多配置 / overnight。
- 节点：`5090` 单卡正式训练；`ouc-server` 多 seed/多配置队列；`2080ti` 仅 sanity/smoke。
- 关键纪律：远程只跑 Git/Gitee 已提交并同步的 HEAD；worktree→远程目录自动映射（映射失败才 `--remote-dir`）；
  代码只在本地改；不 scp/rsync 同步代码。
- 常用命令：
  ```bash
  python3 scripts/remote_gpu/remote_experiment.py inventory
  python3 scripts/remote_gpu/remote_experiment.py check <host>
  python3 scripts/remote_gpu/remote_experiment.py sync <host> --dry-run
  python3 scripts/remote_gpu/remote_experiment.py submit <host> --name <run_id> --sync --gpus <ids> -- <command>
  python3 scripts/remote_gpu/remote_experiment.py status <host>
  python3 scripts/remote_gpu/remote_experiment.py tail <host> <remote_run_id>
  ```
- 注意：`RUN_CONTEXT.json` 等 run 产物由 `train.py` 在运行时生成（可能在远程），preflight 不要求它们提交前就存在。

---

## 5. formal / claim 档 Skills（按 tier 启用）

以下 skill 保留为规范内技能，只在对应 tier 启用，日常不触发，也不作为 daily 必需产物：

- `training-contract`（formal）：比较前用**轻量口径约定**冻结 scenario / evaluator / metric / seed 集；
  immutable hash 契约仅 claim 档。
- `training-confirmation`（formal）：多 seed 聚合，保留"不报 best seed、同 evaluator 对比、关键组件有
  ablation"；聚合由 `aggregate_seeds.py` 产出 `seeds_summary.json`。
- `training-pilot-search` / `training-queue` / `experiment-automation-manager`（formal）：多候选 / 多 job /
  overnight 时按需。
- `training-research-loop`（formal）：成体系的 campaign 需要端到端阶段路由时使用。
- `training-audit` / `verified-result-registry` / `training-result-to-claim`（claim）：写论文 / 对外报数字时
  启用，产出 `audit/` / `verified_results.jsonl` / `claims/`；必须由工具生成，不手工补账。

reference / subcheck 档不单独驱动流程：`env-architect` 被 `env-validation-loop` 调用；
`drl-experiment-bridge` 作为提交前 preflight 参考清单；`artifact-layout-manager` 提供 schema 与
`verify_research_artifacts.py` 校验器；`runtime-watchdog` / `training-quality-monitor` 作为
`training-monitor` 的子检查。

---

## 6. Agents（`.agents/agents/`）：6 个 role card

保留 6 个 agent 作为**角色卡**，按 skill 类型划分，方便主 Codex 在需要时快速进入某个角色：

| Agent | 负责阶段 | 主要 skill |
| --- | --- | --- |
| `environment-agent` | 环境实现 / 验证 / 可训练性 | env-architect、env-validation-loop、env-trainability-gate |
| `training-design-agent` | 训练设计 / SB3 配置 / pilot | training-contract、drl-experiment-bridge、stable-baselines3-specialist、training-pilot-search |
| `remote-ops-agent` | 远程提交 / 队列 / 运行时健康 | remote-experiment-runner、training-queue、experiment-automation-manager、runtime-watchdog |
| `monitor-diagnosis-agent` | 训练监控 / 质量 / 失败诊断 / eval 初筛 | training-monitor、training-quality-monitor、runtime-watchdog、failure-diagnosis、rl-eval-auditor |
| `evidence-audit-agent` | confirmation / 审计 / registry / claim | training-confirmation、training-audit、verified-result-registry、training-result-to-claim、rl-eval-auditor |
| `research-orchestrator` | 阶段路由 / artifact gate 建议 | training-research-loop、artifact-layout-manager、failure-diagnosis |

约束（写入每个 agent 的 `## 使用约束（role card）` 与 frontmatter `autonomous_chaining: false`）：

- role card 只作提示词：由主 Codex 或用户**显式调用**，不做隐藏自治流程、不自行串联下一个 agent。
- "交接规则"是给主 Codex 的下一步**建议**，不是自动跳转。
- 日常三个主目标多为串行、人在环迭代，可直接在主 Codex 中按 daily skill 执行；需要隔离上下文、
  并行或长流程时，再显式调用对应 role card。

---

## 7. 全局硬规则

1. 只使用当前 `.agents/skills/` 与 `.agents/agents/`；不读取、不恢复 `.agents_disabled_2026-06-24/`。
2. 不为旧入口、旧参数、旧目录、旧 wrapper 顺序、旧 result layout 做兼容层。
3. daily run 不强制 `verified_results.jsonl` / `claims/` / 完整 audit；formal / claim 需要时由工具生成。
4. 训练产物固定在 `algorithms/<method>/output/`。
5. 结果摘要固定在 `algorithms/<method>/result/<run_id>/`。
6. 环境验证记录按需写入 `analysis/env_validation/result/<env_id>/`。
7. 每个正式 run 至少保留 `RUN_NOTE.md` 和 `metrics.json`。
8. 本地只跑 15 分钟以内 sanity / pipeline smoke；凡是要看学习趋势、reward shaping 是否有效或算法是否 work 的训练走远程 GPU。
9. 单 seed 只形成观察，不形成"有效 / 无效"最终判断；3 seed 起。
10. 改环境 reward / termination / success / observation 后先 random rollout 20 episodes；只改 reward 数值即可直接上远程，改动观测/动作空间/wrapper/config/train.py 时再补一次可选 pipeline smoke。不要用 1k/5k 步短训曲线判断可训练性。
11. 不为让训练看起来成功而反推 success 阈值、evaluator、wrapper 顺序或环境真值。
12. 远程只运行 Git/Gitee 已提交并同步的代码；禁止在远程直接改代码。
13. 发现旧文档、旧模板、旧字段仍被引用时，优先迁移或删除引用，不做兼容。

DRL gate 检查项（训练 / 评估工具必须记录）：

14. VecNormalize：训练是否开启、评估是否加载同一统计、`vec_normalize.pkl↔best_model.zip`、
    `vec_normalize_final.pkl↔final_model.zip` 是否对应。
15. success 只能来自环境 `info` 明确字段，评估必须记录 success 来源，不从 reward 反推。
16. reward 分项：训练 / 评估应记录各 reward 分项（环境已在 `info["reward_terms"]` 暴露），
    便于 reward shaping 时定位是哪一项主导，而不是只看总 reward。
17. 多 seed：记录 seed 列表、编排方式、每 seed 目录；聚合用 `aggregate_seeds.py` 产出
    `seeds_summary.json`（mean±std，纳入所有 seed，不 cherry-pick best seed）。

---

## 8. 工程辅助纪律

这些不是独立 skill，但在相关任务中必须遵守：

- **配置维护**：改 `gym_ocean/config/` 时配置键与 `_core/` dataclass / loader 同步；删除不用的旧键，
  不做兼容别名；改后跑配置加载测试和目标 scenario sanity。
- **测试守护**：有功能改动就补对应测试；先跑最相关测试再按风险扩大；改 reward / termination / observation
  不能只跑单元测试，还要 random rollout（改到观测/动作空间/wrapper/config/train.py 时再补可选 pipeline smoke）；
  学习趋势用远程 pilot / full run 判断。
- **可视化调试**：可视化只读物理状态、不改训练环境；图表用于解释结果，不替代 metrics。

---

## 9. 从旧版迁移

- 旧的 11 模块名（`env-iteration` / `experiment-runner` / `result-recorder` / `failure-doctor` /
  `yaml-config-maintainer` / `test-guardian` / `visualization-debugger`）不再作为 skill 名：
  环境改动并入 `env-validation-loop`，实验执行由主循环 + `train.py` 承载，结果记录由工具自动产出，
  失败诊断为 `failure-diagnosis`，配置 / 测试 / 可视化并入第 8 节工程辅助纪律。
- 旧的 daily 重审计（每 run 强制 contract / registry / claim）取消；改为 daily / formal / claim 分档。
- layout / metrics / evaluation evidence 的**唯一格式来源是 `train.py` / `evaluate.py`**；
  skill 与本文档不再重复定义字段。

## 10. 当前结论

Gym-Ocean 采用**分层治理**，而不是砍 skill 或休眠 agent：

- **工具产出证据**：`train.py` / `evaluate.py` / `validate_env.py` / `aggregate_seeds.py` /
  `remote_experiment.py` 是唯一真相源。
- **21 个 skill 全部保留**，按 `tier`（daily / formal / claim / subcheck / reference）分层；
  owner_agent 与工具产物写在正文 `## 治理元数据`，frontmatter 仍只保留 `name` /
  `description`。日常主循环只需 daily 7 个。
- **6 个 agent 作 role card**：显式调用、不自治、不自行串联。
- 三个主目标（baseline、reward shaping、算法比较）落在 daily / formal 两档；claim 档只在写论文时
  启用，且由工具生成，不让人补账。
