---
title: Gym-Ocean 训练工作流与 Skills 规范
version: 3.0.0
created: 2026-06-25
updated: 2026-07-03
author: Wang Zihao
status: draft
---

# Gym-Ocean 训练工作流与 Skills 规范

本文是 Gym-Ocean DRL 训练迭代的**唯一流程入口**:先定义谁负责什么(三层模型),再给主循环和
证据三档,最后定义 **8 个 skill** 的职责、tier 与严格产物规范。

当前不再使用 subagent role card(旧 `.agents/agents/` 已移除)。需要隔离上下文、并行或长流程时,
由主 Codex 显式调用通用 subagent,并只传原始 artifact 路径。

当前主线目标(决定取舍):

1. 在简单难度环境上训练出有效 baseline。
2. reward 不好时做 reward shaping。
3. 不同 worktree 训练比较不同算法(PPO / SAC / TD3 / DDPG)。

三件事都落在 **daily / formal** 两档;claim 档只在写论文 / 对外报数字时启用,且由工具生成。

---

## 0. 三层心智模型

| 层 | 是什么 | 谁执行 | 载体 |
| --- | --- | --- | --- |
| ① 工具 | 确定性代码,跑一次产出固定结果,唯一"真相源" | 直接运行 | `train.py`、`evaluate.py`、`validate_env.py`、`aggregate_seeds.py`、`remote_experiment.py` |
| ② 规范 | 目录边界、纪律、证据分档 | 人 + AI 读了遵守 | `AGENTS.md`、`CLAUDE.md`、本文件 |
| ③ Skill | 判断型检查清单(怎么调、怎么验、怎么诊断) | 主 Codex 读了照做 | `.agents/skills/`(8 个) |

核心原则:

- **工具是真相源**:run layout、config 快照、metrics、evaluation evidence、VecNormalize 对齐、
  多 seed 聚合由工具自动生成;skill 和文档不重复定义格式。
- **规范薄**:只保留目录边界、证据分档、DRL gate 检查项和工程纪律。
- **skill 按功能域合并为 8 个**:每个功能一个 skill,子能力用章节区分,细则放 `references/`。
- **没有 agent 层**:不做隐藏自治流程,不自动串联。

---

## 1. 证据三档 × 产物 × gate

`train.py` 按 `--timesteps` 自动给 `RUN_CONTEXT.mode` 打标签(`daily_smoke` ≤1万 / `pilot` ≤10万 /
`formal_candidate` 更长)。`train.py` 只写**单 run 证据**(RUN_CONTEXT / METHOD_CONTEXT /
ENV_DEPENDENCIES / TRAINING_CONTRACT / config 快照 / RUN_NOTE / commands.sh / metrics 占位);
formal 才需要的 evaluated metrics、真实 env verdict、`seeds_summary.json` 分别由 `evaluate.py` /
env-validation / `aggregate_seeds.py` 补齐。人类语义的"证据三档"靠选择不同 verifier `--mode` 卡
gate,与 `RUN_CONTEXT.mode` 不同名:

| 档 | 触发 | RUN_CONTEXT.mode | verifier gate | 由谁产出 |
| --- | --- | --- | --- | --- |
| **daily** | 本地 sanity/smoke、reward 迭代、单次调参 | `daily_smoke` / `pilot` | `--mode pilot` | `train.py` |
| **formal** | 3 seed、远程长训练、算法比较 | `formal_candidate` | `--mode confirmation` | `train.py` + `evaluate.py` + `aggregate_seeds.py` |
| **claim** | 写论文 / 报告 / 对外结论 | `formal_candidate` | `--mode claim` | claim 档工具 |

不经 train.py 的极简裸 smoke 可手写 `mode=exploratory_quickrun`,用 `--mode quickrun` 校验;
heartbeat 只读监控用 `--mode automation`。

**关键澄清**:

- `RUN_CONTEXT.mode` 是工具按预算打的标签,verifier `--mode` 是人选的校验档,两者不同名。
  **daily run 用 `--mode pilot` 校验**——train.py 写了单 run 证据(mode=daily_smoke/pilot),
  跑 quickrun 会因 mode 不符直接 FAIL。
- **tier 决定跑哪个 verifier gate**:daily 用 `--mode pilot`,train 的占位 env verdict 与
  running 占位 metrics 只 WARN;formal 用 `--mode confirmation`,要求 `evaluate.py` 的
  `results_summary`(status=evaluated)+ 非空 `evaluations/` + 真实 env verdict/id +
  `seeds_summary.json` 且 `n_seeds>=3`。daily run 不因存在 `TRAINING_CONTRACT.md` 就自动升级。
- `audit/` / `verified_results.jsonl` / `claims/` 只在 claim 档由工具生成。完整 schema 与追溯链见
  `.agents/skills/artifact-layout/`。

---

## 2. 主循环

```text
[改环境 reward/termination]  gym_ocean/envs/<env>/rewards.py + config
        │
        ▼
[环境验证]  validate_env.py --config <scenario> --episodes 20      ← random rollout(env-validation)
        │   只改 reward 数值 → 跳过本地 smoke,直接远程
        ▼
[(可选)本地 pipeline smoke]  train.py --scenario <s> --algo ppo --timesteps 1000 --n-envs 1
        │   仅当改了观测/动作空间/wrapper/config/train.py 时(env-validation C 层)
        ▼
[远程 pilot / 训练]  remote_experiment.py submit <host> ...        ← experiment-execution
        │
        ▼
[看曲线]  tensorboard / metrics                                    ← training-monitor,重点看 reward 分项
        │  可学 / 分项合理?── 否 ──▶ 回到"改环境 reward"(reward shaping 内循环,见 auv-reward-shaping)
        │ 是
        ▼
[正式训练 3 seeds] → [评估 evaluate.py] → [aggregate_seeds.py → seeds_summary.json]  ← formal 档
        │  baseline 有效(mean±std)?── 否 ──▶ 回到 reward / 调参
        │ 是
        ▼
[换算法比较]  worktree + td3.yaml/ddpg.yaml,同一 scenario / eval 协议 / seed 集
```

- **内循环(目标 ②)**:改 reward → random rollout →(只改 reward 数值直接)远程 pilot 看分项 → 再改。
- **拿 baseline(目标 ①)**:内循环收敛 → 3 seed 正式训练 + 评估 + 聚合。
- **算法比较(目标 ③)**:同一评估口径与 seed 集,各算法 `aggregate_seeds.py`,比 mean±std,不比 best seed。

---

## 3. 八个 Skill(按功能域)

| Skill | tier | 功能域 | 吸收的原 skill |
| --- | --- | --- | --- |
| `env-validation` | daily | 环境构建与验证 | env-architect + env-validation-loop + env-trainability-gate |
| `training-setup` | daily | 训练配置与 preflight | stable-baselines3-specialist + drl-experiment-bridge + training-contract |
| `experiment-execution` | daily | 执行与远程编排 | remote-experiment-runner + training-pilot-search + training-queue + experiment-automation-manager |
| `training-monitor` | daily | 监控与诊断 | training-monitor + runtime-watchdog + training-quality-monitor + failure-diagnosis + rl-eval-auditor |
| `experiment-evidence` | formal→claim | 确认 / 审计 / 证据 / claim | training-confirmation + training-audit + verified-result-registry + training-result-to-claim |
| `artifact-layout` | reference | 产物治理 / verifier / 阶段路由 | artifact-layout-manager + training-research-loop 路由 |
| `auv-task-domain` | daily-ref | AUV 任务与车辆领域知识 | 新增(领域专用) |
| `auv-reward-shaping` | daily | AUV reward 塑形直觉 | 新增(领域专用) |

日常主循环只需 4 个 daily(env-validation / training-setup / experiment-execution / training-monitor)
+ 2 个 AUV;`artifact-layout` 被它们引用;`experiment-evidence` 只在 3 seed 正式比较 / 写论文时启用。

---

## 4. 日常必用 skill(细则见各 SKILL.md)

- **`env-validation`**:改 `gym_ocean/envs/` reward/termination/success/observation/wrapper 后必用。
  三层:代码/API 结构 → 语义审计 → 工程可运行性 gate(random rollout + 可选 pipeline smoke)。
  verdict 机器值 `validated / validated_with_warnings / exploratory_only / failed` 写入
  `ENV_DEPENDENCIES.json`(verify script 契约,不可改)。领域正确性交叉参考 `auv-task-domain`。
- **`training-setup`**:SB3 超参、VecNormalize train/eval 一致性、seed、action noise;训练前 preflight
  (scenario 可加载、config 来源、SANITY_FIRST);formal 档冻结 `TRAINING_CONTRACT.md`。
- **`experiment-execution`**:远程节点选择(5090/ouc-server/2080ti)、Git-only 同步、worktree 映射、
  submit/status/tail;pilot 搜索、多 job 队列、只读 heartbeat 监控(formal 子能力)。
- **`training-monitor`**:只读监控 `CONTINUE/WAIT/STOP/INSPECT/COMPLETED/BLOCKED`;合并运行时健康、
  训练质量、评估一致性(reward 高但 success=0)和五类失败诊断。

---

## 5. AUV 专用 skill

- **`auv-task-domain`**:10 个任务(path_following / terrain_following / docking / hover /
  depth_tracking / target_tracking / trajectory_tracking / tidal_nav / waypoint_nav /
  data_collection)的目标、观测物理量、成功语义;4 种车辆(bluerov2 / ntnu / remus100 / tt_auv)的
  动力学特性;海流与地形对导航的影响;领域 sanity 与安全约束(碰撞、边界、深度、能耗)。
- **`auv-reward-shaping`**:reward shaping 领域直觉——跟踪误差 vs 能耗 vs 安全距离权衡、势能塑形、
  终端奖励不压垮 shaping、海流利用。直接服务主线目标 ②。

---

## 6. formal / claim skill

- **`experiment-evidence`**(formal→claim,日常主线不加载):A. Confirmation(多 seed、decisive ablation、
  不报 best seed);B. Audit;C. Verified Result Registry;D. Result to Claim。产物
  `audit/` / `verified_results.jsonl` / `claims/` 只在 claim 档由工具生成,不手工补账。

---

## 7. 全局硬规则

1. 只使用当前 `.agents/skills/`(8 个);不恢复旧 21 skill 或 6 agent role card。
2. 不为旧入口、旧参数、旧目录、旧 wrapper 顺序、旧 result layout 做兼容层。
3. daily run 不强制 `verified_results.jsonl` / `claims/` / 完整 audit;formal / claim 需要时由工具生成。
4. 训练产物固定在 `algorithms/<method>/output/`;结果摘要固定在 `algorithms/<method>/result/<run_id>/`。
5. 环境验证记录按需写入 `analysis/env_validation/result/<env_validation_id>/`。
6. 每个正式 run 至少保留 `RUN_NOTE.md` 和 `metrics.json`。
7. 本地只跑 15 分钟以内 sanity / pipeline smoke;看学习趋势的训练走远程 GPU。
8. 单 seed 只形成观察,不下"有效/无效"结论;3 seed 起。
9. 改环境 reward/termination/success/observation 后先 random rollout 20 episodes;只改 reward 数值直接上
   远程,改动观测/动作空间/wrapper/config/train.py 时再补一次可选 pipeline smoke。不用 1k/5k 步短训判可训练性。
10. 不为让训练看起来成功而反推 success 阈值、evaluator、wrapper 顺序或环境真值。
11. 远程只运行 Git/Gitee 已提交并同步的代码;禁止在远程直接改代码。
12. 发现旧文档、旧模板、旧字段仍被引用时,优先迁移或删除引用,不做兼容。

DRL gate 检查项(训练 / 评估工具必须记录):

13. VecNormalize:训练是否开启、评估是否加载同一统计、`vec_normalize.pkl↔best_model.zip`、
    `vec_normalize_final.pkl↔final_model.zip` 是否对应。
14. success 只能来自环境 `info` 明确字段,评估必须记录 success 来源,不从 reward 反推。
15. reward 分项:训练 / 评估记录各 reward 分项(环境已在 `info["reward_terms"]` 暴露),便于 reward
    shaping 定位主导项。
16. 多 seed:记录 seed 列表、编排方式、每 seed 目录;聚合用 `aggregate_seeds.py` 产出 `seeds_summary.json`
    (mean±std,纳入所有 seed,不 cherry-pick best seed)。

---

## 8. 严格产物规范(有迹可循)

产物 schema、五档 verifier gate、追溯链和阶段流转由 `.agents/skills/artifact-layout/` 拥有。要点:

追溯链(每个 run 必须闭合):

```text
run_id → index.json → {
  RUN_CONTEXT.json (scenario/algo/seed/commit/vec_normalize_gate/success_contract),
  ENV_DEPENDENCIES.json (env_validation_id + config_hash + validation_verdict)
      → analysis/env_validation/result/<env_validation_id>/index.json,
  config/ (algorithm + resolved_env + cli_overrides + sha256),
  commands.sh, metrics/results_summary.json, evaluations/ + episodes.tsv (success_source)
}
```

阶段流转(产物交接,不靠聊天记忆):

```text
env-validation → training-setup → experiment-execution → training-monitor → experiment-evidence
   (verdict)       (contract)        (RUN_CONTEXT/metrics)   (TRAINING_MONITOR)   (audit/claims)
```

每阶段只读上游产物、只写自己那层,用 `verify_research_artifacts.py --mode` 卡 gate。

---

## 9. 工程辅助纪律

- **配置维护**:改 `gym_ocean/config/` 时配置键与 `_core/` dataclass / loader 同步;删旧键不做兼容别名;
  改后跑配置加载测试和目标 scenario sanity。
- **测试守护**:有功能改动就补对应测试;改 reward/termination/observation 不能只跑单元测试,还要
  random rollout(改到观测/动作/wrapper/config/train.py 时补可选 pipeline smoke)。
- **可视化调试**:可视化只读物理状态、不改训练环境;图表解释结果,不替代 metrics。

---

## 10. 从旧版迁移

- **21 skill → 8 skill**:按功能域合并(见 §3 吸收表),子能力用章节区分,高价值 checklist 下沉到各
  skill 的 `references/`(SB3、评估一致性、failure taxonomy、audit/claim/registry verdict、layout/config
  contract)。
- **6 agent role card → 0**:主线是单人在环迭代,不再用专用 role card;需要隔离时用通用 subagent。
- **新增 2 个 AUV 领域 skill**:`auv-task-domain` + `auv-reward-shaping`,承载此前散落的领域知识。
- layout / metrics / evaluation evidence 的唯一格式来源是 `train.py` / `evaluate.py`;skill 与本文档不
  重复定义字段。
