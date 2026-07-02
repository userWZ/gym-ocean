---
title: Verifier 扩展、Quickrun 通道与 Shared References 抽取
version: 1.2.0
created: 2026-05-13
updated: 2026-07-02
author: Wang Zihao
status: deprecated
---

# 2026-05-13：Verifier 扩展、Quickrun 通道与 Shared References 抽取

> **历史记录，不是当前规范。** 本文记录 2026-05-13 当时的 `.agents/` 方案和旧 guide
> 名称。当前唯一有效口径见 `AGENTS.md`、`CURRENT_FOCUS.md`、
> `documents/guides/10_experiment_execution_standard.md`、
> `documents/guides/11_training_skills_standard.md`、
> `documents/guides/12_experiment_configuration_standard.md` 和当前 `.agents/skills/` /
> `.agents/agents/`。不要按本文中的 `.agents/` 路径或旧 guide 名称执行。

> 2026-05-14 增量:Codex 在本设计基础上做了一波接力,把字段级追溯从"字段必须存在"
> 升级为"verifier 真的去 JSONPath resolve 并 value match",并把 canonical source 指针
> 与 5 档 mode 提示扫荡到 AGENTS.md / CURRENT_FOCUS.md / 9 个 SKILL / 4 个 guide /
> 2 个 template。详见 §3.3。

## 1. 背景

设计复盘期间，对照 ARIS 参考项目 (`wanshuiyin/Auto-claude-code-research-in-sleep`)
做了一轮自评 + Codex 反向评价。两轮分析共同指向三件事：

1. **规则在 markdown 里，但 verifier 太少**：文档承诺的字段（如
   `source_json_path` / `env_validation_id`）在 `verify_research_artifacts.py` 中
   不强制，等于 spec 与 truth 漂移。
2. **完整 contract 门槛过重**：最小训练 run 要 ~14 个文件齐才能跑，导致"先跑个 PPO
   看曲线"会被劝退或私下绕过规则。
3. **AGENTS.md / guides / SKILL.md 三处重复同一份 artifact layout 与 verdict 词表**：
   长期会漂移，没人知道哪份是真值。

本次改动落地三件事，并修复 verifier 内部矛盾（`pilot` mode 误要求
`verified_results.jsonl` 与 `AUTOMATION_STATE.json`）。

## 2. 改动清单

### 2.1 重写 `verify_research_artifacts.py`

文件：`.agents/skills/training-research-loop/scripts/verify_research_artifacts.py`

变化：

- **新增两档 mode**：`quickrun`、`automation`，加上原有 `pilot/confirmation/claim`，
  共五档：

  | Mode | 最低门槛 |
  | --- | --- |
  | `quickrun` | `RUN_CONTEXT.json` + `index.json`，且 `RUN_CONTEXT.json.mode == "exploratory_quickrun"`；禁止非空 `verified_results.jsonl` / `claims/` / `AUTOMATION_STATE.json` |
  | `pilot` | `RUN_CONTEXT` + `METHOD_CONTEXT` + `ENV_DEPENDENCIES` + `TRAINING_CONTRACT.md` + `EXPERIMENT_PLAN.md` + queue + metrics + `reports/TRAINING_MONITOR.md` + `index.json` |
  | `confirmation` | 上面 + 非占位 metrics + `evaluations/` 非空(audit 在 2026-05-14 由 Codex 挪到 claim 档) |
  | `claim` | 上面 + `audit/EXPERIMENT_AUDIT.json` + 非空 `verified_results.jsonl`(每条带 `source_json_path` + `env_validation_id`,且 JSONPath 可解析并 value 匹配)+ `claims/CLAIMS_FROM_RESULTS.md` + audit verdict 非 FAIL/BLOCKED |
  | `automation` | `RUN_CONTEXT` + `reports/AUTOMATION_STATE.json` + `reports/TRAINING_MONITOR.md` + `index.json`，且 `consecutive_failures < 3` |

- **`VERIFIED_REQUIRED_KEYS` 扩充**：从 7 个加到 9 个，新增 `source_json_path`
  与 `env_validation_id`，这两个字段在 11/SKILL 文档示例里早就出现，但之前 verifier
  不卡。现在 `--mode claim` 任一记录缺这两个字段直接 FAIL。
- **`VERIFIED_RECOMMENDED_KEYS` 新增**：`seed / algo / scenario / direction / verified_at`
  缺失给 WARN 不给 FAIL，照顾灵活性。
- **修复 pilot 内部矛盾**：原 `BASE_REQUIRED` 把 `verified_results.jsonl` 与
  `reports/AUTOMATION_STATE.json` 列为所有 mode 必需，但 pilot 阶段按设计不该有
  registry 和 automation。重构为 `MODE_REQUIREMENTS` per-mode 声明。
- **新增 `consecutive_failures >= 3` 自动 FAIL**：automation mode 直接卡死"静默重试"。
- **新增 quickrun 边界检查**：quickrun run 出现非空 `verified_results.jsonl` 直接 FAIL，
  出现 `claims/` 或 `AUTOMATION_STATE.json` 也直接 FAIL。

测试：8 个手工测试全部按预期通过/失败（详见 commit 中的测试 transcript）。

### 2.2 新增 `.agents/skills/_shared/`

抽出 4 份 canonical reference 作为 single source of truth：

| 文件 | 内容 |
| --- | --- |
| `_shared/artifact-layout.md` | 两条目录树 + 五档 mode + `verified_results.jsonl` 字段 contract + `AUTOMATION_STATE.json` 字段 contract + 默认禁止产物 + 跨 worktree 同步规则 |
| `_shared/verdicts.md` | env validation / monitor / audit / claim / verifier status 五类 verdict 词表 + 不允许混用 + 跨 env_validation_id 比较规则 |
| `_shared/failure-taxonomy.md` | 五类失败（runtime / training / environment_definition / rl_evaluation / claim_integrity）定义、边界、记录格式、verifier 自动卡死表 |
| `_shared/write-set-policy.md` | Plan/Dry/Execute 三档 + Level 1-3 权限 + 默认禁止产物 + 角色分离 + 主 Codex Engineering 流程 + automation 硬边界 + 错误返回码 (`ENGINEERING_HANDOFF`/`WRITE_SET_VIOLATION`/`ARTIFACT_LAYOUT_VIOLATION`/`EXPLORATORY_PROMOTION_REQUIRED`) |
| `_shared/README.md` | 使用说明 + 更新规则 |

后续修改 SKILL.md 或 guides 时，inline 章节保留作为快速预览，但顶部加
`> Canonical source: .agents/skills/_shared/xxx.md` 指针，真值以 shared reference 为准。

### 2.3 `.agents/subagents/` 标 legacy

文件：`.agents/subagents/README.md`（新增）

- 顶部 `status: legacy`
- 显式声明：默认流程不调用，只有用户在对话中说"独立审计 / 隔离审计 / fresh review /
  并行代理 / parallel review / subagent / sub-agent"任一关键词时才启用。
- 启用时把角色卡当 prompt 注入到 Cursor `Task(subagent_type=generalPurpose, readonly=true)`
  或对应平台的 spawn_agent 机制。
- 维护策略：不新增、不修 bug、连续 6 个月无触发可整体移除。
- 12 个角色卡 → 对应 skill 映射表。

不删除物理文件——设计尚未稳定，保留已有思考资产。

### 2.4 SKILL / guide 文档修改

- `verified-result-registry/SKILL.md`：
  - 输出章节加必需字段与推荐字段表格
  - 加硬规则"必需字段缺失即 verifier FAIL"
  - 加 quickrun mode 禁止写非空 `verified_results.jsonl` 的规则
- `artifact-layout-manager/SKILL.md`：
  - 顶部加 canonical source 指针
  - 新增 "Quickrun 通道" 章节（最低门槛、允许写、禁止写、promote 步骤）
  - 新增 "Verifier" 章节（5 个 mode 列表 + 退出码语义）
- `training-research-loop/SKILL.md`：
  - 顶部加 canonical source 指针
  - 把 verifier 命令的 mode 从 `claim` 扩为 `quickrun|pilot|confirmation|claim|automation`
  - 在阶段流程前新增 `Phase Q：Exploratory Quickrun（可选）`
- `documents/guides/11_drl_research_agent_architecture.md`：
  - frontmatter version 1.0.0 → 1.1.0
  - 顶部加 canonical sources 指针
  - §4.5 加必需/推荐字段表格 + `source_file + source_json_path` 字段级可追溯说明
  - 新增 §4.5.1 五档 verifier mode 表

## 3. 影响范围

### 3.1 现有 run 是否受影响

- **新 run**：直接按新 verifier 跑，5 档 mode 任意选。
- **已存在的 pilot/confirmation run**：原来误要求 `verified_results.jsonl` 和
  `AUTOMATION_STATE.json` 存在的限制取消，原来通过的现在仍通过；原来因这两个文件
  缺失 FAIL 的现在 PASS。**收紧方向**：claim mode 的 `verified_results.jsonl` 必需字段
  从 7 个加到 9 个，旧 registry 文件若缺 `source_json_path` 或 `env_validation_id`，
  下次跑 `--mode claim` 会 FAIL。需 backfill 字段或显式降级。
- **`.agents/subagents/` 角色卡**：行为不变，只是显式标为 legacy。

### 3.2 旧 verifier 调用方扫荡（本次同会话内完成）

`Grep "verify_research_artifacts" -l` 涉及的所有 SKILL / reference 文件已在本次会话内
一并刷新，加 canonical source 指针并扩展 mode 列表：

```text
.agents/skills/training-research-loop/SKILL.md                                  ✅
.agents/skills/drl-experiment-bridge/SKILL.md                                   ✅
.agents/skills/training-confirmation/SKILL.md                                   ✅
.agents/skills/training-audit/SKILL.md                                          ✅
.agents/skills/training-result-to-claim/SKILL.md                                ✅
.agents/skills/training-research-loop/references/integration-contract.md        ✅
.agents/skills/training-research-loop/references/method-extraction.md           (仅提及 verifier 名字,无 mode 调用,本次未动)
```

这些 SKILL 中原有的 `--mode pilot/confirmation/claim` 调用 100% 向后兼容；
新 mode `quickrun` 和 `automation` 作为可选扩展加入。

主要追加内容：

- **`drl-experiment-bridge`**：明确 bridge 默认 `--mode pilot`；用户只想做 exploratory
  quickrun 时可改 `--mode quickrun`，但此后该 run 禁止写 registry/claims/automation。
- **`training-audit`**：明确 audit 阶段必须用 `confirmation` 或 `claim`，`pilot` 通过
  不等于 audit 通过。
- **`training-confirmation`**：在确认门槛旁追加完整 5 档 mode 提示。
- **`training-result-to-claim`**：明确 claim 阶段必须用 `claim` mode；
  `pilot/confirmation` 通过不代表可以写 claim。
- **`integration-contract.md`**：Cross-skill phase transition 表增加 `Verifier mode` 列，
  新增 `Planning -> quickrun` 和 `Quickrun -> pilot promotion` 两行；Verifiers 章节
  改写为完整 5 档 cheat sheet（每档列出最低门槛 + 关键禁止条件 + 与上一档的差异）。

### 3.3 Codex 接力扫荡(2026-05-14)

本次 round-2 收尾之后,Codex 在同一份草稿上做了一波幅度更大的接力,分两类:

**A. 实质性 verifier 升级**(`verify_research_artifacts.py`):

1. **真正实现字段级 JSONPath 追溯**。原本(round-1)只检查 `source_json_path` 字段
   是否存在;现在新增 `resolve_json_path` 自实现 mini-JSONPath parser
   (支持 `$.key.k2`、`[idx]`、`[-idx]`、`[?key=='value']`),verifier 真的去:
   - 读 `source_file` 为 JSON;
   - 在该 JSON 上 resolve `source_json_path`;
   - 把 resolve 到的值集合与 record 里的 `value` 字段比对(数值 1e-9 容差,bool 严格相等);
   - 任一步骤失败直接 FAIL,且错误信息打印 `expected=... resolved=[...]` 便于诊断。

   原本"文件级可追溯"承诺正式升级为"字段级可追溯"。这正是 Codex 反向评价里
   要求做但 round-1 没真正落地的事。

2. **`artifact_path` 路径注入防御**。`source_file` 不可为绝对路径或包含 `..`,
   必须落在 `run_dir` 内,否则 FAIL。
3. **`verify_not_quickrun_mode` 残留检测**。pilot/confirmation/claim/automation 任一档
   若 `RUN_CONTEXT.json.mode == "exploratory_quickrun"` 直接 FAIL,防止 promote
   时忘改 mode 字段。
4. **边界微调**:`audit/EXPERIMENT_AUDIT.json` 从 confirmation 档必需挪到 claim 档必需。
   工作流上更自然 —— 完成 multi-seed/full budget 后才进 audit。
   confirmation 档仍要求 evaluations/ 非空给 episode evidence。

**B. 把 canonical source 指针 + 5 档 mode 一致传播到剩下的文件**(我 round-2 没扫到的):

```text
AGENTS.md                                              §7 实验目录结构强制
CURRENT_FOCUS.md                                       §1 + §3 加 layout-before-automation
documents/guides/09_remote_gpu_experiment_agent.md     新增 Automation 监控章节
documents/guides/10_training_research_skillpack.md     更新完整 result layout 树
documents/guides/12_codex_autonomous_experiment_guide.md
  新增 §0.6 Codex Automation 监控模型 + §2.9 单独监控 Automation 模板
documents/guides/13_skill_subagent_flow.md             流程图加 Automation 节点
.agents/skills/env-validation-loop/SKILL.md            目录树补全 + index.json 强制
.agents/skills/remote-experiment-runner/SKILL.md       第 7-9 步细化 + automation 路由
.agents/skills/runtime-watchdog/SKILL.md               automation 字段更新 + 失明守护
.agents/skills/training-monitor/SKILL.md               新增 Automation 模式 + BLOCKED 结束条件
.agents/skills/training-pilot-search/SKILL.md          layout 检查提前 + queue_state 强制
.agents/skills/training-queue/SKILL.md                 queue_state 强制 + automation 路由
.agents/skills/training-quality-monitor/SKILL.md       automation 模式 + 不修改硬规则
.agents/skills/training-research-loop/templates/TRAINING_CONTRACT.md
  修 `<algo>` → `<method>` + 补完整 Required layout
.agents/skills/training-research-loop/templates/queue_manifest.yaml
  expected_output 路径对齐新 layout + metric_key 从 mean_reward → success_rate
```

合计 14 个文件,全部按 `_shared/` canonical source 风格统一,无破坏性改动。

**回归测试**(2026-05-14):

| Mode | 真实 JSONPath | value 匹配 | quickrun 残留 | 结果 |
| --- | --- | --- | --- | --- |
| quickrun | n/a | n/a | n/a | PASS |
| pilot | n/a | n/a | n/a | PASS |
| confirmation | n/a | n/a | n/a | PASS |
| claim | `$.jobs[?algo=='sac'].mean_reward` → 890.48 | match | n/a | PASS/WARN |
| claim | 同上 | mismatch (999.99 vs 890.48) | n/a | **FAIL** 含可读诊断 |
| pilot | n/a | n/a | mode=exploratory_quickrun | **FAIL** 含 promote 指引 |

## 4. 没做但应该做的事

按优先级排：

1. **Cross-run query 能力**：当前 `verified_results.jsonl` 是单 run 内的，跨 run / 跨 algo /
   跨 env_validation_id 比较仍要手工 grep。下一步加 `result-registry-query` skill 或
   `query_verified_results.py` 脚本，支持 `group_by: (env_validation_id, scenario, algo)`
   与 `compare: env_A vs env_B (same algo, same scenario)` 两种聚合。等真正有 ≥4 个 run
   之后再做。
2. **JSONPath 子集扩展**:当前 verifier 自实现的 mini-parser 只覆盖
   `$`、`.key`、`[idx]`、`[?k=='v']`,不支持 wildcard 和 deep search。后续若 result
   structure 变复杂(例如多 metric 嵌套 stage),再决定是引入 `jsonpath-ng` 依赖还是
   把 source 数据预扁平化。优先后者。
3. **`tests/` 与 `analysis/env_validation/result/` 的边界写清楚**：哪些 trainability_smoke
   输出算 pytest 用例，哪些算 evidence？等下次环境验证 run 实际产出时补一份说明。
4. **真实 run 验证**:当前只在临时目录上做了 schema 测试,等下一次真实 DRL run
   完成后,跑一遍 `--mode pilot` → `--mode confirmation` → `--mode claim` 全链路,
   把发现的 false-positive/false-negative 喂回 verifier。

(原 §4.2 "4 个 SKILL verifier 命令统一加 mode 列表"已由 Codex 在 §3.3 中完成;
原 §4.4 "AGENTS.md §7 短化"被 Codex 反向加强 —— §7 补全了原本缺失的环境验证目录
与训练 run 完整文件列表硬规则,而不是收缩。这个方向调整是对的:AGENTS.md 作为
长期协作规范,稳定项应该硬列;只有真正会重复的细节才下沉到 `_shared/`。)

## 5. 验证命令

```bash
# Verifier 自测（建表临时目录跑 5 个 mode + 失败路径）
# 见 commit 中的 shell transcript，本文不重复粘贴。

# Quickrun 通道最小可行示例
mkdir -p /tmp/qr_demo
cat > /tmp/qr_demo/RUN_CONTEXT.json <<'EOF'
{"run_id":"qr_demo","mode":"exploratory_quickrun","method_family":"baseline"}
EOF
echo '{"run_id":"qr_demo"}' > /tmp/qr_demo/index.json
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir /tmp/qr_demo --mode quickrun
# expected: status PASS, exit code 0

# Claim 字段强制示例
python .agents/skills/training-research-loop/scripts/verify_research_artifacts.py \
  --run-dir <existing_claim_run> --mode claim
# expected: 若 verified_results 缺 source_json_path 或 env_validation_id，
# status FAIL，退出码 1
```

## 6. 设计来源与对照

- ARIS (`Auto-claude-code-research-in-sleep`) 的 `assurance-contract.md` 与
  `verify_paper_audits.sh`：本次 verifier 五档 mode 的灵感来源；ARIS 用 6-state
  PASS/WARN/FAIL/BLOCKED/ERROR/NOT_APPLICABLE，Gym-Ocean 暂用 3-state PASS/WARN/FAIL，
  够 DRL 工程场景。
- ARIS 的 `shared-references/` 目录：本次 `.agents/skills/_shared/` 直接对标，
  作为 single source of truth 防止文档漂移。
- Codex 反向评价中的具体指正：`source_json_path` 字段缺位本次落地强制；
  `.agents/subagents/` 保留+标 legacy 而非删除的稳健姿态被采纳。
- 我自评中提到的"pilot 模式 verifier 内部矛盾"由 Codex 提议 quickrun 通道时间接暴露，
  本次一并修复。

## 7. 一句话总结

把"睡觉时守护研究"从 markdown 规则进一步落到 5 档 verifier、4 份 shared reference 和
1 个 quickrun 通道；该卡的卡死（claim 字段、automation 失败），该放的放松（pilot 不再
被误要求 registry），该明确的明确（subagent 是 legacy 不是默认）。
