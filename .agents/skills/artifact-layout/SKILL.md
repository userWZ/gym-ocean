---
name: artifact-layout
description: >-
  Gym-Ocean 环境验证与 DRL 训练的产物布局、证据分档、五档 verifier gate、追溯链与阶段流转的
  唯一 schema owner。用于初始化或核对 run 目录、index、config 快照、metrics、evaluations、
  audit/claim gate,以及跨 skill 阶段交接与 WRITE_SET。被其他所有 skill 引用。
---
# Gym-Ocean Artifact Layout

## 治理元数据

```yaml
tier: reference
status: active
scope: 所有环境验证、训练、监控、证据 skill 的产物 schema 与 gate 依据
tool_generated_artifacts:
  - "run layout / config 快照 / metrics / evaluations : algorithms/baseline/drl/train.py + evaluate.py"
  - "seeds_summary.json : algorithms/baseline/drl/aggregate_seeds.py"
  - "layout gate : scripts/verify_research_artifacts.py"
```

## 目标

让所有环境验证、训练 run、远程队列、automation、audit 和 claim 使用同一套产物 contract、同一条
追溯链和同一个 verifier gate。本 skill 是 schema 与 verifier 的 owner,不亲自跑训练。

## 核心原则:工具是真相源,tier 定 gate 不定写入

- 主生成器是工具:`train.py` / `evaluate.py` 在运行时**无条件写全套 daily+formal 产物**
  (`RUN_CONTEXT.json`、`config/`、`metrics.json`、`TRAINING_CONTRACT.md`、`queue_*`、`reports/` 等)。
- **tier 决定 verifier 强制校验哪些文件,不决定工具写哪些文件。** daily run 不因为磁盘上存在
  `TRAINING_CONTRACT.md` 就升级,也不因为缺 `claims/` 就被 block。
- `audit/`、`claims/`、`verified_results.jsonl` 只在 claim 档由 claim 工具生成,daily/formal 不写。
- skill 与文档不重复定义字段;字段以 `assets/templates/` 和 `references/artifact-layout.md` 为准。

## 严格产物规范:证据三档 × 产物 × gate

`train.py` 按 `--timesteps` 自动给 `RUN_CONTEXT.mode` 打标签(`daily_smoke` ≤1万 / `pilot` ≤10万 /
`formal_candidate` 更长),并**无条件写全套 pilot 级文件**。`RUN_CONTEXT.mode`(工具按预算打的标签)
与 verifier `--mode`(人选的校验档)是两件事,不同名也不同值:

| 档 | 触发 | RUN_CONTEXT.mode | verifier gate | 校验要点 |
| --- | --- | --- | --- | --- |
| (极简探索,可选) | 不经 train.py 的裸 smoke | `exploratory_quickrun`(手写) | `--mode quickrun` | 只查 `RUN_CONTEXT.json`+`index.json`;禁止 verified_results/claims/automation |
| **daily** | 本地 sanity、reward 迭代、单次调参 | `daily_smoke` / `pilot` | `--mode pilot` | train.py 写单 run 证据(不含 queue/automation);`results_summary.json` 为 running 占位、env verdict 占位只 WARN |
| **formal** | 3 seed、远程长训、算法比较 | `formal_candidate` | `--mode confirmation` | `results_summary.json` status=evaluated + 非空 `evaluations/` + 真实 env verdict/id + `seeds_summary.json` 且 `n_seeds>=3` |
| **claim** | 写论文 / 对外报数字 | `formal_candidate` | `--mode claim` | formal 全套 + `audit/EXPERIMENT_AUDIT.json` + 非空 `verified_results.jsonl` + `claims/CLAIMS_FROM_RESULTS.md` |
| (监控) | heartbeat / cron 只读 | 任意 | `--mode automation` | `reports/AUTOMATION_STATE.json` schema 齐 + `consecutive_failures < 3` |

- **daily run 用 `--mode pilot` 校验,不是 quickrun**:train.py 写了全套文件且 mode 为 `daily_smoke`/`pilot`,
  跑 quickrun gate 会因 `mode != exploratory_quickrun` 直接 FAIL。
- `--mode quickrun` 只给不经 train.py 的手动极简 run;正常都走 train.py,即 pilot 档起步。

## 有迹可循的追溯链(每个 run 必须闭合)

```text
run_id
 └─ index.json                         一切产物入口
     ├─ RUN_CONTEXT.json               scenario/algo/seed/commit/vec_normalize_gate/success_contract
     ├─ ENV_DEPENDENCIES.json ────────► env_validation_id + config_hash + validation_verdict
     │        └────► analysis/env_validation/result/<env_validation_id>/index.json  (环境侧闭环)
     ├─ config/                        algorithm.yaml + resolved_env.yaml + cli_overrides.yaml + sha256
     ├─ commands.sh                    真实执行命令
     ├─ metrics/results_summary.json   聚合指标(+ seeds_summary.json 多 seed)
     └─ evaluations/ + episodes.tsv    每 episode + success_source           (训练侧闭环)
```

- 训练 run 通过 `ENV_DEPENDENCIES.env_validation_id` 引用环境验证;`env_validation_id` 变化 →
  旧 run non-comparable。环境改动必须**重新生成** id,不覆盖。
- 大产物(`model.zip`、checkpoint、TensorBoard、视频、长轨迹)只写 `algorithms/<method>/output/`,
  在 result 目录仅记录 pointer。

## 阶段流转(产物交接,不靠聊天记忆)

```text
env-validation       → env_validation_id + verdict + rollout_checks/
  → training-setup   → 冻结 TRAINING_CONTRACT + config/ + 写 ENV_DEPENDENCIES.verdict
  → experiment-execution → 跑训练/pilot,train.py 产 RUN_CONTEXT/metrics/config(不写 queue/automation)
  → training-monitor → 只读读 log/metrics,追加 reports/TRAINING_MONITOR.md
  → experiment-evidence → 读 evaluations/+seeds_summary,产 audit/+verified_results+claims/
```

每个阶段只读上游产物、只写自己那层,用 verifier mode 卡 gate。详细 phase 谓词见
`references/integration-map.md`。

## Bundled Resources

- `references/artifact-layout.md`:目录树、五档 verifier mode、默认禁止产物、跨 worktree 同步。
- `references/experiment-config-contract.md`:环境 preset vs 算法 config 边界、run 级 `config/` 快照、
  `compose_config()` resolved env 规则。
- `references/write-set-policy.md`:Plan / Dry Run / Execute、WRITE_SET、角色分离、违规码。
- `references/integration-map.md`:跨 skill phase transition 谓词与 gate(只描述交接,不拥有 schema)。
- `scripts/verify_research_artifacts.py`:五档 gate(quickrun/pilot/confirmation/claim/automation)。
- `scripts/check_immutable_hashes.py`:检查 `TRAINING_CONTRACT.md` 冻结文件 hash。
- `scripts/extract_metrics.py`:从日志稳定抽取 metric JSON。
- `assets/templates/`:全部 run 文件 schema 参考。

## 常用命令

```bash
python .agents/skills/artifact-layout/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun|pilot|confirmation|claim|automation

python .agents/skills/artifact-layout/scripts/check_immutable_hashes.py \
  --contract algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md --root .
```

`status == "FAIL"` 时退出码为 1,可直接卡断 shell pipeline。

## 硬规则

- daily/formal run 的 layout 由工具生成,不需要事前审批;本 skill 只做 schema 核对与 gate。
- 仅当 claim 档需要工具未覆盖的证据文件时,才按 schema 手工补齐,并说明来源。
- 环境 preset 只能来自 `gym_ocean/config/<task>/{default,trainability,robustness,benchmarks}.yaml`;
  算法超参只能来自 `algorithms/<method>/drl/configs/` 或 CLI 覆盖。
- 大模型、checkpoint、完整 TensorBoard、视频、长轨迹默认只记录 pointer。
- 非标准旧目录先 backfill 或降级为 exploratory;不在旧 layout 上继续创建 audit/registry/claim。
- Registry 字段规则属于 `experiment-evidence`;不在本 skill 重复定义。
