---
name: artifact-layout-manager
description: >-
  管理 Gym-Ocean 环境验证和 DRL 训练 result layout。用于初始化或检查 run 目录、
  index.json、RUN_CONTEXT、METHOD_CONTEXT、ENV_DEPENDENCIES、metrics summary、
  config snapshots、commands.sh、reports、automation state、audit、claims、
  verified_results registry 和 WRITE_SET；提供 artifact verifier scripts 与 layout templates。
---
# Gym-Ocean Artifact Layout Manager

## 治理元数据

```yaml
tier: reference
status: active
owner_agent: research-orchestrator
tool_generated_artifacts:
  - "run layout (train.py/evaluate.py 为主生成器) : algorithms/baseline/drl/*.py"
  - "layout 校验 : verify_research_artifacts.py"
```


## 目标

让所有环境验证、训练 run、远程队列、automation、audit 和 claim 使用同一套 artifact
contract。

主生成器是工具，不是本 skill：`algorithms/baseline/drl/train.py` 与 `evaluate.py` 在运行时
自动生成 run layout、config 快照、metrics、evaluation evidence（daily/formal 档）。本 skill 的
职责是把 `assets/templates/` 当作 **schema 参考**、把 `scripts/verify_research_artifacts.py`
当作 **verifier gate**，而不是要求人手工复制模板或手工 backfill 每个 run。仅 claim 档需要工具
未覆盖的证据文件时，才按 schema 补齐。

## Bundled Resources

- 读 `references/artifact-layout.md`：需要目录树、五档 verifier mode、默认禁止产物或同步规则时。
- 读 `references/experiment-config-contract.md`：需要环境 preset、算法配置、run 级
  `config/` 快照、CLI 覆盖或 `compose_config()` resolved env 规则时。
- 读 `references/write-set-policy.md`：需要 Plan/Dry Run/Execute、WRITE_SET、角色分离或违规码时。
- 用 `scripts/verify_research_artifacts.py`：需要确定性检查 quickrun、pilot、confirmation、claim 或 automation gate 时。
- 用 `scripts/check_immutable_hashes.py`：需要检查 `TRAINING_CONTRACT.md` 中冻结文件 hash 时。
- 用 `scripts/extract_metrics.py`：需要从日志中稳定抽取 metric JSON 时。
- 复用 `assets/templates/`：初始化标准 run 文件时。

## 工作流

1. 判断目标是环境验证目录还是训练 run 目录。
2. daily/formal run：直接跑 `train.py` / `evaluate.py`，layout、config 快照、metrics、
   evaluation evidence 由工具自动生成，不手工复制模板。
3. 用 `assets/templates/` 与 `references/artifact-layout.md` 作为 schema 参考，核对工具产物
   字段是否齐全（例如 `RUN_CONTEXT.json`、`metrics.json`、`config/` 快照、`evaluations/`）。
4. 运行 `scripts/verify_research_artifacts.py --mode <mode>`，把 PASS/WARN/FAIL 作为后续阶段 gate。
5. 仅当 claim 档需要工具未生成的证据文件时，才按 schema 手工补齐，并说明来源。

## 常用命令

```bash
python .agents/skills/artifact-layout-manager/scripts/verify_research_artifacts.py \
  --run-dir algorithms/<method>/result/<run_id> \
  --mode quickrun|pilot|confirmation|claim|automation

python .agents/skills/artifact-layout-manager/scripts/check_immutable_hashes.py \
  --contract algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md \
  --root .

python .agents/skills/artifact-layout-manager/scripts/extract_metrics.py \
  --log path/to/run.log \
  --metric-name success_rate \
  --metric-regex '^success_rate:\s*([0-9.]+)' \
  --json-out path/to/metric.json
```

## 硬规则

- daily/formal run 的 layout 由工具生成，不需要事前审批；本 skill 只做 schema 核对与 verifier gate。
- 仅当在 claim 档手工补写工具未覆盖的证据文件时，才需要明确写入路径并说明来源。
- 手工写入路径必须精确到 `analysis/env_validation/result/<env_validation_id>/` 或
  `algorithms/<method>/result/<run_id>/` 等具体目录。
- 大模型、checkpoint、完整 TensorBoard、视频、长轨迹和完整大日志默认只记录路径。
- 环境 preset 只能来自 `gym_ocean/config/<task>/{trainability,robustness,benchmarks}/` 或
  `<task>/default.yaml`；算法超参只能来自 `algorithms/<method>/drl/configs/` 或 CLI 覆盖。
- 非标准旧目录先 backfill 或降级为 legacy/exploratory；不要在旧 layout 上继续创建 audit、
  registry、claim 或 automation。
- Registry 字段规则属于 `verified-result-registry`；claim verdict 属于 `training-result-to-claim`。
