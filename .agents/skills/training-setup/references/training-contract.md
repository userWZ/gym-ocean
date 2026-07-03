---
title: Training Contract Freeze (Gym-Ocean)
version: 1.0.0
status: draft
---

# Training Contract 冻结细则(formal 档)

正式比较、多 seed 或提交远程长训练前,用本文件冻结口径,防止 metric hacking、evaluator 漂移和
不可比较结果。产物是 `algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md`(`train.py` 生成骨架)。

## 冻结字段

- **primary metric**:名称、方向(越大/越小越好)、解析规则、最小有意义 delta。
- **secondary metrics**:辅助观察项。
- **immutable files**:evaluator 脚本、metric 计算、success condition、环境配置、env validation evidence。
  列出后用 `check_immutable_hashes.py` 校验 hash。
- **editable tuning surface**:仅允许主 Codex 在批准 `WRITE_SET` 内修改的训练侧参数(算法 YAML 变体、
  CLI 覆盖)。环境 preset 变化属于环境定义变更,必须分开记录并重新验证。
- **命令**:baseline / pilot / confirmation 各自命令,含 seeds、预算、timeout、keep/fail/crash/simplicity policy。
- **rollback**:只能限定在隔离分支或专用 worktree,不得覆盖用户未提交改动。

## immutable hash 检查

```bash
python .agents/skills/artifact-layout/scripts/check_immutable_hashes.py \
  --contract algorithms/<method>/result/<run_id>/TRAINING_CONTRACT.md --root .
```

## 环境 preset vs 算法 config 边界

- 环境 preset 变化 = 环境定义变更 → 重新 env-validation + 新 `env_validation_id`。
- 算法 config 变化 = 训练侧变更 → 记为 tuning candidate。
- 二者必须在 contract 中分开记录;混在一起会使结果 non-comparable。
- 完整 config 边界见 `../../artifact-layout/references/experiment-config-contract.md`。
