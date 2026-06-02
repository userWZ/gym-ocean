---
name: drl-experiment-bridge
description: >-
  把 Gym-Ocean DRL 实验计划转换成可执行 argparse/config/queue/sanity/remote submit。
  用于训练前 preflight、manifest 生成、ENV_DEPENDENCIES 检查、sanity-first 和初始结果确认。
---

# Gym-Ocean DRL Experiment Bridge

> **Canonical sources：** artifact 门槛与五档 verifier mode 见
> `.agents/skills/_shared/artifact-layout.md` §3；WRITE_SET 三档与角色分离见
> `.agents/skills/_shared/write-set-policy.md`。

## 目标

连接 `EXPERIMENT_PLAN.md` 与真实训练命令，避免好计划变成坏 GPU run。

## 工作流

1. 读取 `TRAINING_CONTRACT.md`、`EXPERIMENT_PLAN.md`、`ENV_DEPENDENCIES.json`。
2. 检查 entrypoint：
   - train/evaluate 脚本存在。
   - argparse 参数存在。
   - scenario/config 能加载。
   - seed、output/result、eval episodes 可配置。
3. 检查 artifact contract：
   - expected evaluation JSON/TSV。
   - queue state。
   - run log。
   - episode evidence。
   - `verify_research_artifacts.py --mode pilot` 通过或明确列出缺口。
     Verifier 支持五档 mode (`quickrun|pilot|confirmation|claim|automation`)；正式 bridge
     默认用 `pilot`，若用户只想做 exploratory quickrun（不需要 TRAINING_CONTRACT /
     EXPERIMENT_PLAN / queue），可改用 `--mode quickrun`，但此后该 run 禁止写
     `verified_results.jsonl`、`claims/` 或创建 automation。
4. 生成或检查 `queue_manifest.yaml`。
5. 先提交 sanity run，确认能 train/eval/write result。
6. sanity 通过后才允许批量远程提交。

## 输出

- validated command list。
- `queue_manifest.yaml`。
- sanity run id 和结果。
- preflight warning/failure 列表。

## 硬规则

- `SANITY_FIRST`：任何批量远程训练前必须跑小预算 sanity。
- preflight 不修算法效果，只修执行管线问题。
- 环境未验证时，manifest 必须标记 `exploratory: true`。
- 不允许只凭计划文本提交批量训练；必须有可写 artifact 路径、sanity log 和 verifier 结果。
