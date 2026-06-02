---
title: Baseline 收敛修复 — 观测归一化链路与 stage1 课程入门环境
version: 1.0.0
created: 2026-06-02
updated: 2026-06-02
author: wangzihao
status: published
---

# Baseline 收敛修复：观测归一化链路与 stage1 课程入门环境

## 背景

`gym_ocean` 自 `6ff343e` (2026-04-14) 起完成"观测归一化解耦"重构：环境只输出
原始物理量（raw physical values），归一化职责移交训练侧（`VecNormalize`）。
但训练/评估 pipeline 并未补齐对应的归一化处理，导致此后 path_following /
terrain_following 等所有 baseline 训练都拿到量级严重失衡的 obs
（其中 `energy` 维度量级达 `[0, 10000]`），策略无法收敛到 `success_rate > 0`。

本次修复贯穿"观测归一化链路"和两个 stage1 课程入门环境的 task-specific 问题，
最终让 path_following 与 terrain_following 两个 task 的 baseline 全部跨过可用门槛。

## 根因分析

### 1. 观测量级失衡（总根因，影响所有 task）

- 环境输出 raw obs，含 `energy` 维度 `[0, 10000]`、`fls` 24 维常数 `max_range`。
- `train.py` 的 `maybe_wrap_vec_normalize` 默认 `normalize_obs=False`，
  需用户在 yaml 显式开启，长期无人开启。
- PPO 拿到混合量级 raw obs，`energy` 维度主导策略输入，其他特征失效。

### 2. evaluate.py 评估口径错误

- `evaluate.py` 直接用 raw env obs 调 `model.predict`，未加载 `vec_normalize.pkl`。
- 对启用归一化训练的 run，评估时 policy 拿到的 obs 分布与训练时不一致，
  `success_rate` 被严重低估。

### 3. path_following/stage1_basic 退化 reward（task-specific）

- `reward_configs.tracking`: `k_cross_track=0.0` + `k_progress=0.0`，仅 `k_heading=2.0`。
- agent 只学"对齐下一航点朝向"，对偏离 path / 下潜深度毫无惩罚。
- 轨迹诊断显示失败 episode 一路下潜到 `z≈-49`（path 航点全在 `[-15, -10]`），
  最终 `collision_seafloor`。

### 4. terrain_following/stage1_basic 截断阈值偏紧（task-specific）

- `max_steps=4000` 对该入门难度偏紧。
- 诊断显示失败 episode 全部 `max_steps_exceeded`，且失败 reward (893) >
  成功 reward (856)，说明 agent 已学会贴地稳定飞行，只是没在 4000 步内 reach goal。

## 修复内容

| commit | 范围 | 内容 |
|---|---|---|
| `8e92220` | `algorithms/baseline/train.py` | `maybe_wrap_vec_normalize` 默认 `normalize_obs=true`；打印 `[VecNormalize]` 配置便于追溯 |
| `47a25e5` | `algorithms/baseline/evaluate.py` | 自动检测并加载 model 同目录 `vec_normalize.pkl`；新增 `--vec-normalize-path` CLI；`predict` 前对 obs 做 `normalize_obs`，env.step/render/info 仍用 raw |
| `9a84ce0` | `path_following/*` scenario + `ppo.yaml` | path_following baseline scenario 显式精简 obs 为 `[vehicle, current]`；ppo.yaml 显式 `normalize_obs: true` |
| `4758a5d` | `path_following/curriculum_simple/stage1_basic.yaml` | 退化 reward 修复：`k_cross_track 0.0→0.5`、`k_progress 0.0→5.0` |
| `71008b1` | `terrain_following/curriculum/stage1_basic.yaml` | `max_steps 4000→6000` |

## 修复结果

### path_following baseline（1M PPO，除标注外）

| scenario | success_rate | 备注 |
|---|---|---|
| tests/test_path | 100% | |
| curriculum/beginner | 95% | |
| curriculum_simple/stage2_complex_path | 85% | |
| curriculum_simple/stage1_basic（修复前） | 55% | collision_seafloor 9/20 |
| **curriculum_simple/stage1_basic（reward 修复后，200k）** | **100%** | 零 collision |

### terrain_following baseline（1M PPO，除标注外）

| scenario | success_rate | 备注 |
|---|---|---|
| curriculum/stage2_slope | 100% | |
| curriculum/stage3_rocky | 75% | |
| curriculum/stage4_complex | 80% | |
| curriculum/stage1_basic（修复前） | 55% | max_steps_exceeded 9/20 |
| **curriculum/stage1_basic（max_steps 修复后，200k）** | **100%** | |

两个 stage1 修复均只用 200k 步（1/5 预算）即达到 100% success，强支持根因诊断。

### 退化 reward 系统性排查与扩展验证

排查发现 `k_progress=0.0` 是 **path_following 整个 curriculum 的通病**
（terrain_following 不受影响，其 `k_progress` 正常）：

| config | 修复前 k_cross_track / k_progress | 退化程度 |
|---|---|---|
| curriculum/beginner | 0.0 / 0.0 | 完全退化 |
| curriculum/intermediate | 0.0 / 0.0 | 完全退化 |
| curriculum/proficient | 0.0 / 0.0 | 完全退化 |
| curriculum/advanced | 0.001 / 0.0 | 近退化 |
| curriculum/expert | 0.01 / 0.0 | 近退化 |
| curriculum_simple/stage2-5 | 0.001~0.01 / 0.0 | 近退化 |

先修无障碍的两个（最低风险），并做 2 seed 鲁棒验证（commit `3fb7613`）：

| config | 修复前（退化，1M） | 修复后 seed42（200k） | 修复后 seed123（200k） |
|---|---|---|---|
| curriculum/beginner | 95% | **100%** | **100%** |
| curriculum_simple/stage2_complex_path | 85% | **100%** | **100%** |

非退化 reward 既提升 success_rate 又把收敛预算从 1M 降到 200k，且无 seed 间回归。
含障碍的 curriculum（intermediate→expert）涉及避障 reward 动态，待单独评估后再改。

### 其他环境排查（无需修复）

- **USBL（docking / target_tracking）**：误报。两者均有 `_build_task_observation`
  直接拼接 `usbl.to_observation(...)`，`observe_components` 不列 usbl 是设计如此。
- **energy 量级**：已被 `train.py` 默认 `normalize_obs=true` 统一覆盖，无需逐 task 改。

## 关键结论

1. **`train.py` 默认 `normalize_obs=true` 是总根因修复**：环境输出 raw 物理量后，
   训练侧必须包 `VecNormalize`。该修复让所有 task baseline 都能拿到平衡量级 obs，
   无需逐个改 task yaml。
2. **"环境输出 raw obs + 训练侧归一化"架构方向正确，无需回退到环境内归一化**：
   path_following / terrain_following 8 个 scenario 均验证有效。
3. **两个 stage1 课程入门环境暴露出共性教训**：课程"入门"阶段并不等于"最容易训"，
   退化 reward 和过紧 termination 会让入门阶段反而比高难度阶段更难收敛
   （stage4_complex 80% > stage1_basic 修复前 55%）。
4. **退化 reward 是 path_following 全 curriculum 的系统性脆弱点**：仅靠 `k_heading`
   的退化 reward 时好时坏（依赖路径几何），加上 `k_progress` / `k_cross_track`
   后稳健达到 100% 且收敛更快。已修无障碍场景，含障碍场景待评估。

## 验证命令

```bash
# 训练（远程 GPU）
python algorithms/baseline/train.py \
  --scenario path_following/curriculum_simple/stage1_basic \
  --algo ppo --timesteps 200000 --n-envs 8 --seed 42 \
  --config algorithms/baseline/configs/ppo.yaml

# 评估（自动加载 vec_normalize.pkl）
python algorithms/baseline/evaluate.py \
  --model-dir algorithms/baseline/output/.../stage1_basic_ppo_<ts> \
  --scenario path_following/curriculum_simple/stage1_basic \
  --n-episodes 20 --seed 42
```

## 产物路径

- 评估结果：`algorithms/baseline/result/<task>/<scenario_parent>/<run>/evaluation.yaml`
- 训练产物：`algorithms/baseline/output/<task>/<scenario_parent>/<run>/`
  （含 `best_model.zip`、`vec_normalize.pkl`、`config.yaml`）
