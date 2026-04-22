---
title: TDC-LPPO 地形安全 Safe RL 主线实现
version: 1.0.0
created: 2026-04-20
updated: 2026-04-20
author: Codex
status: draft
---

# TDC-LPPO 地形安全 Safe RL 主线实现

## 背景

本轮将 Safe RL 主线从“悬浮障碍物避障”迁移为“地形安全约束下的地形跟踪”。
旧版 Safe RL cost 主要围绕独立障碍物构造，在新版 Stage 4/5 无障碍地形场景中
经常产生零 cost，导致 Lagrangian 更新缺少有效约束信号。

## 设计目标

- 自研 Safe RL 作为论文主线，OmniSafe 仅保留为外部标准对照。
- 用 `safety` 显式配置地形、速度、姿态和能量约束，避免继续依赖未正式进入
  `Config` 的 `constraints` 字段。
- 用地形动态安全距离产生连续 cost，使 Stage 4/5 的无障碍地形任务也具备
  可学习的安全信号。
- 用 episode-level cost 驱动 PID Lagrangian，避免用单步平均 cost 对比
  episode-level `cost_limit`。

## 主要变更

### 配置与课程

- 新增 `SafetyConfig` 及子配置：
  `terrain_clearance`、`velocity`、`attitude`、`energy`、`weights`。
- `Config.from_yaml()` 正式加载 `safety`，`Config.to_dict()` 同步导出。
- 新增五个 Safe RL 地形课程配置：
  - `terrain_following/safe_rl/stage1_basic`
  - `terrain_following/safe_rl/stage2_slope`
  - `terrain_following/safe_rl/stage3_rocky`
  - `terrain_following/safe_rl/stage4_complex`
  - `terrain_following/safe_rl/stage5_full`
- 更新 `cacrl_stages.yaml` 和 `CACRLManager`，不再引用旧的
  `stage1_loose`、`stage2_medium`、`stage3_strict`、`stage4_tight`。

### 地形安全 Cost

- `SafeRLWrapper` 在 `terrain_following` 任务中默认使用地形安全 evaluator。
- 新 cost 组件包括：
  `terrain_clearance_soft`、`terrain_clearance_hard`、`seafloor_collision`、
  `velocity`、`attitude`、可选 `energy`。
- 独立障碍物 cost 仅在场景真实包含 obstacles 时启用。
- 动态安全距离为：

```text
safe_clearance = min_clearance
               + gradient_gain * terrain_gradient
               + reaction_time * max(0, clearance_closing_rate)
```

- `clearance < safe_clearance` 产生连续 soft cost。
- `clearance < critical_clearance` 或海底碰撞触发 hard cost。

### TDC-LPPO

- 新增 `algorithms/safe_rl/algorithms/tdc_lppo.py`。
- 网络包含共享 MLP、连续高斯 actor、reward critic 和 cost critic。
- PPO 损失使用组合优势：

```text
A_safe = A_reward - lambda * A_cost
```

- 拉格朗日乘子使用 episode-level cost 和 PID 更新：

```text
lambda <- clip(lambda + PID(C_episode - cost_limit), 0, lambda_max)
```

- 支持从普通 PPO actor warm-start；结构不匹配时自动跳过并从头训练。
- 动作通过 tanh-squash 映射到环境 `Box` 范围，避免边界动作概率计算不一致。

### CACRL 与实验入口

- CACRL 改为真实评估驱动进阶：每阶段至少 20 个评估 episode，且
  `success_rate >= target_success_rate` 与 `CSR >= target_csr` 同时满足才进入下一阶段。
- 训练产物默认写入 `algorithms/safe_rl/output/`。
- 评估结果默认写入 `algorithms/safe_rl/result/`。
- 更新 `README.md`、`QUICKSTART.md`、`run_experiments.sh`、`test_safe_rl.py`
  和 OmniSafe 辅助入口中的旧路径与旧阶段名。

## 额外修复

- 放宽 `energy_efficiency` observation bound，使地形环境随机 rollout 中的原始物理观测
  不再越过 Gymnasium observation space。该修复不裁剪观测，只修正物理范围声明。

## 测试

已通过：

```bash
python3 -m py_compile algorithms/safe_rl/train.py algorithms/safe_rl/evaluate.py algorithms/safe_rl/train_omnisafe.py algorithms/safe_rl/test_safe_rl.py algorithms/safe_rl/test_omnisafe.py algorithms/safe_rl/algorithms/tdc_lppo.py
bash -n algorithms/safe_rl/run_experiments.sh
python3 algorithms/safe_rl/test_safe_rl.py
python3 -m pytest tests/unit/config/test_config.py tests/unit/envs/test_safe_rl_wrapper.py tests/unit/algorithms/test_tdc_lppo.py -q
python3 -m pytest tests/unit/envs/test_rewards.py -k terrain -q
python3 -m pytest tests/unit/envs/test_task_envs_extended.py -k terrain -q
python3 -m pytest tests/integration/ -q
git diff --check
```

最终集成测试结果：

```text
192 passed, 1 skipped, 1 warning
```
