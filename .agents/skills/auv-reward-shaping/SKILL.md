---
name: auv-reward-shaping
description: >-
  Gym-Ocean AUV reward 塑形领域直觉:跟踪误差 vs 能耗 vs 安全距离权衡、progress 差分、Gaussian
  shaping、终端奖励与稠密 shaping 量级平衡、海流利用、内部归一化;以及 reward 高但 success=0、
  progress 刷分、姿态震荡等病症诊断。reward 曲线不好、要做 reward shaping 时使用。
---
# Gym-Ocean AUV Reward Shaping

## 治理元数据

```yaml
tier: daily
status: active
scope: AUV 任务 reward 设计与塑形直觉(主线目标:reward 不好时塑形)
tool_generated_artifacts:
  - "reward_terms / episode reward 分布 : algorithms/baseline/validate_env.py + info[reward_terms]"
```

## 目标

在不破坏任务真值的前提下,让 reward 引导策略学到期望行为。**reward 是环境侧定义**(权重来自环境
preset `reward_weights`/`reward_configs`),改 reward 属于环境定义变更,改后走 `env-validation`。
任务与 reward 分项事实见 `../auv-task-domain`。

## reward 机制(源:各 `rewards.py` + `base_env.py`)

- reward calculator 的 `compute()` 返回 `components` dict;`BaseAUVEnv` 按 `reward_weights` 加权求和成
  `total`,并把分项写入 `info["reward_terms"]`(命名不统一,见 `auv-task-domain`)。
- 塑形只应改 `components` 的计算或 `reward_weights`;success/termination 真值不动。

## 塑形原则(基于现有任务的成熟模式)

1. **稠密主项要有梯度**:用连续误差而非阈值。示例:path `tracking = -k·cross²-k·heading²+k·progress`;
   hover/depth 用 Gaussian `exp(-d²/2σ²)∈[0,1]` 给平滑正梯度。
2. **progress 只奖前进**:用单调量(弧长/时间进度)的正向差分 `max(0, prog-prev_prog)`,避免往返刷分。
3. **终端奖励与稠密 shaping 量级平衡**:completion/waypoint/success bonus(典型 20~200)要显著大于单步
   shaping 累积,才能牵引到达终点;但过大易让早期忽略 shaping。对照 `auv-task-domain` 的量级。
4. **误差 vs 能耗 vs 安全三层权衡**:主项(误差/进度)权重最大;能耗软惩罚小权重(如 hover energy 0.01、
   data_collection r_energy 0.05);安全:碰撞用硬惩罚(典型 −20/−10)+ 离底/边界软惩罚。
5. **海流利用**:潮流任务用车辆速度在目标方向投影 + 洋流助力项(`tidal_nav` 的 `energy_efficiency`),
   而不是单纯惩罚速度;`observe_current=true` 让策略能感知海流。
6. **内部归一化稳定量级**:大尺度误差先归一化再平方(如 `cross_track_ratio=min(|e|/max_cross,1)²`、
   `chi_error=heading/π`),避免不同 scenario 尺度让 reward 失衡;归一化只在 reward 内,不改观测。

## 常见病症 → 诊断

- **reward 高但 success=0**(最常见):稠密 shaping 累积高却从未满足 success(hover 未达 hold_duration、
  path 未 reached_goal)。查:success 条件是否可达、终端 bonus 是否够大、shaping 是否奖励了偏离目标的行为。
  这是 `training-monitor` C 层的重点信号。
- **progress 被往返刷分**:确认进度用单调量且只奖正向差分。
- **姿态/动作震荡**:提高 attitude/roll_stability/smoothness 权重或加弱正则(参考 path 的 `k_yaw_rate`)。
- **碰撞学不会规避**:碰撞硬惩罚量级不足或稀疏;可加离底/离障软 clearance 惩罚提供梯度。
- **终端 bonus 主导**:completion 过大导致训练只冲终点忽略跟踪质量 → 调低或加质量门槛。

## 改 reward 工作流(内循环)

1. 改 `gym_ocean/envs/<task>/rewards.py` 或环境 preset `reward_weights`。
2. `env-validation`:random rollout 20 episodes,看 reward 分项分布是否合理(主项主导、终端不压垮、无 NaN)。
3. **只改 reward 数值** → 直接远程 pilot 看学习信号(`experiment-execution`);**改了 reward 结构/观测/
   动作** → 补一次本地 pipeline smoke 再上远程。
4. 远程看 reward 曲线 + success + reward 分项(`training-monitor`);不理想回到步骤 1。
5. 不从 1k/5k 步短训判 reward 是否有效;学习信号看远程 pilot / full run。

## 硬规则

- 不为让训练看起来成功而反推 success 阈值、放宽 termination 或改 evaluator/环境真值;要改任务设计先对齐研究意图。
- reward 权重写入环境 preset `reward_weights`/`reward_configs`,**不写训练超参、seed、GPU、输出路径**。
- 改 reward 必须重新 `env-validation`;涉及 success/termination 变更时重新生成 `env_validation_id`。
- reward 分项必须经 `info["reward_terms"]` 暴露,保证可诊断主导项。
- 单 seed pilot 看着变好不下结论;正式对比走 `experiment-evidence` 多 seed。
