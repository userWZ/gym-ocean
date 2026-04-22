# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> 本文件是 Gym-Ocean 的轻量任务路由，同时记录本 worktree 的 Residual-RL 当前重点。
> 先用它判断任务属于哪条工作流，再按需读取对应模块、测试、skill 或文档。

## 1. 当前仓库状态

Gym-Ocean 现在同时承担两类职责：

- **Gymnasium 环境仓库**：AUV 任务环境、海流/地形、车辆动力学、观测、奖励、wrapper、渲染。
- **DRL 工程研究仓库**：baseline、Safe-RL、Residual-RL、PINN 等训练、评估、远程 GPU 队列、实验审计和结果到 claim。

长期目录边界仍然保持：

- `gym_ocean/`：环境、Gym 接口、车辆、海流、地形、可视化和通用基础能力。
- `algorithms/`：训练、评估、算法实现和实验入口。
- `analysis/env_validation/result/<env_validation_id>/`：环境验证证据。
- `algorithms/<method>/output/`：模型、checkpoint、TensorBoard 等训练产物。
- `algorithms/<method>/result/<run_id>/`：评估、指标、审计、claim、verified registry 和轻量证据。
- `scripts/remote_gpu/`：本地编排、远程 GPU/tmux 执行与日志查看。

## 2. 本 worktree 当前重点：research/residual-rl

- **核心研究任务**：残差强化学习在水下机器人多任务控制中的系统性研究。
- **核心路线**：
  - 加法残差：`u = u_baseline + scale * delta_u_rl`。
  - 自适应门控融合：`u = g(s) * u_rl + (1 - g(s)) * u_baseline`。
- **Wrapper 层**：`gym_ocean/envs/wrappers/residual/`，包括 `ResidualRLWrapper`、`AdaptiveResidualRLWrapper`、`GatingNetwork`、`AdaptiveResidualExtractor` 和基线适配器。
- **训练/评估/实验**：`algorithms/residual_rl/`，包括 `train_residual.py`、`evaluate.py`、registry、分析脚本与实验编排。
- **目标任务环境**：PathFollowing、Hover、TrajectoryTracking、TerrainFollowing；Docking 暂缓。
- **基线控制器**：`pid`、`los_pid`、`hover_pid`、`hover_lqr`、`trajectory_tracking`、`docking_pid`，统一通过 `create_baseline_controller()` 创建。
- **训练产物约定**：训练产物写入 `algorithms/residual_rl/output/`，评估与分析结果写入 `algorithms/residual_rl/result/`。
- **专属文档目录**：Residual-RL 方法论文档维护在 `documents/residual_rl/`；历史实验或变更记录放 `documents/changelog/` 或 `documents/experiments/`。

## 3. 任务路由

| 用户任务 | 优先读取/使用 | 默认边界 |
| --- | --- | --- |
| 修改 Residual-RL wrapper 或 gating | `gym_ocean/envs/wrappers/residual/`、`tests/unit/envs/test_residual_rl.py` | 保持 Gymnasium wrapper API 与 action/obs contract 可测 |
| 修改 residual 训练、评估、registry 或实验脚本 | `algorithms/residual_rl/` | 算法实现不放回 `gym_ocean/` |
| 修改 residual YAML preset | `gym_ocean/config/residual_rl/`、`yaml_master` | 训练引用新 preset 前需要环境验证或标记 exploratory |
| 远程 GPU、tmux、整夜实验、队列监控 | `scripts/remote_gpu/`、`remote-experiment-runner`、`runtime-watchdog`、`training-quality-monitor` | 长训练优先远程运行，本地只做短 sanity |
| 环境是否能支撑正式训练 claim | `env-validation-loop`、`env-trainability-gate`、`analysis/env_validation/result/` | 环境验证先于训练结论 |
| 训练结果审计、数字引用、论文/报告 claim | `training-audit`、`verified-result-registry`、`training-result-to-claim` | 未注册到 `verified_results.jsonl` 的数字不得支撑正式 claim |

## 4. 当前研究纪律

- **环境验证先于训练结论**：Residual-RL 训练引用的任务环境和 preset 必须有 `env_validation_id` 或明确标记为 `exploratory_only`。
- **pilot 不是正式结论**：短预算训练只用于发现候选；正式 claim 需要 confirmation、审计和 verified registry。
- **evaluator 和 metric 不可随意漂移**：进入训练 contract 后，评估脚本、primary metric、success condition、环境 ground truth 不应被训练搜索自动修改。
- **远程训练先 sanity**：远程长任务前先跑小预算 sanity，并记录命令、commit/worktree、日志和结果路径。

## 5. 推荐验证命令

```bash
pytest tests/unit/envs/test_residual_rl.py
python algorithms/residual_rl/train_residual.py --help
python algorithms/residual_rl/evaluate.py --help
```

---

维护提示：长期规则放在 `AGENTS.md`，详细流程放在 `documents/guides/` 或 `.agents/skills/`。
