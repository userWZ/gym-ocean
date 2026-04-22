# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> 本文件是 Gym-Ocean 的轻量任务路由，同时记录本 worktree 的 Safe-RL 当前重点。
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

## 2. 本 worktree 当前重点：research/safe-rl

- **核心研究任务**：基于 CMDP 的 Safe RL 方法在 AUV 任务上的研究，重点包括 OmniSafe 集成、统一 constraint/cost 管线、CA-MT-SafePPO、Safe RL vs 无约束 RL 的系统性对比实验。
- **算法入口**：
  - `algorithms/safe_rl/train.py`：当前主线 CA-MT-SafePPO 训练入口。
  - `algorithms/safe_rl/train_omnisafe.py`：OmniSafe PPOLag / CPO / FOCOPS 等集成入口。
  - 自研旧 `LagrangianPPO` 保留为参考，不作为首选新增能力入口。
- **环境侧 Cost 管线**：`gym_ocean/envs/components/safety/constraint_evaluator.py` -> `BaseAUVEnv._compute_cost()` -> `OmniSafeWrapper` / `SafeRLWrapper`。
- **配置目录**：Safe-RL preset 统一放在 `gym_ocean/config/<task>/safe_rl/`；通用约束 schema 在 `gym_ocean/config/_core/constraints.py`。
- **训练产物约定**：训练产物写入 `algorithms/safe_rl/output/`，评估与分析结果写入 `algorithms/safe_rl/result/`。
- **专属文档目录**：Safe-RL 设计与方法文档放在 `documents/safe-rl/`；历史变更记录放在 `documents/changelog/`。

## 3. 任务路由

| 用户任务 | 优先读取/使用 | 默认边界 |
| --- | --- | --- |
| 修改 Safe-RL 算法、constraint、cost 或 wrapper | `algorithms/safe_rl/`、`gym_ocean/envs/components/safety/`、`tests/unit/envs/test_safe_rl_wrapper.py` | 算法实现不放回 `gym_ocean/` |
| 修改 YAML preset 或配置加载 | `gym_ocean/config/`、`yaml_master` | 训练引用新 preset 前需要环境验证或标记 exploratory |
| 修改或新增任务环境、reward、termination、wrapper | `gym_ocean/envs/`、相关 `tests/unit/`、`env_architect`、`tdd_guardian` | 必须保持 Gymnasium API、space、info contract 可测 |
| 远程 GPU、tmux、整夜实验、队列监控 | `scripts/remote_gpu/`、`remote-experiment-runner`、`runtime-watchdog`、`training-quality-monitor` | 长训练优先远程运行，本地只做短 sanity |
| 环境是否能支撑正式训练 claim | `env-validation-loop`、`env-trainability-gate`、`analysis/env_validation/result/` | 环境验证先于训练结论 |
| 训练结果审计、数字引用、论文/报告 claim | `training-audit`、`verified-result-registry`、`training-result-to-claim` | 未注册到 `verified_results.jsonl` 的数字不得支撑正式 claim |

## 4. 当前研究纪律

- **环境验证先于训练结论**：新环境或重要环境改动如果要进入训练实验，必须有 `env_validation_id` 或明确标记为 `exploratory_only`。
- **pilot 不是正式结论**：短预算训练只用于发现候选；正式 claim 需要 confirmation、审计和 verified registry。
- **evaluator 和 metric 不可随意漂移**：进入训练 contract 后，评估脚本、primary metric、success condition、环境 ground truth 不应被训练搜索自动修改。
- **远程训练先 sanity**：远程长任务前先跑小预算 sanity，并记录命令、commit/worktree、日志和结果路径。

## 5. 推荐验证命令

```bash
pytest tests/unit/algorithms/test_ca_mt_safe_ppo.py
pytest tests/unit/envs/test_constraint_evaluator.py
pytest tests/unit/envs/test_safe_rl_wrapper.py
pytest tests/unit/config/test_config.py
pytest tests/integration/test_info_contract.py
python algorithms/safe_rl/train.py --help
python algorithms/safe_rl/train_omnisafe.py --help
```

---

维护提示：长期规则放在 `AGENTS.md`，详细流程放在 `documents/guides/` 或 `.agents/skills/`。
