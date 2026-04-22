# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> 本文件不再表示“唯一研究分支目标”，而是 AI 助手进入 Gym-Ocean 时的轻量任务路由。
> 先用它判断当前任务属于哪条工作流，再按需读取对应模块、测试、skill 或文档。
> 不要把本文件理解成只允许修改 `gym_ocean/environment/` 和 `gym_ocean/envs/`。
> 在 `research/pinn` worktree 中，还必须遵循本文末尾的 SWE-PINN 分支焦点。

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

## 2. 任务路由

| 用户任务 | 优先读取/使用 | 默认边界 |
| --- | --- | --- |
| 修改或新增任务环境、reward、termination、wrapper | `gym_ocean/envs/`、相关 `tests/unit/`、`env_architect`、`tdd_guardian` | 必须保持 Gymnasium API、space、info contract 可测 |
| 修改海流、地形、车辆动力学 | `gym_ocean/environment/`、`gym_ocean/vehicles/`、相关单元/集成测试 | 关注物理范围、seed 确定性和下游任务影响 |
| 修改 YAML preset 或配置加载 | `gym_ocean/config/`、`yaml_master` | 训练引用新 preset 前需要环境验证或标记 exploratory |
| baseline / Safe-RL / Residual-RL / PINN 训练与评估 | `algorithms/<method>/`、`training-research-loop`、`stable-baselines3-specialist` | 算法实现不放回 `gym_ocean/` |
| 远程 GPU、tmux、整夜实验、队列监控 | `scripts/remote_gpu/`、`remote-experiment-runner`、`runtime-watchdog`、`training-quality-monitor` | 长训练优先远程运行，本地只做短 sanity |
| 环境是否能支撑正式训练 claim | `env-validation-loop`、`env-trainability-gate`、`analysis/env_validation/result/` | 环境验证先于训练结论 |
| 训练结果审计、数字引用、论文/报告 claim | `training-audit`、`verified-result-registry`、`training-result-to-claim` | 未注册到 `verified_results.jsonl` 的数字不得支撑正式 claim |
| 渲染和可视化 | `gym_ocean/visualization/`、`pyvista_renderer` | 先定位渲染后端和可复现场景 |
| 文档或协作规则 | `AGENTS.md`、`documents/guides/11_drl_research_agent_architecture.md`、相关长期文档 | 长期文档原位更新，历史记录才新建日期文件 |

## 3. 当前研究纪律

- **环境验证先于训练结论**：新环境或重要环境改动如果要进入训练实验，必须有 `env_validation_id` 或明确标记为 `exploratory_only`。
- **pilot 不是正式结论**：短预算训练只用于发现候选；正式 claim 需要 confirmation、审计和 verified registry。
- **evaluator 和 metric 不可随意漂移**：进入训练 contract 后，评估脚本、primary metric、success condition、环境 ground truth 不应被训练搜索自动修改。
- **远程训练先 sanity**：远程长任务前先跑小预算 sanity，并记录命令、commit/worktree、日志和结果路径。
- **保持证据轻量可同步**：跨 worktree 默认同步 `index.json`、`RUN_CONTEXT.json`、`ENV_DEPENDENCIES.json`、`metrics/results_summary.json`、`verified_results.jsonl`、audit 和 claim；不默认同步大 checkpoint、完整 TensorBoard、视频和长轨迹。

## 4. 推荐入口文档

- `AGENTS.md`：长期协作规范与优先级。
- `documents/guides/11_drl_research_agent_architecture.md`：DRL 工程研究、环境验证、训练 contract、artifact、audit、claim 的完整设计。
- `documents/guides/09_remote_gpu_experiment_agent.md`：远程 GPU 节点、worktree 映射和 `remote_experiment.py` 用法。
- `documents/guides/10_training_research_skillpack.md`：training skillpack、pilot search、confirmation 和 audit 的设计背景。
- `documents/swe_pinn/README.md`：SWE-PINN 研究文档导航。
- `documents/swe_pinn/08_execution_roadmap.md`：SWE-PINN 当前执行路线、实验矩阵和缺口排序。

## 5. research/pinn 分支焦点

- **核心研究任务**：围绕 SWE-PINN 潮流场重建、稀疏观测同化、Time-Expanded A* 能量最优规划及其与 AUV 控制/评估流程的结合开展开发、实验与验证。
- **技术栈与限制**：优先关注 `algorithms/swe_pinn/`、`gym_ocean/environment/current/` 以及与洋流场生成、PINN 训练/评估直接相关的模块；涉及环境接口时仍需遵循 Gymnasium 标准设计。
- **执行环境要求**：本 worktree 下所有开发、测试、训练与脚本命令默认必须在 conda 的 `auv` 环境中执行。运行 `python`、`pytest`、训练脚本或依赖检查前，应确认解释器来自 `conda activate auv` 对应环境。
- **修改边界提醒**：若任务主要涉及 PINN 网络、损失函数、训练/评估流程、规划闭环或实验脚本，请优先修改 `algorithms/swe_pinn/` 下对应入口与实现；若任务涉及流场生成与洋流参数化，请优先修改 `gym_ocean/environment/current/` 及其关联配置，避免把算法逻辑混入 `gym_ocean/` 的通用环境层。
- **非当前重点**：`safe_rl/`、`residual_rl/`、通用任务环境扩展及与洋流/PINN 无直接关系的重构不属于当前优先事项，除非用户明确要求。
- **专属文档目录**：SWE-PINN 相关方法、实验与说明优先更新 `documents/swe_pinn/`；若涉及洋流基础能力或通用架构约束，再按需原位更新 `documents/architecture/` 或 `documents/guides/`。
- **特化命令或测试**：涉及 SWE-PINN 或洋流相关修改时，至少补充并运行对应单元测试；若改动触达环境接口、流场生成或训练闭环，必须进一步运行 `pytest tests/unit/` 与 `pytest tests/integration/` 中受影响部分。

---

维护提示：当当前主线发生变化时，只更新本文件的“当前仓库状态”“任务路由”和对应 worktree 的分支焦点。长期规则放在 `AGENTS.md`，详细流程放在 `documents/guides/` 或 `.agents/skills/`。
