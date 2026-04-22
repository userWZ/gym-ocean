# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> 本文件是 Gym-Ocean 的轻量任务路由，同时记录本 worktree 的 Terrain-Following 当前重点。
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

## 2. 本 worktree 当前重点：research/terrain-following

- **核心研究任务**：AUV Terrain Following 任务深入研究，包括环境优化、奖励设计、课程学习、经典基线、RL/Safe-RL 训练与评估。
- **环境侧重点**：`gym_ocean/envs/terrain_following/`、`gym_ocean/environment/terrain/`、地形 clearance / gradient / closing-rate safety signal。
- **算法侧重点**：
  - `algorithms/baseline/`：普通 DRL baseline 与经典控制基线。
  - `algorithms/safe_rl/algorithms/tdc_lppo.py`：Terrain-Dynamic-Cost Lagrangian PPO。
  - `algorithms/safe_rl/configs/cacrl_stages.yaml`：地形跟踪安全课程配置。
- **配置体系**：`gym_ocean/config/terrain_following/` 下维护 default、curriculum 和 `safe_rl/stage1_basic.yaml` 到 `safe_rl/stage5_full.yaml`。
- **训练产物约定**：baseline 产物写入 `algorithms/baseline/output/` / `result/`；terrain Safe-RL 产物写入 `algorithms/safe_rl/output/` / `result/`。

## 3. 任务路由

| 用户任务 | 优先读取/使用 | 默认边界 |
| --- | --- | --- |
| 修改 TerrainFollowingEnv、reward、clearance、termination | `gym_ocean/envs/terrain_following/`、`tests/unit/envs/test_task_envs_extended.py`、`tests/unit/envs/test_rewards.py` | 保持 Gymnasium API、space、info contract 可测 |
| 修改地形生成或 preset | `gym_ocean/environment/terrain/`、`gym_ocean/config/terrain_following/`、`yaml_master` | 关注 seed 确定性、clearance 分布和训练可复现性 |
| 修改 terrain Safe-RL / TDC-LPPO | `algorithms/safe_rl/`、`tests/unit/algorithms/test_tdc_lppo.py`、`tests/unit/envs/test_safe_rl_wrapper.py` | 算法实现不放回 `gym_ocean/` |
| 远程 GPU、tmux、整夜实验、队列监控 | `scripts/remote_gpu/`、`remote-experiment-runner`、`runtime-watchdog`、`training-quality-monitor` | 长训练优先远程运行，本地只做短 sanity |
| 环境是否能支撑正式训练 claim | `env-validation-loop`、`env-trainability-gate`、`analysis/env_validation/result/` | 环境验证先于训练结论 |
| 训练结果审计、数字引用、论文/报告 claim | `training-audit`、`verified-result-registry`、`training-result-to-claim` | 未注册到 `verified_results.jsonl` 的数字不得支撑正式 claim |

## 4. 当前研究纪律

- **环境验证先于训练结论**：新 terrain preset、reward 或 safety cost 如果要进入训练实验，必须有 `env_validation_id` 或明确标记为 `exploratory_only`。
- **pilot 不是正式结论**：短预算训练只用于发现候选；正式 claim 需要 confirmation、审计和 verified registry。
- **evaluator 和 metric 不可随意漂移**：进入训练 contract 后，评估脚本、primary metric、success condition、环境 ground truth 不应被训练搜索自动修改。
- **远程训练先 sanity**：远程长任务前先跑小预算 sanity，并记录命令、commit/worktree、日志和结果路径。

## 5. 推荐验证命令

```bash
pytest tests/unit/envs/test_task_envs_extended.py -k "terrain"
pytest tests/unit/envs/test_rewards.py -k "terrain"
pytest tests/unit/algorithms/test_tdc_lppo.py
pytest tests/unit/envs/test_safe_rl_wrapper.py
pytest tests/unit/config/test_config.py
pytest tests/integration/
python algorithms/baseline/classical/terrain_following/demo.py
```

---

维护提示：长期规则放在 `AGENTS.md`，详细流程放在 `documents/guides/` 或 `.agents/skills/`。
