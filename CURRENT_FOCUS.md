# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> 本文件是 Gym-Ocean `research/safe-rl` worktree 的轻量任务路由。
> 先用它判断任务属于哪条工作流，再按需读取对应模块、测试、skill 或文档。

## 1. 当前重心

**主线：在 AUV 控制任务上推进基于 CMDP 的 Safe-RL 研究，跑出可对比、可解释的安全策略。**

研究循环（与无约束 baseline 共用）：

```text
跑训练 → 看 reward / cost / constraint violation / success → 判断属于
环境 / cost 管线 / 超参 / 算法 / runtime 中的哪一类问题 → 改对应一处 → 再跑
```

agent 在此循环中的工作不是堆 contract / audit / claim，而是配合用户快速迭代。
完整 paper-level 体系已归档到 `.agents/_archive/`，平时不强制；要写论文 / 长期引用某个数字时再启用。

## 2. 本 worktree 范围与边界

本 worktree 已经做过算法层面的精简：**只保留 Safe-RL 主线 + 作为对照的无约束 baseline**。
PINN / Residual-RL / Terrain-Following 等其他研究方向位于各自的 worktree，本 branch 不再承载它们的代码、配置和文档。

- **算法入口**：
  - `algorithms/safe_rl/train.py`：当前主线 CA-MT-SafePPO 训练入口。
  - `algorithms/safe_rl/train_omnisafe.py`：OmniSafe PPOLag / CPO / FOCOPS 等集成入口。
  - `algorithms/safe_rl/evaluate.py`：评估入口。
  - `algorithms/baseline/`：PPO / SAC / TD3 / DDPG 等无约束 baseline，作为 Safe-RL 的对照实验入口。
  - 自研旧 `LagrangianPPO` 保留为参考，不作为首选新增能力入口。
- **环境侧 Cost 管线**：`gym_ocean/envs/components/safety/constraint_evaluator.py` → `BaseAUVEnv._compute_cost()` → `OmniSafeWrapper` / `SafeRLWrapper` / `SafeVecEnv`。
- **配置目录**：Safe-RL preset 统一放在 `gym_ocean/config/<task>/safe_rl/`（覆盖 `path_following / hover / depth_tracking / docking / terrain_following`），通用约束 schema 在 `gym_ocean/config/_core/constraints.py`。
- **训练产物约定**：训练产物写入 `algorithms/<method>/output/`，每次 run 的轻量摘要写入 `algorithms/<method>/result/<run_id>/`（推荐 `RUN_NOTE.md` + `metrics.json`，cost / violation 字段必填）。
- **专属文档目录**：Safe-RL 设计与方法文档放在 `documents/safe-rl/`；历史变更记录放在 `documents/changelog/`。

## 3. 任务路由

| 用户任务 | 优先使用的 skill / 入口 |
| --- | --- |
| 启动 Safe-RL 或 baseline 训练、评估、远程提交、多 seed | `experiment-runner` |
| 看正在跑的训练状态、判断是否继续 / 停 / 介入（关注 cost & violation） | `training-monitor` |
| 训练崩 / 不学 / cost 不收敛 / reward 高但 success 为 0，定位下一步 | `failure-doctor` |
| 改 reward / cost / termination / success / constraint / observation / wrapper / preset | `env-iteration`（配套 `yaml_master` / `tdd_guardian`） |
| 修改 Safe-RL 算法、constraint evaluator、cost 计算或 wrapper | `algorithms/safe_rl/`、`gym_ocean/envs/components/safety/`、`tests/unit/envs/test_safe_rl_wrapper.py` |
| YAML 配置层级和加载问题（尤其 `safe_rl/` preset 的 cost / constraint 字段） | `yaml_master` |
| 单元测试或主库代码修改伴随的测试覆盖 | `tdd_guardian` |
| 渲染和可视化问题 | `pyvista_renderer` |
| 其他 | 直接处理，不强制走 skill |

## 4. 实验执行约定（精简）

- **本地 vs 远程**：本地只跑 < 15 分钟的 sanity / smoke；超过转远程 5090 / ouc-server / 2080ti。
- **改环境 / cost 就验证**：改完 reward / termination / success / constraint / cost 后先 random rollout 20 episodes + 短 smoke（确认 step OK、cost 信号非全零或全爆、有学习信号），再喂长训练。
- **Safe-RL 评估必看四件套**：episode return、success rate、average cost、constraint violation rate；任何一个异常都不视为有效结果。
- **不为了让训练 work 反推 success / constraint 阈值**：阈值由研究意图决定；如果想松动，先和用户对齐。
- **单 seed 不下结论**：3 seeds 起；Safe-RL 算法之间对比建议同 seed set。
- **每次 run 留痕**：`algorithms/<method>/result/<run_id>/` 下 `RUN_NOTE.md` + `metrics.json` 必需，包含命令、commit、worktree、cost / violation 摘要。
- **何时升级到完整 contract**：用户明确说"要写论文 / 长期引用这个数字"时，去 `.agents/_archive/skills/` 启用归档体系（`training-contract` / `training-audit` / `verified-result-registry` 等）。

## 5. 推荐验证命令

```bash
pytest tests/unit/algorithms/test_ca_mt_safe_ppo.py
pytest tests/unit/algorithms/test_safe_rl_env_validation.py
pytest tests/unit/envs/test_constraint_evaluator.py
pytest tests/unit/envs/test_safe_rl_wrapper.py
pytest tests/unit/config/test_config.py
pytest tests/integration/test_info_contract.py
pytest tests/integration/test_config_preset_contracts.py
python algorithms/safe_rl/train.py --help
python algorithms/safe_rl/train_omnisafe.py --help
python algorithms/baseline/train.py --help
```

## 6. 推荐入口文档

- `AGENTS.md`：长期协作规范。
- `.agents/skills/_shared/conventions.md`：推荐产物模板、失败 5 类、权限模型。
- `documents/safe-rl/01_research_design.md`：本 worktree 的研究设计基线。
- `documents/guides/09_remote_gpu_experiment_agent.md`：远程 GPU 节点和 `remote_experiment.py` 用法。

---

维护提示：当主线（当前在调哪个 Safe-RL 算法 / 哪个 task / 哪个 constraint preset）变化时，更新本文件第 1、2 节。
长期规则放 `AGENTS.md`，详细 skill 流程放 `.agents/skills/`，归档的 paper-level 文档不在日常路由中。
