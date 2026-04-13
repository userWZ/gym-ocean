# 当前研究焦点 (CURRENT RESEARCH FOCUS)

> **⚠️ 注意**：本项目包含多个分离的研究分支（如 PINN、Safe-RL、Residual-RL 等）。
> 每个分支的研究目标、技术栈限制和修改范围均不相同。
>
> **AI 助手（Gemini/Claude/Cursor/Copilot）在接手本分支的任务时，必须以本文件的内容作为最高优先级的上下文。**

## 本分支 specific 准则 (research/residual-rl 分支)

- **核心研究任务**：残差强化学习（Residual RL）在水下机器人多任务控制中的系统性研究。核心思路为 `u = u_baseline + scale × Δu_rl`（加法残差）与 `u = g(s) × u_rl + (1-g(s)) × u_baseline`（自适应门控融合）两条技术路线。
- **技术栈与限制**：
  - **Wrapper 层**：`gym_ocean/envs/wrappers/residual/`（`ResidualRLWrapper`、`AdaptiveResidualRLWrapper`、`GatingNetwork`、`AdaptiveResidualExtractor`、基线适配器）。
  - **训练/评估/实验**：`algorithms/residual_rl/`（`train_residual.py`、`evaluate.py`、实验脚本与配置）。
  - **环境配置预设**：`gym_ocean/config/residual_rl/`（多任务 × 多难度 YAML）。
- **目标任务环境**：PathFollowing、Hover、TrajectoryTracking、TerrainFollowing（Docking 暂缓，基线太弱）。
- **基线控制器**：6 个适配器（`pid`、`los_pid`、`hover_pid`、`hover_lqr`、`trajectory_tracking`、`docking_pid`），统一通过 `create_baseline_controller()` 工厂创建。
- **目录边界**：`gym_ocean/` 承载环境与 wrapper；`algorithms/residual_rl/` 承载训练、评估与实验编排。不要将算法实现放回 `gym_ocean/`。
- **训练产物约定**：训练产物写入 `algorithms/residual_rl/output/`，评估与分析结果写入 `algorithms/residual_rl/result/`。
- **专属文档目录**：`documents/residual_rl/` 下维护方法论文档；实验记录放 `documents/experiments/`。
- **特化命令或测试**：任何改动须通过 `pytest tests/unit/envs/test_residual_rl.py`。

---
*(研发人员提示：每次切换分支或开启新实验时，请更新上述内容以引导 AI 聚焦。)*
