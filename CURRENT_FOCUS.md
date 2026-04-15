# 当前研究焦点 (CURRENT RESEARCH FOCUS)

> **⚠️ 注意**：本项目包含多个分离的研究分支（如 PINN、Safe-RL、Residual-RL 等）。
> 每个分支的研究目标、技术栈限制和修改范围均不相同。
>
> **AI 助手（Gemini/Claude/Cursor/Copilot）在接手本分支的任务时，必须以本文件的内容作为最高优先级的上下文。**

## 本分支 specific 准则 (PINN 与洋流研究 worktree)

- **核心研究任务**：围绕 PINN（Physics-Informed Neural Networks）与洋流建模相关研究开展开发、实验与验证，重点关注物理先验约束、流场建模、洋流感知及其与控制/训练流程的结合。
- **技术栈与限制**：优先关注 `algorithms/pinn/`、`gym_ocean/environment/current/` 以及与洋流场生成、PINN 训练/评估直接相关的模块；涉及环境接口时仍需遵循 Gymnasium 标准设计。
- **执行环境要求**：本 worktree 下所有开发、测试、训练与脚本命令默认必须在 conda 的 `auv` 环境中执行。AI 助手在运行 `python`、`pytest`、训练脚本或依赖检查前，应先确认当前解释器来自 `conda activate auv` 对应环境，避免因使用错误环境导致依赖缺失或结果异常。
- **目录边界**：`gym_ocean/` 仅承载环境、Gym 接口与通用基础能力；算法训练、评估与实现统一维护在根目录 `algorithms/`。
- **训练产物约定**：各算法目录自包含存放结果，训练产物默认写入 `algorithms/<algo>/output/`，评估与分析结果默认写入 `algorithms/<algo>/result/`。
- **修改边界提醒**：若任务主要涉及 PINN 网络、损失函数、训练/评估流程或实验脚本，请优先修改 `algorithms/pinn/` 下对应入口与实现；若任务涉及流场生成与洋流参数化，请优先修改 `gym_ocean/environment/current/` 及其关联配置，避免把算法逻辑混入 `gym_ocean/` 的通用环境层。
- **非当前重点**：`safe_rl/`、`residual_rl/`、通用任务环境扩展及与洋流/PINN 无直接关系的重构不属于当前优先事项，除非用户明确要求。
- **专属文档目录**：PINN 相关方法、实验与说明优先更新 `documents/pinn/`；若涉及洋流基础能力或通用架构约束，再按需原位更新 `documents/architecture/` 或 `documents/guides/`。
- **特化命令或测试**：涉及 PINN 或洋流相关修改时，至少补充并运行对应单元测试；若改动触达环境接口、流场生成或训练闭环，必须进一步运行 `pytest tests/unit/` 与 `pytest tests/integration/` 中受影响部分。

---
*(研发人员提示：每次切换分支或开启新实验时，请更新上述内容以引导 AI 聚焦。)*
