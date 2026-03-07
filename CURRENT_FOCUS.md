# 当前研究焦点 (CURRENT RESEARCH FOCUS)

> **⚠️ 注意**：本项目包含多个分离的研究分支（如 PINN、Safe-RL、Residual-RL 等）。
> 每个分支的研究目标、技术栈限制和修改范围均不相同。
>
> **AI 助手（Gemini/Claude/Cursor/Copilot）在接手本分支的任务时，必须以本文件的内容作为最高优先级的上下文。**

## 本分支 specific 准则 (main 分支)

- **核心研究任务**：Gym-Ocean 环境的基础改进与任务环境（Task Environments）的编写强化。
- **技术栈与限制**：专注于 `gym_ocean/environment/`（底层环境生成）和 `gym_ocean/envs/`（任务环境）的重构与开发。遵循 Gymnasium 标准接口设计。
- **目录边界**：`gym_ocean/` 仅承载环境、Gym 接口与通用基础能力；算法训练、评估与实现统一维护在根目录 `algorithms/`。
- **训练产物约定**：各算法目录自包含存放结果，训练产物默认写入 `algorithms/<algo>/output/`，评估与分析结果默认写入 `algorithms/<algo>/result/`。
- **修改边界提醒**：若任务主要涉及训练/评估流程，请优先修改 `algorithms/<algo>/train.py`、`algorithms/<algo>/evaluate.py`，不要将算法实现重新放回 `gym_ocean/`。
- **专属文档目录**：相关的环境架构改动请直接**原位更新** `documents/architecture/` 或 `documents/guides/` 下的长期维护文档。
- **特化命令或测试**：任何对环境的改动，必须确保能够通过 `pytest tests/unit/` 和 `pytest tests/integration/`。

---
*(研发人员提示：每次切换分支或开启新实验时，请更新上述内容以引导 AI 聚焦。)*
