# 当前研究焦点 (CURRENT RESEARCH FOCUS)

> **⚠️ 注意**：本项目包含多个分离的研究分支（如 PINN、Safe-RL、Residual-RL、Terrain-Following 等）。
> 每个分支的研究目标、技术栈限制和修改范围均不相同。
>
> **AI 助手（Gemini/Claude/Cursor/Copilot）在接手本分支的任务时，必须以本文件的内容作为最高优先级的上下文。**

## 本分支 specific 准则 (research/terrain-following 分支)

- **核心研究任务**：AUV 地形跟踪（Terrain Following）任务的深入研究，包括环境优化、奖励设计、课程学习策略、经典基线对比以及 RL 训练与评估。
- **技术栈与限制**：
  - 环境侧：`gym_ocean/envs/terrain_following/`（`TerrainFollowingEnv` v2）、`gym_ocean/environment/terrain/`（地形生成与预设）、`gym_ocean/envs/components/generation/waypoint_generator.py`（航点生成）。
  - 算法侧：`algorithms/baseline/`（RL 训练 + 经典控制基线）为主入口。
  - 可视化：`gym_ocean/visualization/tasks/terrain_following.py` 与 PyVista/Matplotlib 渲染器。
- **目录边界**：`gym_ocean/` 仅承载环境、Gym 接口与通用基础能力；算法训练、评估与实现统一维护在根目录 `algorithms/`。
- **训练产物约定**：训练产物默认写入 `algorithms/baseline/output/`，评估与分析结果默认写入 `algorithms/baseline/result/`。
- **配置体系**：`gym_ocean/config/terrain_following/` 下含 `default.yaml` 和 `curriculum/stage1_basic.yaml` ~ `stage5_full.yaml` 五级课程配置。
- **已知技术债**（可在本分支修复）：
  - `algorithms/baseline/classical/terrain_following/demo.py` 和 `evaluate.py` 的 import 路径使用了不存在的 `baselines.classical`，应统一为 `algorithms.baseline.classical`。
  - `TASK_TERRAIN_CONFIGS`（GEBCO 区域表）缺少 `terrain_following` 专用键。
  - `default.yaml` 与 v2 奖励分量命名的一致性待确认。
- **专属文档目录**：相关实验记录与分析放在 `documents/experiments/`（需带日期前缀）；环境架构改动**原位更新** `documents/architecture/` 下的长期维护文档。
- **特化命令或测试**：
  ```bash
  pytest tests/unit/envs/test_task_envs_extended.py -k "terrain"
  pytest tests/unit/envs/test_rewards.py -k "terrain"
  pytest tests/integration/
  python algorithms/baseline/classical/terrain_following/demo.py
  ```

---
*(研发人员提示：每次切换分支或开启新实验时，请更新上述内容以引导 AI 聚焦。)*
