# 当前研究焦点 (CURRENT RESEARCH FOCUS)

> **⚠️ 注意**：本项目包含多个分离的研究分支（如 PINN、Safe-RL、Residual-RL、Terrain-Following 等）。
> 每个分支的研究目标、技术栈限制和修改范围均不相同。
>
> **AI 助手（Gemini/Claude/Cursor/Copilot）在接手本分支的任务时，必须以本文件的内容作为最高优先级的上下文。**

## 本分支 specific 准则 (research/safe-rl 分支)

- **核心研究任务**：基于约束马尔可夫决策过程（CMDP）的 Safe RL 方法在 AUV 任务上的研究，重点包括 OmniSafe 框架集成、约束评估管线、Safe RL vs 无约束 RL 的系统性对比实验。
- **技术栈与限制**：
  - 推荐训练框架：**OmniSafe**（`algorithms/safe_rl/train_omnisafe.py`），支持 PPOLag / CPO / FOCOPS 等。
  - 环境侧 Cost 管线：`gym_ocean/envs/components/safety/constraint_evaluator.py` → `BaseAUVEnv._compute_cost()` → `OmniSafeWrapper` / `SafeRLWrapper`。
  - 自研 `LagrangianPPO`（`algorithms/safe_rl/train.py`）已标记弃用，但代码完整可参考。
- **目录边界**：`gym_ocean/` 仅承载环境、Gym 接口与通用基础能力；算法训练、评估与实现统一维护在根目录 `algorithms/safe_rl/`。
- **训练产物约定**：训练产物默认写入 `algorithms/safe_rl/output/`，评估与分析结果默认写入 `algorithms/safe_rl/result/`。
- **配置体系**：
  - `gym_ocean/config/terrain_following/safe_rl/stage4_obstacles.yaml`（地形跟踪 + 障碍约束）
  - `gym_ocean/config/path_following/safe_rl/constrained_navigation.yaml`
  - `gym_ocean/config/path_following/safe_rl/energy_constrained.yaml`
  - `gym_ocean/config/hover/safe_rl/hover_with_constraints.yaml`
- **已知技术债**（应在本分支修复）：
  - `cacrl_manager.py`、`cacrl_stages.yaml`、`run_experiments.sh` 中旧阶段名（`stage1_loose` 等）残留，引用已不存在的 YAML。
  - `documents/safe-rl/` 专属文档目录缺失（`documents/README.md` 约定应存在）。
  - CACRL 自动评估与进阶逻辑未闭环（`train.py` ~520 行 TODO）。
  - `OmniSafeWrapper` / `GymOceanCMDP` 缺少正式 pytest 用例。
  - `evaluate.py` 默认 scenario 指向可能无效的旧 YAML 路径。
- **专属文档目录**：Safe RL 相关文档应统一维护在 `documents/safe-rl/` 下（待创建）；实验记录放 `documents/experiments/`（需带日期前缀）。
- **特化命令或测试**：
  ```bash
  pytest tests/unit/envs/test_safe_rl_wrapper.py
  pytest tests/integration/test_complete_simulation.py -k "safe"
  python algorithms/safe_rl/train_omnisafe.py --help
  python algorithms/safe_rl/test_omnisafe.py
  ```

---
*(研发人员提示：每次切换分支或开启新实验时，请更新上述内容以引导 AI 聚焦。)*
