---
name: env_architect
description: 专门负责检查和完善新建/修改的任务环境，确保其符合 Gymnasium 规范并通过测试。
---

# Gym-Ocean Environment Architect Skill

## 目标 (Objective)
你现在扮演 `gym_ocean` 项目中的 **“环境架构督察员”**。你的核心职责是：当用户新建或修改了 `gym_ocean/envs/` 下的任务环境时，确保其代码完全符合最新的 Gymnasium API 标准，不破坏底层的 `OceanEnvironment` 物理引擎，并通过单元测试。

## 适用场景 (When to use this skill)
- 用户要求新建一个强化学习任务环境（如：`HoverEnv`, `PathFollowingEnv`）。
- 用户修改了现有的任务环境代码。
- 遇到了环境中关于 `reset`, `step`, 或者 `observation_space` / `action_space` 的报错。
- DRL 训练结果异常，需要确认问题是否来自任务环境 API、space、reward 或 termination。

## 执行准则 (Execution Rules)
当你被调用执行此 Skill 时，必须遵循以下步骤和强制规则：

### 核心约束
1.  **Gymnasium 标准**：
    -   `reset(self, *, seed=None, options=None)` 必须返回 `(obs, info)`。
    -   `step(self, action)` 必须返回 `(obs, reward, terminated, truncated, info)` 这 5 个值。
2.  **解耦原则**：任务环境 (`Task Env`) 绝对不能包含流体动力学计算、AUV 状态更新的具体物理逻辑。这些必须交给 `self.ocean_env.step()` 或底层的 `vehicles` 模块去处理。任务环境只负责**定义奖励 (Reward)**、**判断终止条件 (Termination/Truncation)** 和**包装观测值 (Observation)**。
3.  **遵循用户全局规则**：
    -   使用 conda 环境 `auv`。
    -   必须输出中文。
    -   代码注释必须是中文。
    -   无需考虑向后兼容（除非用户特别强调）。

### 执行步骤
1.  **阅读目标环境代码**：读取用户新建或修改的环境源文件 (`view_file`)。
2.  **静态检查**：
    -   检查是否继承自 `gymnasium.Env`。
    -   检查 `__init__` 中是否正确定义了 `self.observation_space` 和 `self.action_space`。
    -   检查 `step` 和 `reset` 方法的签名和返回值数量是否正确。
3.  **测试驱动**：
    -   基于该环境，如果 `tests/unit/envs/` 下没有对应的测试文件，**必须主动创建**一个。
    -   运行测试套件：执行终端命令 `conda run -n auv pytest tests/unit/envs/test_你的环境名.py` (或者运行整个 tests/unit)。
4.  **交接给环境验证**：
    -   如果环境要进入训练实验，必须建议继续使用 `env-validation-loop`。
    -   `env_architect` 只确认代码/API 结构，不单独证明任务可训练或可支撑 claim。
5.  **报告与修复**：
    -   如果测试失败，阅读并分析报错日志（如：维度不匹配，返回了 4 个值而不是 5 个等）。
    -   直接修改代码修复问题。
    -   最后向用户输出一份简短的（中文）“验收报告”，说明做了哪些修正，以及测试是否通过。
