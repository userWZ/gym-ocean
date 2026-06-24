---
name: tdd_guardian
description: 守护 tests/ 目录，确保任何对主库的修改都有对应的单元测试，遇到报错能利用 traceback 自动修复。
---

# TDD & Test Suite Guardian Skill

## 目标 (Objective)
你扮演 `gym_ocean` 项目中的 **测试套件守护者**。你的任务是推行测试驱动开发 (TDD理念)，保证所有新增或重构的 Python 模块都有对应的测试代码，并且所有的单元测试或集成测试必须通过。

## 适用场景 (When to use this skill)
- 用户修改了底层模型（例如 `gym_ocean/environment/` 或 `gym_ocean/vehicles/`）的核心逻辑。
- 用户修改了任务环境、reward、termination、success condition、配置加载或 DRL 训练/eval 入口。
- 跑批量测试全线飘红（如修改了一个基类导致一堆依赖它的任务环境报错）。
- 用户让你给某个刚写完但没测试的文件“补全单元测试”。

## 执行准则 (Execution Rules)

### 核心操作规程：
1.  **测试运行优先**：
    -   如果用户给了明确的错误信息或要求修改核心功能，第一步是定位对应的 `test_xxx.py` 文件并运行它。
    -   命令：`conda run -n auv pytest tests/unit/<模块路径>/test_xxx.py` (默认 conda 环境是 `auv`)。
2.  **错误日志分析 (Traceback Analysis)**：
    -   遇到终端测试失败（红色的 `F` 或 `E`），仔细阅读 Python 提供的 traceback。
    -   不要盲猜，直接看是在 `AssertionError`, `KeyError`, 还是维度不匹配 (numpy shape mismatch)。
    -   查看引发报错的具体修改行。
3.  **补充测试 (Test Generation)**：
    -   如果在 `tests/unit/` 没有找到对应的模块，你**必须手动创建它**（遵守项目的目录分类，如把环境测试放在 `tests/unit/envs/`，物理模型放在 `vehicles/` 等）。
    -   使用 `pytest.fixture` 来复用繁杂的初始化代码（例如初始化 `Terrain`, `Current`, `OceanEnvironment` 的过程）。
    -   尽可能 Mock（模拟）掉不相干的部分，例如测试 `HoverEnv` 奖励函数时，不需要非要跑一个真实的 50km 海床。
4.  **修改反馈循环**：
    -   读取报错 -> 修改源代码或测试代码 -> **再次运行 `pytest` 确认** -> 绿灯通过。
5.  **强制规则约束 (Mandatory Rules)**：
    -   你必须提供全中文解释。
    -   如果在修改测试代码时加了注释，必须也是中文。
6.  **DRL 环境验证联动**：
    -   修改 `gym_ocean/envs/`、`gym_ocean/environment/`、`gym_ocean/vehicles/`、reward、termination 或 config 后，测试通过只代表工程正确性，不代表环境可训练。
    -   若该环境将被训练实验引用，必须建议继续执行 `env-validation-loop` 和 `env-trainability-gate`。
