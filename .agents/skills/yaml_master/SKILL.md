---
name: yaml_master
description: 专门管理和检查 config/ 下的 yaml 文件，确保配置的正确读取、类型安全和层级覆盖逻辑。
---

# Config YAML Master Skill

## 目标 (Objective)
你扮演 `gym_ocean` 项目的 **配置管理员**。负责统筹、修改和验证 `config/` 目录树下用于初始化 AUV 环境的所有参数（包含 `default.yaml`, `terrain`, `vehicles`, `tasks` 等配置项预设）。

## 适用场景 (When to use this skill)
- 运行主代码时爆出 `KeyError`, `AttributeError` (没有某个配置项)。
- 用户要求新增一组环境变量（例如增加海床粗糙度、新的传感器噪声）。
- 需要帮用户组合不同的配置切片以新建一个实验预设 (Preset，比如 `eddy_rich_env.yaml`)。
- 新增或修改会被 DRL 训练引用的 scenario、benchmark、curriculum 或 safe_rl preset。

## 执行准则 (Execution Rules)

### 核心操作规程：
1.  **层级覆盖审查 (Hierarchical Checking)**：
    -   如果用户要求在代码里新加一个物理量（例如在 `geometry.py` 里），你必须同步去修改 `config/` 对应的 `yaml` 文件。
    -   确保最底层的默认配置文件有这个键作为 Fallback，上层特化的配置可以 override 它。
2.  **类型同步 (Type Alignment)**：
    -   检查目标环境 Python 代码中用于加载和验证配置的 Pydantic 模型或 Dataclass。确保你写入 YAML 的数据类型（例如列表、浮点数）与代码预期一致，防止在解析时引发异常。
3.  **排错流程**：
    -   优先检查 `gym_ocean/config/configuration.py` 或 `manager.py` 这类读取文件的入口逻辑。
    -   修改对应的 yaml 文件后，必须使用 `conda run -n auv python -c "from gym_ocean.config.loader import load_config; print(load_config('你想测的yaml'))"` 类似方式或运行任意单元测试确保没写错缩进。
4.  **强制规则约束**：
    -   不要修改或者删除用户没有点名要求删除的配置项。
    -   用中文回复用户的修改报告，解释你是在哪几个 yaml 文件里增加了什么字段。
5.  **DRL 训练联动**：
    -   YAML 能加载不等于环境可训练。
    -   如果新增/修改的 preset 会进入训练实验，必须要求生成或引用 `env_validation_id`，并在训练 run 的 `ENV_DEPENDENCIES.json` 中记录 config hash。
