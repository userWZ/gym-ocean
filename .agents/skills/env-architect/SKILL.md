---
name: env-architect
description: >-
  检查和完善 Gym-Ocean 新建或修改的 Gymnasium 任务环境。用于用户新增或修改
  gym_ocean/envs、reward、termination、observation、action/observation space、reset/step API，
  或 DRL 训练异常疑似来自环境定义时；负责代码结构、测试和与 env-validation-loop 的交接。
---
# Gym-Ocean Environment Architect

## 治理元数据

```yaml
tier: reference
status: active
owner_agent: environment-agent
used_by_skills: [env-validation-loop]
tool_generated_artifacts: []
```


## 目标

检查 `gym_ocean/envs/` 下的任务环境是否符合 Gymnasium API、项目目录边界和底层
`OceanEnvironment` 解耦要求。此 skill 只确认环境代码/API 结构和测试，不单独证明任务可训练
或可支撑 claim；进入训练前继续使用 `env-validation-loop`。

## 核心约束

1. 保持 Gymnasium 标准：
   - `reset(self, *, seed=None, options=None)` 返回 `(obs, info)`。
   - `step(self, action)` 返回 `(obs, reward, terminated, truncated, info)`。
2. 保持任务环境与物理解耦：AUV 状态更新、流体动力学、海流/地形推进交给
   `OceanEnvironment`、`vehicles` 或既有组件；任务环境只定义 reward、termination、
   truncation、success、observation 和 action mapping。
3. 遵守仓库规则：使用 `conda run -n auv ...` 运行验证；输出中文；不为旧环境入口添加兼容层。
4. 环境配置必须符合 `gym_ocean/config/_core/` dataclass schema；新增字段先进入
   `Config`、`TaskConfig`、`EnvironsConfig` 或 sensor dataclass，再写 YAML preset。

## 工作流

1. 阅读目标环境、相关 wrapper、preset/config、`gym_ocean/config/_core/`、配置指南和当前调用方。
2. 静态检查继承关系、space 定义、reset/step 签名、返回值数量、dtype/shape、seed 传递、
   info 字段、termination/truncation/success 语义和 wrapper 顺序。
3. 补齐或更新 `tests/unit/envs/` 下的环境测试，至少覆盖 reset/step、space contains、
   seed determinism、关键 reward/termination 分支和异常路径。
4. 若改动涉及 YAML preset 或 config schema，运行
   `pytest tests/integration/test_config_preset_contracts.py -m "not slow"`。
5. 运行目标测试；涉及底层环境、车辆或通用 wrapper 时扩大到 `pytest tests/unit/`。
6. 修复失败后复跑验证，并在交付中说明修改文件、行为变化和测试结果。
7. 若环境要进入训练实验，交接给 `env-validation-loop` 生成环境验证证据。
