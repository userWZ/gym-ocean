# 基础架构与规范 (CLAUDE.md)

> 适用范围：本仓库内 Claude 类助手及其他读取本文件的 AI 工具。

本文件只保留轻量入口，详细规范以 `AGENTS.md` 为准。

## 1. 读取顺序

1. 当前用户请求。
2. `AGENTS.md`：长期协作规范、目录边界、测试纪律、文档纪律。
3. `CURRENT_FOCUS.md`：当前研究重心和常用入口。
4. 任务相关的 `documents/guides/`、模块代码、配置和测试。

## 2. 稳定边界

- `gym_ocean/`：环境、Gym 接口、车辆、海流、地形、可视化和通用基础能力。
- `algorithms/`：训练、评估、算法实现和实验入口。
- `algorithms/<method>/output/`：训练产物（模型、checkpoint、TensorBoard）。
- `algorithms/<method>/result/<run_id>/`：每次 run 的结果摘要；daily 至少写 `RUN_NOTE.md` + `metrics.json`，formal / claim run 由工具补齐 gate 产物。
- `analysis/env_validation/result/<env_id>/`：环境调整后的轻量验证记录（按需）。
- `scripts/remote_gpu/`：远程 GPU 编排。
- `.agents/skills/`：当前项目级 DRL skills。
- `.agents/agents/`：当前项目级受控 subagent role cards。

不要把算法实现重新放回 `gym_ocean/`。拒绝向后兼容作为默认原则：清理或迁移过时代码、文档、入口、模板和产物结构，不为旧流程增加兼容层。

## 3. 执行纪律

- 回答、说明、代码注释和文档使用中文。
- 默认使用 `auv` conda 环境运行命令。
- 本地只跑 < 15 分钟的 sanity / pipeline smoke；凡是要观察学习趋势、reward shaping 是否有效或算法是否 work 的训练都走远程 GPU。
- 改环境后先跑 random rollout；只改 reward 数值直接上远程 pilot，改动训练管线（观测/动作空间/wrapper/config/train.py）时再补一次可选 pipeline smoke，再喂远程训练观察学习信号。
- 单 seed 不下"算法 work / 不 work"结论；3 seeds 起。
- 训练 / 评估工具要自动产出 gate 证据，尤其记录 VecNormalize train/eval 一致性、`vec_normalize.pkl` 与 `best_model.zip` 时点、success 的 `info` 来源、多 seed 编排与聚合方式。
- `.agents/skills/` 和 `.agents/agents/` 可按任务使用；subagent 必须按 role card 做受控、可审计的分工，不做隐藏自治流程。
- 保护用户已有未提交改动，不要回滚不属于当前任务的变化。

详细规范以 `AGENTS.md` 为准。
