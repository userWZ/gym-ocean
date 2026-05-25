# 基础架构与规范 (CLAUDE.md)

> 适用范围：本仓库内 Claude 类助手及其他读取本文件的 AI 工具。

本文件只保留轻量入口，详细规范以 `AGENTS.md` 为准。

## 1. 读取顺序

1. 当前用户请求。
2. `AGENTS.md`：长期协作规范、目录边界、测试纪律、文档纪律。
3. `CURRENT_FOCUS.md`：当前任务路由。
4. 任务相关的 `.agents/skills/*/SKILL.md`、`_shared/conventions.md`、`documents/guides/`、模块代码和测试。

## 2. 稳定边界

- `gym_ocean/`：环境、Gym 接口、车辆、海流、地形、可视化和通用基础能力。
- `algorithms/`：训练、评估、算法实现和实验入口。
- `algorithms/<method>/output/`：训练产物（模型、checkpoint、TensorBoard）。
- `algorithms/<method>/result/<run_id>/`：每次 run 的轻量摘要（`RUN_NOTE.md` + `metrics.json` 必需，其他按需）。
- `analysis/env_validation/result/<env_id>/`：环境调整后的轻量验证记录（按需）。
- `scripts/remote_gpu/`：远程 GPU 编排。
- `.agents/skills/`：默认 skill 工作流。
- `.agents/_archive/`：归档的 paper-level contract 体系（写论文时再启用）。

不要把算法实现重新放回 `gym_ocean/`。默认不需要为旧代码保留向后兼容。

## 3. 执行纪律

- 回答、说明、代码注释和文档使用中文。
- 默认使用 `auv` conda 环境运行命令。
- 本地只跑 < 15 分钟的 sanity / smoke；长训练、多 seed、overnight 走远程 GPU。
- 改环境后先跑 random rollout + 短 smoke 验证可学性，再喂回长训练。
- 单 seed 不下"算法 work / 不 work"结论；3 seeds 起。
- 保护用户已有未提交改动，不要回滚不属于当前任务的变化。
- 不主动启用 `.agents/_archive/` 的完整 contract 流程，除非用户明确说要写论文 / 长期引用。

详细规范以 `AGENTS.md` 为准；推荐产物模板和失败 5 类分类见 `.agents/skills/_shared/conventions.md`。
