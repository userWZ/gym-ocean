---
trigger: always_on
---

# Gym-Ocean AI 基础系统规范（全局生效）

> 本文件是 AI 提示词注入规则。详细规则以 `AGENTS.md` 为准，当前任务路由以 `CURRENT_FOCUS.md` 为准，推荐产物 / 失败分类 / 权限以 `.agents/skills/_shared/conventions.md` 为准。

## 1. 上下文入口

1. 当前用户请求最高优先级。
2. `AGENTS.md` 定义长期协作规范、目录边界、测试纪律和文档纪律。
3. `CURRENT_FOCUS.md` 是轻量任务路由。
4. 任务相关时读 `.agents/skills/*/SKILL.md`、`_shared/conventions.md`、`documents/guides/`、模块代码和测试。

同一会话内不必反复重读入口文件；用户切换研究方向 / worktree / 远程实验目标时再重新确认。

## 2. 核心架构

- `gym_ocean/`：环境（含 `terrain`、`current`、`vehicles`）、Gym 接口、可视化、配置加载。
- `algorithms/`：baseline 与 safe_rl 训练、评估和算法实现（本 worktree 只保留 Safe-RL 主线及其无约束对照 baseline）。
- `algorithms/<method>/output/`：训练产物。
- `algorithms/<method>/result/<run_id>/`：每次 run 的轻量摘要（`RUN_NOTE.md` + `metrics.json`）。
- `analysis/env_validation/result/`：环境调整后的轻量验证记录（按需）。
- `scripts/remote_gpu/`：远程 GPU 调度。
- `.agents/skills/`：默认 skill 工作流（`experiment-runner` / `training-monitor` / `failure-doctor` / `env-iteration` + 工程辅助 `yaml_master` / `pyvista_renderer` / `tdd_guardian`）。
- `.agents/_archive/`：归档的 paper-level contract / audit / claim 体系，按需启用。
- `tests/unit/`、`tests/integration/`：单元与集成测试。

## 3. 开发语言与执行纪律

1. 回答 / 日志解释 / 文档使用中文，代码注释使用中文。
2. 默认使用 `auv` conda 环境。
3. 默认不需要保留向后兼容；可大胆重构，除非用户主动要求。
4. 目录边界：环境与 Gym 通用能力放 `gym_ocean/`；训练、评估与算法实现放 `algorithms/`。
5. 本地 sanity（< 15 分钟）直接跑；长训练、多 seed、overnight 走 `scripts/remote_gpu/remote_experiment.py`。
6. 改 `gym_ocean/envs/<env>/` 的 reward / termination / success / observation 后，先跑 random rollout 20 episodes + 短 PPO/SAC smoke 验证可学性。
7. 单 seed 不下"算法 work / 不 work"结论；3 seeds 起。
8. 每次 run 在 `algorithms/<method>/result/<run_id>/` 写 `RUN_NOTE.md` + `metrics.json`，其他文件按需。
9. 不主动启用 `.agents/_archive/` 的完整 contract 流程，除非用户明确说要写论文 / 长期引用某个数字。
10. 保护用户已有未提交改动。
