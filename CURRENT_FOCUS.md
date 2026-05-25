# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> AI 助手进入 Gym-Ocean 时的轻量任务路由。先用它判断任务属于哪条工作流，再按需读取对应 skill / 模块 / 文档。

## 1. 当前重心

**主要目标：在简单难度环境下，跑出一个有效的 DRL baseline，确认环境本身是可用的。**

研究循环：

```text
跑训练 → 看曲线 / 指标 → 判断是环境 / reward / 超参 / 算法 / runtime 中的哪一类问题
       → 改对应一处 → 再跑 → 直到训练出可用模型
```

agent 在此循环中的工作不是堆 contract / audit / claim，而是配合用户快速迭代。
完整 paper-level 体系已归档到 `.agents/_archive/`，平时不强制。

## 2. 长期目录边界

- `gym_ocean/`：环境、Gym 接口、车辆、海流、地形、可视化、基础能力。
- `algorithms/`：训练、评估、算法实现和实验入口。
- `algorithms/<method>/output/`：模型、checkpoint、TensorBoard 等训练产物。
- `algorithms/<method>/result/<run_id>/`：每次 run 的轻量摘要（推荐 `RUN_NOTE.md` + `metrics.json`）。
- `analysis/env_validation/result/<env_id>/`：环境调整后的轻量验证记录（按需）。
- `scripts/remote_gpu/`：远程 GPU 调度和日志。

## 3. 任务路由

| 用户任务 | 优先使用的 skill / 入口 |
| --- | --- |
| 启动训练、评估、远程提交、多 seed | `experiment-runner` |
| 看正在跑的训练状态、判断是否继续 / 停 / 介入 | `training-monitor` |
| 训练崩 / 不学 / 异常行为，定位下一步 | `failure-doctor` |
| 改 reward / termination / success / observation / wrapper / preset | `env-iteration`（配套 `yaml_master` / `tdd_guardian`） |
| YAML 配置层级和加载问题 | `yaml_master` |
| 单元测试或主库代码修改伴随的测试覆盖 | `tdd_guardian` |
| 渲染和可视化问题 | `pyvista_renderer` |
| 其他 | 直接处理，不强制走 skill |

## 4. 实验执行约定（精简）

- **本地 vs 远程**：本地只跑 < 15 分钟的 sanity / smoke；超过转远程 5090 / ouc-server / 2080ti。
- **改环境就验证**：改完 reward / termination / success 后先 random rollout 20 episodes + 短 smoke，再喂长训练。
- **单 seed 不下结论**：3 seeds 起。
- **每次 run 留痕**：`algorithms/<method>/result/<run_id>/` 下 `RUN_NOTE.md` + `metrics.json` 必需。
- **何时升级到完整 contract**：用户明确说"要写论文 / 长期引用这个数字"时，去 `.agents/_archive/skills/` 启用归档体系。

## 5. 推荐入口文档

- `AGENTS.md`：长期协作规范。
- `.agents/skills/_shared/conventions.md`：推荐产物模板、失败 5 类、权限模型。
- `documents/guides/09_remote_gpu_experiment_agent.md`：远程 GPU 节点和 `remote_experiment.py` 用法。

---

维护提示：当主线（当前在调哪个环境 / 哪个算法 / 哪个 scenario）变化时，更新本文件第 1 节。
长期规则放 `AGENTS.md`，详细 skill 流程放 `.agents/skills/`。归档的 paper-level 文档不在日常路由中。
