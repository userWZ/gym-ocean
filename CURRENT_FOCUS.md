# 当前工作上下文 (CURRENT OPERATING CONTEXT)

> AI 助手进入 Gym-Ocean 时的轻量当前上下文。先用它确认研究重心，再直接阅读相关模块、测试和文档。

## 1. 当前重心

**主要目标：在简单难度环境下，跑出一个有效的 DRL baseline，确认环境本身是可用的。**

研究循环：

```text
跑训练 → 看曲线 / 指标 → 判断是环境 / reward / 超参 / 算法 / runtime 中的哪一类问题
       → 改对应一处 → 再跑 → 直到训练出可用模型
```

AI 助手在此循环中的工作不是堆重审计文件或论文 claim，而是配合用户快速迭代。
内部 agent / skill / subagent 工作流已停用，平时不读取也不触发；停用内容只作为历史备份，不作为兼容目标。

## 2. 长期目录边界

- `gym_ocean/`：环境、Gym 接口、车辆、海流、地形、可视化、基础能力。
- `algorithms/`：训练、评估、算法实现和实验入口。
- `algorithms/<method>/output/`：模型、checkpoint、TensorBoard 等训练产物。
- `algorithms/<method>/result/<run_id>/`：每次 run 的轻量摘要（推荐 `RUN_NOTE.md` + `metrics.json`）。
- `analysis/env_validation/result/<env_id>/`：环境调整后的轻量验证记录（按需）。
- `scripts/remote_gpu/`：远程 GPU 调度和日志。

## 3. 常用入口

| 用户任务 | 直接入口 |
| --- | --- |
| 启动训练、评估、远程提交、多 seed | `algorithms/<method>/`、`scripts/remote_gpu/`、相关 `documents/guides/` |
| 看正在跑的训练状态、判断是否继续 / 停 / 介入 | 训练日志、TensorBoard、`algorithms/<method>/result/<run_id>/` |
| 训练崩 / 不学 / 异常行为，定位下一步 | 报错日志、训练配置、环境定义、评估脚本 |
| 改 reward / termination / success / observation / wrapper / preset | `gym_ocean/envs/`、`gym_ocean/config/`、对应 `tests/` |
| YAML 配置层级和加载问题 | `gym_ocean/config/`、配置加载代码、对应测试 |
| 单元测试或主库代码修改伴随的测试覆盖 | `tests/unit/`、`tests/integration/` |
| 渲染和可视化问题 | `gym_ocean/visualization/`、`examples/03_visualization/` |
| 其他 | 直接处理 |

## 4. 实验执行约定（精简）

- **本地 vs 远程**：本地只跑 < 15 分钟的 sanity / smoke；超过转远程 5090 / ouc-server / 2080ti。
- **改环境就验证**：改完 reward / termination / success 后先 random rollout 20 episodes + 短 smoke，再喂长训练。
- **单 seed 不下结论**：3 seeds 起。
- **每次 run 留痕**：`algorithms/<method>/result/<run_id>/` 下 `RUN_NOTE.md` + `metrics.json` 必需。
- **完整日常流程**：实验预设、远程同步、监控、结果回收、可视化和分析模板见 `documents/guides/10_experiment_execution_standard.md`。
- **拒绝向后兼容**：清理过时入口、旧模板和旧引用；不为停用流程或旧产物结构保留兼容层。

## 5. 推荐入口文档

- `AGENTS.md`：长期协作规范。
- `documents/guides/10_experiment_execution_standard.md`：日常实验执行纪律、固定目录和记录模板。
- `documents/guides/11_training_skills_standard.md`：Gym-Ocean 训练能力模块、触发条件、输出和禁区。
- `documents/experiments/templates/`：可直接复制到 `result/<run_id>/` 的实验记录模板。
- `documents/guides/09_remote_gpu_experiment_agent.md`：远程 GPU 节点和 `remote_experiment.py` 用法。

---

维护提示：当主线（当前在调哪个环境 / 哪个算法 / 哪个 scenario）变化时，更新本文件第 1 节。
长期规则放 `AGENTS.md`。内部 agent / skill / subagent 相关材料保持停用，默认不进入日常路由，也不作为向后兼容目标。
