---
title: 自媒体栏目与选题库
version: 1.0.0
created: 2026-04-22
updated: 2026-04-22
author: Wang Zihao
status: draft
---

# 自媒体栏目与选题库

## 选题使用规则

- 每周优先从一个主栏目选题，另一个栏目做轻量切片。
- 标题先问一个具体问题，再用 Gym-Ocean、论文或工程经验回答。
- 专业文章至少给出一个真实案例、一个图或一个可复用原则。
- 涉及实验结论时，先确认是否有足够证据；证据不足时写成探索性复盘。

## 栏目 A：我的机器人强化学习实验室

定位：项目主线栏目，展示 Gym-Ocean 的真实工程和研究过程。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| 我做了一个水下机器人强化学习环境 | 长文/视频 | README、examples、项目结构 |
| 一个 Gymnasium 环境从 0 到可训练需要哪些模块 | 技术文章 | `gym_ocean/envs/`、config、task docs |
| 如何把海流、地形、动力学放进强化学习环境 | 技术文章/视频 | `gym_ocean/environment/`、`gym_ocean/vehicles/` |
| AUV 路径跟随、轨迹跟踪、地形跟随有什么区别 | 文章/视频 | `documents/navigation/`、task demos |
| 从仿真画面看 RL 策略到底学到了什么 | 视频 | examples 可视化输出、rollout 图 |
| 一个科研代码库如何从“能跑”变成“可信” | 方法论文章 | AGENTS、guides、实验 layout |
| 一次 bug 如何改变我对环境设计的理解 | 开发日志 | changelog、测试修复记录 |
| 为什么任务成功率比 reward 曲线更重要 | 文章 | success condition、evaluation 输出 |

## 栏目 B：强化学习没有那么玄

定位：解释 RL 概念、训练误区和机器人落地难点。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| Reward 曲线为什么会骗人 | 长文/短视频 | reward、success condition、训练曲线 |
| PPO、SAC、TD3 到底差在哪 | 文章 | baseline configs、算法对比 |
| 强化学习在机器人上为什么这么难落地 | 公众号/知乎 | 机器人控制、sim-to-real、任务约束 |
| RL、模仿学习、传统控制分别适合什么问题 | 文章 | control demos、Residual-RL |
| 课程学习真的能让复杂任务更容易吗 | 实验复盘 | curriculum configs、trainability reports |
| Safe RL 解决的到底是什么安全问题 | 科普文章 | `algorithms/safe_rl/` |
| Residual RL 为什么不是“给 PID 打补丁” | 研究解释 | `documents/residual_rl/` |
| PINN 和 RL 结合有没有真实价值 | 研究判断 | `documents/pinn/` |

## 栏目 C：科研工程化笔记

定位：讲实验可信度、复现、配置、日志、审计和远程训练。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| 一个可信的 RL 实验应该留下什么证据 | 长文 | RUN_CONTEXT、ENV_DEPENDENCIES、registry |
| 多 seed 不是形式主义，而是科研底线 | 方法论文章 | evaluation、metrics summary |
| pilot experiment 和正式实验有什么区别 | 文章 | training contract、pilot search |
| 如何避免 cherry-pick 训练结果 | 文章 | audit、verified registry |
| 实验日志、配置、commit、seed 为什么必须绑定 | 工程文章 | result layout、git commit、config hash |
| 远程 GPU 实验如何排队、监控和审计 | 教程/视频 | `scripts/remote_gpu/` |
| 从一次失败训练中如何定位问题 | 复盘文章 | failure diagnosis、training monitor |
| 什么样的实验结果可以写进论文 | 方法论文章 | training-audit、claim workflow |

## 栏目 D：AI 辅助科研工作流

定位：连接 AI 编程、Agent、科研自动化和长期项目管理。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| 我如何让 AI 帮我维护一个科研代码库 | 经验文章 | AGENTS、CURRENT_FOCUS、skills |
| Codex、Claude、Cursor 适合科研编程的哪些环节 | 文章/视频 | 日常工作流案例 |
| AI Agent 能不能参与强化学习实验 | 文章 | training-monitor、remote runner |
| 如何让 AI 不只是写代码，而是参与实验流程 | 文章 | skillpack、artifact layout |
| 什么任务适合交给 AI，什么任务必须自己判断 | 经验文章 | 审计、claim、实验设计 |
| 用 AI 读论文、整理实验、生成图表的工作流 | 视频 | 文献笔记、脚本、图表 |
| AI 辅助写论文最容易犯的错误 | 文章 | claim discipline、source traceability |
| AI 编程时代，研究生应该提升什么能力 | 观点文章 | 个人经验、项目复盘 |

## 栏目 E：水下机器人与海洋智能

定位：科普入口，降低技术门槛。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| 为什么水下机器人比陆地机器人更难 | 科普文章/短视频 | AUV 任务、海洋环境 |
| 没有 GPS 的海底，机器人如何知道自己在哪 | 科普文章 | 导航概念、传感器限制 |
| AUV、ROV、无人船有什么区别 | 短视频 | 行业常识、任务场景 |
| 海流会如何影响水下机器人导航 | 视频 | ocean currents demo |
| 海底地形数据从哪里来 | 文章 | GEBCO 集成文档 |
| 机器人真的能靠强化学习自己学会任务吗 | 科普文章 | RL 训练案例 |
| 具身智能为什么不只是大模型加机械臂 | 观点文章 | embodied AI、控制和仿真 |
| 从 AlphaGo 到机器人控制，强化学习变了吗 | 科普文章 | RL 历史和机器人任务差异 |

## 栏目 F：论文与研究判断

定位：学术影响力，服务论文阅读、选题判断和研究表达。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| 我读机器人 RL 论文时最关注什么 | 公众号/知乎 | 论文阅读笔记 |
| 如何判断一篇 RL 论文的实验是否可靠 | 方法论文章 | evaluation、ablation、seed |
| AUV 强化学习有哪些值得关注的研究方向 | 研究综述 | literature review、documents/experiments |
| Safe RL 论文常见实验设计问题 | 文章 | Safe-RL 实验框架 |
| PINN + RL 是真实方向还是概念叠加 | 研究判断 | PINN 文档、实验计划 |
| 经典控制论文和深度学习论文的思维差异 | 观点文章 | navigation、controller demos |
| 从论文到代码复现，中间最容易断在哪里 | 复盘文章 | dependency、config、evaluation |
| 如何把一个工程项目提炼成论文问题 | 方法论文章 | Gym-Ocean 研究路线 |

## 栏目 G：个人成长与研究日志

定位：连接读者，记录长期项目中的真实判断和节奏。

| 选题 | 推荐形式 | 素材来源 |
| :--- | :--- | :--- |
| 我做科研代码库时踩过的坑 | 公众号 | changelog、测试修复 |
| 一个实验失败一周后，我学到了什么 | 复盘文章 | 失败日志、diagnosis |
| 为什么研究项目不能只追求“跑出结果” | 观点文章 | audit、claim discipline |
| 我如何安排一个长期科研工程项目 | 文章 | roadmap、documents、skills |
| 研究生如何积累自己的技术资产 | 经验文章 | 文档、代码、实验体系 |
| 从写代码到做研究，我最大的思维转变 | 个人复盘 | 项目历史 |
| 什么是“可复用的努力” | 文章 | templates、pipelines、docs |
| 我的月度研究复盘 | 月度文章 | 当月 commit、实验、内容表现 |

## 可切片短内容

- reward 上升不等于任务成功。
- pilot 实验不能直接写进论文结论。
- 机器人 RL 最怕的是环境定义错了。
- 经典控制不是过时，而是很好的先验。
- 如果没有 seed、config 和 commit，一个训练结果很难复现。
- sim-to-real 不是最后一步，而是一开始就要考虑的约束。
- AI 可以帮你写代码，但不能替你承担研究判断。
- 仿真平台不是玩具，它决定了智能体到底在学什么。
