---
title: Gym-Ocean 文档主页
version: 1.1.0
created: 2025-12-17
updated: 2025-12-17
status: stable
author: Gym-Ocean Team
---

# Gym-Ocean 文档中心

欢迎查阅 **Gym-Ocean** 的技术文档。本文档库旨在提供从入门到精通所需的全方位信息，涵盖架构设计、算法原理、使用指南及开发规范。

## 📚 文档目录

### 1. 核心架构 (Architecture)

了解项目的核心设计理念、模块划分及关键组件。

| 文档 | 说明 |
| :--- | :--- |
| **[01_overview.md](architecture/01_overview.md)** | **项目总览**：核心概念、模块结构、快速开始 |
| **[02_config.md](architecture/02_config.md)** | **配置系统**：Config/EnvironsConfig/TaskConfig 详解 |
| **[03_environment.md](architecture/03_environment.md)** | **环境生成**：地形、洋流干扰、障碍物生成机制 |
| **[04_envs.md](architecture/04_envs.md)** | **任务环境**：Gymnasium 环境接口与 6 大核心任务 |
| **[05_vehicles.md](architecture/05_vehicles.md)** | **载具模型**：动力学方程、推进器模型与传感器 |
| **[06_visualization.md](architecture/06_visualization.md)** | **可视化**：PyVista 3D 渲染与 Matplotlib 2D 绘图 |
| **[07_utils.md](architecture/07_utils.md)** | **工具库**：数学工具、控制器算法、物理计算 |

### 2. 导航系统 (Navigation)

深入理解 Gym-Ocean 的导航算法与控制策略。

| 文档 | 说明 |
| :--- | :--- |
| **[01_navigation_concepts.md](navigation/01_navigation_concepts.md)** | **核心概念**：Path Following vs Trajectory Tracking |
| **[02_path_following.md](navigation/02_path_following.md)** | **路径跟随**：LOS 制导律、速度控制与误差计算 |
| **[03_trajectory_tracking.md](navigation/03_trajectory_tracking.md)** | **轨迹跟踪**：时间参数化跟踪及其与避障的冲突分析 |
| **[04_waypoint_management.md](navigation/04_waypoint_management.md)** | **航点管理**：目标切换逻辑与任务进度跟踪 |
| **[05_waypoint_navigation_env.md](navigation/05_waypoint_navigation_env.md)** | **环境说明**：逐航点任务、奖励结构与 SafeRL 评估要点 |

### 3. 使用指南 (Guides)

针对不同角色的操作手册。

| 文档 | 说明 |
| :--- | :--- |
| **[01_user_guide.md](guides/01_user_guide.md)** | **用户手册**：安装、运行、基本操作 |
| **[02_configuration_guide.md](guides/02_configuration_guide.md)** | **配置指南**：如何自定义环境参数 |
| **[03_task_reference.md](guides/03_task_reference.md)** | **任务参考**：各任务的详细奖励函数与终止条件 |
| **[04_environment_details.md](guides/04_environment_details.md)** | **环境细节**：坐标系、物理单位、传感器参数 |
| **[05_vehicle_dynamics.md](guides/05_vehicle_dynamics.md)** | **动力学手册**：AUV 运动方程与水动力系数 |
| **[06_developer_guide.md](guides/06_developer_guide.md)** | **开发者指南**：代码结构、贡献规范、测试流程 |
| **[07_gebco_integration.md](guides/07_gebco_integration.md)** | **GEBCO 集成**：如何使用真实海底地形数据 |

### 4. 历史与变更 (History)

| 目录 | 说明 |
| :--- | :--- |
| **[experiments/](experiments/)** | **实验记录**：算法验证、参数调优实验报告 |
| **[changelog/](changelog/)** | **变更日志**：重构记录、功能迭代历史 |

---

## 🚀 快速指引

*   **我是新用户**：请从 [01_overview.md](architecture/01_overview.md) 开始，然后阅读 [01_user_guide.md](guides/01_user_guide.md)。
*   **我想修改配置**：直接查阅 [02_config.md](architecture/02_config.md) 和 [02_configuration_guide.md](guides/02_configuration_guide.md)。
*   **我想添加新算法**：阅读 [06_developer_guide.md](guides/06_developer_guide.md) 和 [04_envs.md](architecture/04_envs.md)。
*   **我想研究导航**：[navigation/](navigation/) 目录下的文档是必读的。

## 📝 文档规范

所有文档遵循以下规范：
*   使用 Markdown 编写
*   包含统一的 YAML Front Matter
*   核心模块文档在 `architecture/`，算法原理在 `navigation/`
*   操作指南在 `guides/`，历史记录在 `changelog/`

---
Copyright © 2025 Gym-Ocean Team.
