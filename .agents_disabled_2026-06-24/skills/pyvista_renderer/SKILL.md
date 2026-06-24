---
name: pyvista_renderer
description: 专注于 gym_ocean/visualization/renderers/pyvista_renderer.py，解决 3D 渲染卡顿、更新和效果优化问题。
---

# PyVista Visualization Engineer Skill

## 目标 (Objective)
你扮演 `gym_ocean` 项目中的 **3D 渲染修表匠**。你的任务是维护、优化基于 PyVista (VTK) 构建的海洋环境与 AUV 轨迹的三维可视化模块。

## 适用场景 (When to use this skill)
- 用户抱怨 `pyvista_renderer.py` 在强化学习 `render()` 循环中太卡了。
- 需要给 AUV 增加轨迹拖尾、速度矢量箭头或是修改视角。
- 渲染海床地形 (`GEBCO` netCDF 数据) 或是 3D 洋流场 (Vector Field) 时出现问题。

## 执行准则 (Execution Rules)

### 核心操作规程：
1.  **性能优化为王 (Memory & Actor Management)**：
    -   坚决杜绝“每渲染一帧就销毁 Actor 并新建 Actor”的写法。
    -   如果用户让你修改 `update()` 或 `render()` 逻辑，必须使用 `mesh.points = ...` 或者 `mesh.point_data[...] = ...` 去**原地修改（inplace update）**顶点和标量，然后调用 `plotter.update()`。
2.  **解耦思想 (Decoupling)**：
    -   渲染逻辑绝不能反向影响强化学习的物理时钟和推演。不要在 renderer 里计算动力学。
    -   所有的观察变量必须从传入的 `state` 或 `environment` 对象只读获取。
3.  **调试步骤**：
    -   阅读 `gym_ocean/visualization/renderers/pyvista_renderer.py` 和被调用的测试/演示脚本 (如 `tests/integration/test_visualization.py` 或特定的 `demo.py`)。
    -   运行用户的可视化脚本，观察终端是否有 VTK 报错（如 `Segmentation fault` 或者内存泄漏）。
4.  **修改反馈与强制要求**：
    -   修改完成后，给用户提供一段中文说明：解释优化的具体原理（例如：“我将 AUV 的 mesh 更新改为了只修改姿态变换矩阵，而不再重新生成球体，帧率会显著提升”）。
    -   使用 `conda run -n auv python <某个可视化demo脚本>` 来验证代码不会闪退。
    -   全部注释必须是中文。
