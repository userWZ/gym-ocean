---
trigger: always_on
---

# Gym-Ocean AI 基础系统规范 (全局生效)

> **适用范围**：本文件为 AI 提示词注入规则，核心内容浓缩自 `AGENTS.md`。

## 1. 优先级规则

在处理本仓库的任何问题之前，**AI 助手必须首先执行以下优先级检查**：
1. **最高优先级**：读取并遵循项目根目录下的 **`CURRENT_FOCUS.md`**。该文件定义了当前分支的具体研究目标、限制和焦点。
2. **次高优先级**：遵从本文件及 `AGENTS.md` 中的架构与原则。

## 2. 核心架构认知

- 核心包- `gym_ocean/`：
  - `config/`（分层配置）
  - `environment/`（环境生成，包括 `terrain` 和 `current`）
  - `envs/`（任务环境与 Gymnasium 封装，如 `path_following`, `hover`）
  - `vehicles/`（AUV 动力学模型）
  - `visualization/`（渲染系统）等子模块。
- **环境要求**：任何运行、安装、分析均预设处于名为 **`auv`** 的 conda 环境中。
- **测试架构**：单元测试在 `tests/unit/` 中按组件（`vehicles/`, `envs/` 等）拆分；整体测试在 `tests/integration/`。运行命令通常为 `pytest tests/unit/`。

## 3. 开发语言与执行纪律

1. **统一中文**：所有对于用户的回答、日志解释、代码内的注释以及生成的文档，**必须强制使用中文（Chinese）**。
2. **最小修改原则**：优先寻找现有组合接口（Wrapper、Factory），禁止生成冗长不兼容的新代码或者随意的深层次继承树。
3. **文档写入要求**：
   - 具有探索性质的草稿、日志放在 `documents/experiments/` 或 `documents/changelog/`，且必须按 `YYYY-MM-DD_XXX.md` 前缀命名。
   - 所有在 `documents/` 下创建或修改的 markdown 文件，**必须**带有 YAML 原数据前缀（包含 `title`, `version`, `created`, `updated`, `status`）。