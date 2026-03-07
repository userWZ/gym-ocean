# 基础架构与规范 (CLAUDE.md)

This file provides baseline global guidance across the Gym-Ocean project.

## 🚨 当前研究焦点 (CURRENT RESEARCH FOCUS)

**AI 助手请注意：** 本项目包含多个研究分支。在开始编写代码前，**必须优先读取并严格遵守根目录下的 `CURRENT_FOCUS.md` 文件**中的特定研究方向准则。`CURRENT_FOCUS.md` 的优先级高于本文件。

## 1. Project Overview

Gym-Ocean is a Gymnasium environment for underwater vehicle (AUV) navigation and control. It provides a modular framework for RL research, featuring 6-DOF dynamics, realistic ocean currents, seafloor terrain, and various tasks.

## 2. Architecture Overview

The codebase is structured dynamically. Note that `tasks` have been merged into `envs`.

```
gym_ocean/
├── config/                      # YAML-based configuration (Hydra-like)
├── environment/                 # Physical environment generation
│   ├── current/                 # Multiscale ocean currents & eddies
│   ├── terrain/                 # Seafloor topography
│   └── ARCHITECTURE.md          # Environment architecture details
├── envs/                        # Gym environments and tasks
│   ├── components/              # Rewards, CostComponents, Controllers
│   ├── path_following/          # Tasks: Path following
│   ├── hover/                   # Tasks: Station-keeping
│   ├── docking/                 # Tasks: Docking
│   ├── trajectory_tracking/     # Tasks: Trajectory tracking
│   ├── tidal_nav/               # Tasks: Tidal navigation
│   └── wrappers/                # SafeRL wrappers etc.
├── pinn/                        # Physics-Informed Neural Networks module
├── vehicles/                    # AUV models (NTNU, Remus100, etc.)
├── visualization/               # PyVista-based 3D rendering
└── utils/                       # Shared utilities
```

## 3. Build and Test Commands

```bash
# Installation
pip install -e "."            # Basic
pip install -e ".[dev]"       # Development
pip install -e ".[training]"  # RL Training (sb3, torch)

# Testing
pytest tests/
pytest tests/unit/
pytest tests/integration/
pytest -m "not slow"

# Formatting & Linting
black .
flake8 gym_ocean/
mypy gym_ocean/
```

## 4. Documentation Guidelines (文档准则)

When generating documents, save them to the appropriate category folder under `documents/`.

> **Method-Specific Rule:** Documents related to specific research methods (e.g., PINN, Safe-RL) **MUST** be placed in their respective method subdirectories (e.g., `documents/pinn/`).

| Category | Path | Purpose | Template |
|----------|------|---------|----------| 
| **architecture** | `documents/architecture/` | 系统设计、模块架构 | `overview.md` (原位更新) |
| **guides** | `documents/guides/` | 使用教程、集成指南 | `testing_guide.md` (原位更新) |
| **experiments** | `documents/experiments/` | baseline实验记录 | `YYYY-MM-DD_ppo.md` (新增) |
| **changelog** | `documents/changelog/` | 会话总结、重构记录 | `YYYY-MM-DD_log.md` (新增) |

### Document Metadata Rules（文档元数据规则）

Every document **MUST** include a YAML front matter block at the top:

```yaml
---
title: Document Title
version: 1.0.0
created: 2026-03-07
updated: 2026-03-07
author: Author Name
status: draft | review | published | deprecated
---
```
