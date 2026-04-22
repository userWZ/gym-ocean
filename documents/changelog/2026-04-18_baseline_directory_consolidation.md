---
title: Baseline 目录收敛与入口修正
version: 1.0.0
created: 2026-04-18
updated: 2026-04-18
author: Codex
status: published
---

# Baseline 目录收敛与入口修正

## 背景

仓库中同时存在两套 baseline 代码：

- 根目录 `baseline/`
- 根目录 `algorithms/baseline/`

这与当前仓库约定不一致。根据 `CURRENT_FOCUS.md` 和 `AGENTS.md`，训练、评估与算法实现应统一维护在 `algorithms/` 下。双目录并存会带来三类问题：

- 入口命令不一致，容易误用旧脚本
- 配置与结果目录语义重复，维护成本高
- `classical/` 和辅助脚本里残留旧导入路径，删除旧目录后会直接断链

本次变更将 baseline 统一收敛到 `algorithms/baseline/`。

## 主要变更

### 1. 删除根目录旧版 `baseline/`

删除内容包括：

- `baseline/train.py`
- `baseline/evaluate.py`
- `baseline/run_all.sh`
- `baseline/configs/*.yaml`
- `baseline/result/evaluation.yaml`

这样仓库中只保留一套 baseline 实现，避免后续继续分叉。

### 2. 明确 `algorithms/baseline/` 为唯一入口

保留并继续使用：

- `algorithms/baseline/train.py`
- `algorithms/baseline/evaluate.py`
- `algorithms/baseline/validate_env.py`
- `algorithms/baseline/profile_env.py`
- `algorithms/baseline/classical/`

同时将这些脚本中的命令示例、帮助信息和后续提示统一改为：

```bash
python algorithms/baseline/...
```

避免继续输出已经删除的 `baseline/...` 或历史 `baselines/...` 路径。

### 3. 修正快捷脚本与路径假设

修改文件：

- `_run_train.sh`
- `_run_eval.sh`

调整内容：

- 不再写死 `/home/wzh/gym-ocean`
- 改为通过 `git rev-parse --show-toplevel` 回到仓库根目录
- 统一调用 `algorithms/baseline` 入口
- `WaypointNav` 快捷训练改为 `--scenario waypoint_nav/default`
- `_run_eval.sh` 改为自动查找最新的 `algorithms/baseline/output/waypoint_nav/default_ppo_*` 模型目录

### 4. 修正 `classical/` 子目录中的旧导入与可执行性问题

修改文件：

- `algorithms/baseline/classical/evaluate.py`
- `algorithms/baseline/classical/terrain_following/demo.py`
- `algorithms/baseline/classical/terrain_following/evaluate.py`
- `algorithms/baseline/classical/terrain_following/__init__.py`

修正内容：

- 将 `baselines.classical...` 导入统一改为 `algorithms.baseline.classical...`
- 同步修正示例命令中的旧模块路径
- 调整 `sys.path` 计算方式，确保从仓库外目录直接执行这些脚本时也能正确导入 `gym_ocean`

### 5. 顺手修复 baseline 评估中的一处路径错误

修改文件：

- `algorithms/baseline/evaluate.py`

修复内容：

- 将 `terrain_following` 场景组从错误的
  `path_following/terrain_following/...`
  修正为正确的
  `terrain_following/curriculum/...`

这部分不是目录收敛本身，但属于删除旧入口后暴露出的明显错误，一并修掉可以避免保留唯一 baseline 后仍存在坏入口。

## 验证

### 验证命令

```bash
rg -n "python baseline/|from baseline|import baseline|baselines\\.|from baselines|import baselines" \
    algorithms _run_train.sh _run_eval.sh README.md tests gym_ocean scripts -S

bash -n _run_train.sh _run_eval.sh

python3 -m py_compile \
    algorithms/baseline/train.py \
    algorithms/baseline/evaluate.py \
    algorithms/baseline/validate_env.py \
    algorithms/baseline/profile_env.py \
    algorithms/baseline/classical/evaluate.py \
    algorithms/baseline/classical/terrain_following/demo.py \
    algorithms/baseline/classical/terrain_following/evaluate.py \
    algorithms/baseline/classical/terrain_following/__init__.py

cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/train.py --help
cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/evaluate.py --help
cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/validate_env.py --help
cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/profile_env.py --help
cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/classical/evaluate.py --help
cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/classical/terrain_following/demo.py --help
cd /tmp && python3 /Users/wangzihao/Projects/gym_ocean/algorithms/baseline/classical/terrain_following/evaluate.py --help
```

### 验证结果

- 主动代码路径中已无对根目录 `baseline/` 或历史 `baselines/...` 的直接依赖
- `_run_train.sh`、`_run_eval.sh` Bash 语法检查通过
- 上述 Python 脚本语法检查通过
- 所有保留的 baseline CLI 入口均可正常输出 `--help`
- 运行过程中出现 `urllib3` 关于 `LibreSSL` 的环境警告，但不影响本次目录收敛验证

### 未执行项

- 本次未运行 `pytest tests/unit/`
- 本次未运行 `pytest tests/integration/`

原因是本次补充 changelog 前，针对 baseline 收敛实际执行的是路径、语法和 CLI 入口级验证，而非环境行为级回归

## 影响范围

- `algorithms/baseline/` 成为唯一 baseline 代码目录
- 根目录 `baseline/` 被彻底移除
- `classical/` 控制器脚本的模块路径与执行方式更一致
- 快捷脚本与 `WaypointNav` baseline 使用方式更新

## 说明

本次变更没有批量改写历史实验文档或旧变更记录中的 `baselines/...` 示例命令；这些历史文档仍可能保留当时的旧路径表述。当前有效入口以仓库代码和 `algorithms/baseline/README.md` 为准。
