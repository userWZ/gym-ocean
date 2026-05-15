---
title: Gym-Ocean Shared Skill References
version: 1.0.0
created: 2026-05-13
updated: 2026-05-13
author: Wang Zihao
status: draft
---

# Gym-Ocean Shared Skill References

本目录是 Gym-Ocean DRL 实验体系的 **single source of truth**:
artifact layout、verdict 词表、failure taxonomy 和 WRITE_SET policy 的规范定义。

所有 `.agents/skills/*/SKILL.md`、`documents/guides/10-13` 和 `AGENTS.md`
都应通过 `Canonical source:` 链接指向本目录,不再 inline 复述完整规则。

## 文件

| 文件 | 内容 |
| --- | --- |
| `artifact-layout.md` | 环境验证 / 训练 run 的强制目录树与门槛 |
| `verdicts.md` | env validation / monitor / audit / claim 四类 verdict 词表 |
| `failure-taxonomy.md` | 五类失败定义与默认动作 |
| `write-set-policy.md` | Plan / Dry Run / Execute 三档 + WRITE_SET 规则 + 默认禁止产物 |

## 使用

读 SKILL.md 或 guide 时,如果看到:

```text
> Canonical source: .agents/skills/_shared/artifact-layout.md
```

优先读 shared reference 取最新规则。SKILL.md 中保留的章节是快速预览,
**真值以 shared reference 为准**。

## 更新规则

- 改动这里的任何文件必须更新 `version` 与 `updated`。
- 重命名字段或新增 verdict 必须同步刷新对应 verifier(`verify_research_artifacts.py`、
  `check_immutable_hashes.py` 等),并在 `documents/changelog/` 记录。
- 不要在 SKILL.md 或 guide 中重复写一份"自己的版本"——发现不一致时,以本目录为准。
