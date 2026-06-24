# Arbor / arXiv 2606.11926 调研笔记

调研日期：2026-06-24
调研目标：详细了解 RUC-NLPIR/Arbor 项目及论文 arXiv:2606.11926 的方法、代码结构、实验结论和可借鉴点。

## 关键问题
1. Arbor 项目解决什么问题，核心方法是什么？
2. 论文 arXiv:2606.11926 的贡献、实验设置和主要结果是什么？
3. GitHub 仓库提供了哪些代码、数据、运行方式和当前成熟度？
4. 对 Gym-Ocean / DRL 实验工作流有什么可借鉴之处？

## 发现

（调研中逐步填充）

### 第一轮发现：官方仓库 / arXiv / PyPI

- Arbor 是 RUC-NLPIR 开源的通用自主科研智能体，目标是把长周期优化目标转化为可累积的实验搜索。官方 README 将其定义为：给定 benchmark 和目标后，系统会提出假设、改代码、跑真实实验、从结果中学习，并只保留能在 held-out 数据上站住的改进。来源：GitHub README，访问日期 2026-06-24。
- 论文题目为 *Toward Generalist Autonomous Research via Hypothesis-Tree Refinement*，arXiv:2606.11926，提交日期 2026-06-10，主题分类 cs.CL / cs.AI。来源：arXiv abs 页，访问日期 2026-06-24。
- GitHub API 显示仓库创建于 2026-05-31，默认分支 main，Apache-2.0 许可证；2026-06-24 仍有 push，说明项目仍在快速迭代。来源：GitHub API，访问日期 2026-06-24。
- PyPI 包名为 `arbor-agent`，当前页面显示版本 0.1.2，发布时间 2026-06-22，要求 Python >=3.10，extra 包含 docs 和 mcp。来源：PyPI，访问日期 2026-06-24。

## 来源列表

| 来源 | URL | 发布/更新时间 | 可信度 |
| --- | --- | --- | --- |
| GitHub 仓库 | https://github.com/RUC-NLPIR/Arbor | 2026-06-24 pushed_at（API） | 高 |
| arXiv 摘要页 | https://arxiv.org/abs/2606.11926 | 2026-06-10 submitted | 高 |
| arXiv PDF | https://arxiv.org/pdf/2606.11926 | 2026-06-10 v1 | 高 |
| PyPI | https://pypi.org/project/arbor-agent/ | 2026-06-22 release | 高 |


### 第二轮发现：代码结构 / 运行形态

- Native runtime 是 Python 包 `arbor-agent`，主 CLI 入口 `arbor = arbor.cli.app:main`。`arbor` 无子命令时默认进入 `run`；显式命令包括 `doctor`、`setup`、`quickstart`、`install`、`mcp`、`web`、`idea-check`、`report`、`export`、`replay` 等。来源：`pyproject.toml`、`src/cli/app.py`，访问日期 2026-06-24。
- 代码主体模块：`src/coordinator` 负责假设树、编排、收敛、HITL、worktree/merge 工具；`src/executor` 负责单一假设实现与 dev 实验；`src/core` 提供 Agent、LLM provider、工具、配置；`src/events` 负责事件与统计；`src/mcp` 暴露 keyless deterministic tools；`src/plugins` 含 `mle_kaggle.yaml`；`src/webui` 提供只读监控。来源：本地浅克隆代码，访问日期 2026-06-24。
- Skill suite 包含 11 个 `arbor-*` skill，官方定位为在 Codex/Claude Code 内重建 Arbor 行为；README 明确提示 native CLI 仍是生产级完整 runtime，skill suite 更适合没有 native tools 或希望基于宿主 agent 模型运行的场景。来源：`skills/README.md`，访问日期 2026-06-24。
- 内置 Kaggle/MLE plugin 体现了面向长实验的工程纪律：保护 `data/**` 等路径，要求 `submission.csv`，配置 metric direction、eval command、最长 24h/4h executor 等预算，并强调 baseline、验证协议、plateau recovery、ensemble/finalization buffer。来源：`src/plugins/mle_kaggle.yaml`，访问日期 2026-06-24。

### 阶段摘要（第 1 轮）

Arbor 的核心不是“再做一个 coding agent”，而是给长周期实验优化加一层研究状态机：Coordinator 管全局假设树和 merge/prune/stop；Executor 只在隔离 worktree 实现一个固定假设并用 dev evaluator 给证据；最终通过 held-out gate 决定是否进入 trunk。代码形态上已经包含 CLI、MCP、WebUI、plugin、skill suite 和测试，不只是论文原型。

### 第三轮发现：与 ARIS 的设计差异

- 本仓库文档确认此前参考的 ARIS 是 `wanshuiyin/Auto-claude-code-research-in-sleep`。Gym-Ocean 已从 ARIS 提取过 claim-driven planning、实验桥接、队列、审计、result-to-claim、shared references 和 verifier 思路。来源：`documents/guides/10_training_research_skillpack.md`、`documents/guides/11_drl_research_agent_architecture.md`，访问日期 2026-06-24。
- ARIS 官方自述更强调“methodology, not a platform”：以 Markdown skills 为主，可移植到 Claude Code / Codex / Cursor / Trae / Antigravity / Copilot CLI；ARIS-Code CLI 是增强体验，但方法论中心仍是 skill workflow。来源：ARIS README / AGENT_GUIDE，访问日期 2026-06-24。
- ARIS 的核心治理轴是 `effort` 与 `assurance` 分离。`effort` 控制深度和预算；`assurance` 控制审计是否成为 submission gate。其 audit verdict 为 PASS/WARN/FAIL/BLOCKED/ERROR/NOT_APPLICABLE，并要求 mandatory audits always emit artifact。来源：`skills/shared-references/assurance-contract.md`，访问日期 2026-06-24。
- ARIS 的实验完整性原则是“写实验代码的模型不能判断实验完整性”，重点防 fake ground truth、自归一化、phantom results 和 scope inflation。来源：`skills/shared-references/experiment-integrity.md`，访问日期 2026-06-24。
- Arbor 与 ARIS 的最大差异：Arbor 把优化过程本身建模成 Hypothesis Tree，并以 dev/test gate 决定是否 merge artifact；ARIS 把科研产物质量建模成 claim/evidence/audit chain，并以跨模型审计和 verifier 决定是否 submission-ready。

### 阶段摘要（第 2 轮）

Arbor 更像“可运行的长周期优化器”：树状搜索、隔离 worktree、executor 并行、held-out merge gate 是主体。ARIS 更像“科研生产和审稿操作系统”：skill-first、cross-model review、Research Wiki、assurance verifier、paper/claim/citation/proof 审计是主体。对于 Gym-Ocean，Arbor 适合吸收进 pilot search / 候选优化内循环；ARIS 适合继续用于 confirmation / claim / 论文级审计外循环。
