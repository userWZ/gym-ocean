# Method Extraction: ARIS + autoresearch + ResearchClaw

最近复查日期：2026-04-25

## ARIS 提取点

来源：

- https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep
- https://raw.githubusercontent.com/wanshuiyin/Auto-claude-code-research-in-sleep/main/skills/experiment-plan/SKILL.md
- https://raw.githubusercontent.com/wanshuiyin/Auto-claude-code-research-in-sleep/main/skills/experiment-bridge/SKILL.md
- https://raw.githubusercontent.com/wanshuiyin/Auto-claude-code-research-in-sleep/main/skills/experiment-audit/SKILL.md
- https://raw.githubusercontent.com/wanshuiyin/Auto-claude-code-research-in-sleep/main/skills/result-to-claim/SKILL.md

关键经验：

- 实验规划从 claim 开始，而不是从 benchmark 列表开始。
- 默认路线是 sanity → baseline → main → ablation → polish。
- 每个实验块必须说明 claim、任务/数据、对比系统、指标、预算、seed、成功标准、失败解释和论文表图位置。
- experiment bridge 负责把计划变成 argparse、seed、JSON/CSV/logging 都完整的可执行实验。
- experiment bridge 的关键是 `SANITY_FIRST`：先跑最小 sanity，再批量部署，失败时最多自动修复几轮，不把坏代码直接推上 GPU。
- experiment queue 负责多 seed、多配置、阶段依赖、OOM retry、stale session cleanup、wave transition 和状态持久化。
- run-experiment 负责环境探测、本地/远程/Vast/Modal 路由、GPU 空闲检查、代码同步、screen/tmux 启动、日志 tee、W&B 可选注入和成本意识。
- monitor-experiment 负责运行状态、screen hardcopy、JSON/CSV/result 文件收集、W&B 曲线拉取和与正确 baseline 对比。
- training check 在训练过程中检查 loss trend、NaN/Inf、eval metric、LR schedule、梯度、GPU idle/OOM。
- experiment audit 独立检查 fake ground truth、自归一化、phantom results、scope inflation。
- result-to-claim 独立判断结果支持、部分支持还是不支持 claim。
- integration contract 的经验是跨 skill 衔接必须有 activation predicate、canonical helper、
  concrete artifact、visible checklist、backfill path 和 verifier，不能只靠 prose reminder。
- reviewer independence 的经验是 reviewer/subagent 只读 raw artifacts 和路径，不吃执行者总结。
- auto-review-loop 的经验是长循环必须写 `REVIEW_STATE.json`，能从 context compaction / session recovery 中恢复；更强模式需要 reviewer memory 和 adversarial verification。
- watchdog.py 的经验是把 process health 与 training quality 分层：watchdog 连续看 session/GPU/file growth，training-check 周期性看 W&B/log metric 质量。

## karpathy/autoresearch 提取点

来源：

- https://github.com/karpathy/autoresearch
- https://raw.githubusercontent.com/karpathy/autoresearch/master/README.md
- https://raw.githubusercontent.com/karpathy/autoresearch/master/program.md

关键经验：

- 小而真实的训练 harness：固定 evaluator/data/tokenizer，开放 trainer。
- `prepare.py` 不改；`train.py` 是 agent 唯一编辑文件。
- 固定短时间预算和单一主指标，让候选改动可比较。
- baseline first。
- 每轮 candidate：改代码 → commit → 跑训练 → grep metric/VRAM → 写 `results.tsv`。
- 指标改善则保留 commit；否则 reset。
- crash/OOM 也必须记录；简单 typo 可修，根本失败就跳过。
- simplicity 是接受准则：等效指标下更简单可保留；极小提升但复杂度大应拒绝。

## AutoResearchClaw 提取点

来源：

- https://github.com/aiming-lab/AutoResearchClaw
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/config.researchclaw.example.yaml
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/pipeline/stages.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/pipeline/stage_impls/_execution.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/pipeline/experiment_diagnosis.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/pipeline/experiment_repair.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/pipeline/verified_registry.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/experiment/runner.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/experiment/sandbox.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/experiment/validator.py
- https://raw.githubusercontent.com/aiming-lab/AutoResearchClaw/main/researchclaw/experiment/metrics.py

关键经验：

- 大流水线按 stage 显式建模：experiment design、code generation、resource planning、experiment run、iterative refine、result analysis、research decision 分开；每个 stage 有状态、artifact 和 rollback 目标。
- gate stage 只放关键决策点，例如文献筛选、实验设计、质量门；训练自动化不应该每一步都问人，但应在 evaluator、baseline、paper claim 前设 gate。
- config 必须明确区分真实执行与模拟执行：sandbox/docker/ssh_remote 产出真实数据；simulated 只能用于框架调试，不能进入论文或 claim。
- experiment runner 使用 edit → run → metric → keep/discard loop；primary metric 和 metric_direction 是配置的一等字段。
- sandbox 层解析 stdout、structured `results.json` 和 CSV；统一结果容器比临时 grep 更可维护。
- validation 层在运行前做 AST/syntax/security/import 检查，减少把明显坏的生成代码送上 GPU。
- diagnosis 层把失败类型结构化：missing dependency、permission、GPU OOM、time guard、synthetic data fallback、dataset unavailable、code crash、bad hyperparams、identical ablation、insufficient seeds、near-random accuracy。
- repair loop 不从零重写实验，而是根据 diagnosis 生成定向 repair prompt；多轮修复后选择 best summary，但仍保留 repair history。
- verified registry 把实验产生的数字、condition、seed 统计、rounding/percentage variants 注册为可信来源；paper/verdict 只能引用 registry 可追溯数字。
- hardware-aware execution 值得保留，但在 Gym-Ocean 中应映射为本地/远程 GPU、MPS、CPU sanity、VRAM、wall-clock 预算，而不是让模型自行猜测。
- cross-run memory 可以记录 effective hyperparams、architecture、training trick，但必须带 task_type、metric、run_id 和 confidence；不能把 pilot 经验直接变成强 claim。

## Research-Claw 提取点

来源：

- https://github.com/wentorai/Research-Claw
- https://raw.githubusercontent.com/wentorai/Research-Claw/main/README.en.md
- https://raw.githubusercontent.com/wentorai/Research-Claw/main/workspace/.ResearchClaw/AGENTS.md
- https://raw.githubusercontent.com/wentorai/Research-Claw/main/workspace/.ResearchClaw/HEARTBEAT.md
- https://raw.githubusercontent.com/wentorai/Research-Claw/main/docs/04-prompt-design-framework.md
- https://raw.githubusercontent.com/wentorai/Research-Claw/main/extensions/research-claw-core/src/monitor/service.ts

关键经验：

- Research-Claw 更像研究操作系统，不是训练 harness；最值得借鉴的是 local-first、dashboard、task/monitor、workspace git tracking、自动化提醒与 prompt bootstrap 分层。
- skills over raw prompts：把领域流程拆成可发现、可卸载、可组合的 `SKILL.md`，避免一个巨大 AGENTS 文件承载所有训练规则。
- prompt bootstrap 分层：主会话、skills、cron/heartbeat 不应该加载同样上下文；训练监控 heartbeat 只需要状态文件、日志路径、停止准则和当前 run contract。
- monitor 系统把“创建监控、运行监控、历史、报告、上下文”变成工具接口；Gym-Ocean 可以先用文件/heartbeat 轻量实现，再考虑 dashboard。
- 安全经验：workspace 写入边界、危险命令 guard、git 版本历史和 human-in-loop 协议是自动训练的底座；尤其是自动清理、删除 checkpoint、终止远程实例时要有明确规则。

## Gym-Ocean 当前吸收情况

已有：

- `training-contract`：冻结 evaluator、metric、budget、editable tuning surface 和 rollback。
- `training-pilot-search`：baseline first、单假设、短预算、候选提交、results.tsv、keep/fail；executor 只运行已批准候选。
- `training-confirmation`：多 seed/full budget、baseline、main candidate、ablation、simplicity/cost。
- `training-queue`：manifest/state、阶段依赖、OOM retry、expected output。
- `training-monitor`：CONTINUE / WAIT / STOP / INSPECT。
- `training-audit`：完整性审计。
- `training-result-to-claim`：把结果降级成可防守 claim。
- `integration-contract.md` 与 `verify_research_artifacts.py`：把跨 skill evidence gate 机械化。
- subagents 已降级为显式请求时使用的 optional prompt cards。
- 默认由主 Codex 串联 skills 完成 planner、pilot、auditor、monitor、ablation 和 claim judge。

仍可补强：

- `experiment-bridge` 风格的“计划 → 可执行 argparse/config → sanity → 部署 → 初始结果”桥接层。
- 训练前代码/配置 preflight：entrypoint、YAML 覆盖、seed、输出路径、metric key、eval command、结果 JSON schema。
- 训练运行时 watchdog：session alive、GPU util/memory、log heartbeat、expected output growth；与 metric quality monitor 分层。
- 自动失败诊断 taxonomy：OOM、NaN、divergence、idle、stale log、missing result、bad config、eval crash、reward collapse、wrapper mismatch。
- repair policy：只修 setup/pipeline bug；算法候选失败不能随意“修到变好”，除非 contract 允许新的 candidate。
- verified result registry：所有 claim 数字必须能追溯到 result JSON/TSV、seed、commit、config snapshot。
- cross-run lessons：记录“在哪个环境/算法/seed/budget 下有效”，带过期策略和置信度，避免把局部技巧神化。

## 融合原则

- `autoresearch` 的 pilot loop 只负责发现方向。
- ARIS 的 confirmation/audit/result-to-claim 负责把方向升级成可防守证据。
- 固定 evaluator 是训练研究的底线；一旦 eval/data/metric 改变，旧 baseline 必须重跑。
- 每个实验必须能追溯到 commit、命令、seed、metric、日志和结果文件。
- agent 执行者与审计者要拆开；同一个 agent 不应默默合理化自己的结果。
- 自动化程度越高，artifact contract 越要机械化：state JSON、tracker TSV、result JSON、immutable hash、stdout/stderr log、config snapshot 缺一不可。
- 任何 watchdog、queue 或 repair loop 都不能修改 evaluator、metric、data split；它们只能维护训练运行健康。
