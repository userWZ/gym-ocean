#!/usr/bin/env python3
"""Verify minimal Gym-Ocean DRL research artifacts before interpretation.

支持五档 ``--mode``：

- ``quickrun``     探索性快速 run，只要求 ``RUN_CONTEXT.json`` + ``index.json``，
                   并且 ``RUN_CONTEXT.json.mode`` 必须为 ``exploratory_quickrun``。
                   禁止出现 ``verified_results.jsonl``（非空）、``claims/CLAIMS_FROM_RESULTS.md``
                   或 ``reports/AUTOMATION_STATE.json``——否则该 run 已经超出 quickrun 边界。
- ``pilot``        pilot search 阶段：preset / commands / config snapshots / contract /
                   plan / queue / metrics / monitor 已就绪，但还不要求 verified_results 与
                   automation_state，避免误把 pilot 当 claim。
- ``confirmation`` 在 pilot 基础上要求：``metrics/results_summary.json`` 为 evaluate.py 产出
                   （``status == 'evaluated'`` 且 results/summary 非空）、``evaluations/`` 非空、
                   ``ENV_DEPENDENCIES.json`` 有真实 env-validation verdict + id（非 train 占位），
                   以及 ``seeds_summary.json`` 且 ``n_seeds >= 3``（不能靠单/少 seed 下结论）。
- ``claim``        在 confirmation 基础上额外要求 audit、``verified_results.jsonl`` 非空、
                   ``claims/CLAIMS_FROM_RESULTS.md`` 已写、audit verdict 非 FAIL/BLOCKED，
                   且 registry 记录可用 ``source_file`` + ``source_json_path`` 追溯到字段。
- ``automation``   只读检查 automation 监控状态，不要求训练 artifact 全部就绪；
                   ``reports/AUTOMATION_STATE.json`` 必有 schema key，且
                   ``consecutive_failures < 3``。

退出码：``status == "FAIL"`` 时退出码为 1，可被 shell pipeline 直接卡断。
"""

import argparse
import json
from pathlib import Path


# ----- 各 mode 的最低 artifact 集合 -----

QUICKRUN_REQUIRED_FILES = [
    "RUN_CONTEXT.json",
    "index.json",
]

PILOT_REQUIRED_FILES = [
    "RUN_NOTE.md",
    "commands.sh",
    "metrics.json",
    "RUN_CONTEXT.json",
    "METHOD_CONTEXT.json",
    "ENV_DEPENDENCIES.json",
    "TRAINING_CONTRACT.md",
    "config/algorithm.yaml",
    "config/env_preset.yaml",
    "config/resolved_env.yaml",
    "config/cli_overrides.yaml",
    "config/config_sources.md",
    "metrics/results_summary.json",
    "reports/TRAINING_MONITOR.md",
    "index.json",
]

PILOT_REQUIRED_DIRS = [
    "config",
    "remote_runs",
    "evaluations",
    "metrics",
    "reports",
]

# confirmation/claim 才要求的多 seed 聚合产物。
CONFIRMATION_EXTRA_FILES = [
    "seeds_summary.json",
]

# 可靠结论所需最小 seed 数（与 AGENTS.md / aggregate_seeds.py 对齐）。
MIN_SEEDS_FOR_CONCLUSION = 3

CONFIRMATION_REQUIRED_DIRS = PILOT_REQUIRED_DIRS

CLAIM_EXTRA_FILES = [
    "audit/EXPERIMENT_AUDIT.json",
    "verified_results.jsonl",
    "claims/CLAIMS_FROM_RESULTS.md",
]

CLAIM_REQUIRED_DIRS = PILOT_REQUIRED_DIRS + ["audit", "claims"]

AUTOMATION_REQUIRED_FILES = [
    "RUN_CONTEXT.json",
    "reports/TRAINING_MONITOR.md",
    "reports/AUTOMATION_STATE.json",
    "index.json",
]

AUTOMATION_REQUIRED_DIRS = ["reports"]


# ----- 字段约束 -----

ENV_REQUIRED_KEYS = [
    "env_validation_id",
    "validation_verdict",
    "scenario",
    "config_hashes",
]

VERIFIED_REQUIRED_KEYS = [
    "id",
    "run_id",
    "metric",
    "value",
    "source_file",
    "source_json_path",
    "commit",
    "config_hash",
    "env_validation_id",
]

VERIFIED_RECOMMENDED_KEYS = [
    "seed",
    "algo",
    "scenario",
    "direction",
    "verified_at",
]

AUTOMATION_STATE_REQUIRED_KEYS = [
    "run_id",
    "automation_kind",
    "last_check_at",
    "consecutive_failures",
    "last_decision",
]


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def artifact_path(run_dir, rel_path):
    path = Path(rel_path)
    if path.is_absolute() or ".." in path.parts:
        return None
    return run_dir / path


def read_run_context(run_dir, failures):
    path = run_dir / "RUN_CONTEXT.json"
    if not path.exists():
        return None
    try:
        return read_json(path)
    except json.JSONDecodeError as exc:
        failures.append("RUN_CONTEXT.json invalid JSON: {}".format(exc))
        return None


def check_files(run_dir, required, failures):
    for rel in required:
        if not (run_dir / rel).exists():
            failures.append("missing required file: {}".format(rel))


def check_dirs(run_dir, required, failures):
    for rel in required:
        if not (run_dir / rel).is_dir():
            failures.append("missing required directory: {}".format(rel))


def validate_jsonl(path):
    records, failures, warnings = [], [], []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            failures.append("{}:{} invalid jsonl: {}".format(path, line_no, exc))
            continue
        missing = [k for k in VERIFIED_REQUIRED_KEYS if k not in record]
        if missing:
            failures.append(
                "{}:{} missing required keys: {}".format(path, line_no, ",".join(missing))
            )
        soft_missing = [k for k in VERIFIED_RECOMMENDED_KEYS if k not in record]
        if soft_missing:
            warnings.append(
                "{}:{} missing recommended keys: {}".format(
                    path, line_no, ",".join(soft_missing)
                )
            )
        records.append(record)
    return records, failures, warnings


def _read_json_path_key(expression, pos):
    start = pos
    while pos < len(expression) and expression[pos] not in ".[":
        pos += 1
    if pos == start:
        raise ValueError("empty key in JSONPath")
    return expression[start:pos], pos


def _parse_filter_selector(selector):
    text = selector.strip()
    if not text.startswith("?"):
        return None
    text = text[1:].strip()
    if text.startswith("(") and text.endswith(")"):
        text = text[1:-1].strip()
    if text.startswith("@."):
        text = text[2:].strip()
    for op in ("==", "="):
        if op in text:
            key, value = text.split(op, 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
                value = value[1:-1]
            if key:
                return key, value
    return None


def resolve_json_path(data, expression):
    if not isinstance(expression, str) or not expression.startswith("$"):
        raise ValueError("JSONPath must start with '$'")
    current = [data]
    pos = 1
    while pos < len(expression):
        char = expression[pos]
        if char == ".":
            key, pos = _read_json_path_key(expression, pos + 1)
            next_values = []
            for item in current:
                if isinstance(item, dict) and key in item:
                    next_values.append(item[key])
            current = next_values
        elif char == "[":
            end = expression.find("]", pos)
            if end == -1:
                raise ValueError("unterminated JSONPath selector")
            selector = expression[pos + 1 : end].strip()
            next_values = []
            if selector.isdigit() or (
                selector.startswith("-") and selector[1:].isdigit()
            ):
                index = int(selector)
                for item in current:
                    if isinstance(item, list):
                        try:
                            next_values.append(item[index])
                        except IndexError:
                            pass
            else:
                filter_selector = _parse_filter_selector(selector)
                if not filter_selector:
                    raise ValueError("unsupported JSONPath selector: [{}]".format(selector))
                key, expected = filter_selector
                for item in current:
                    if isinstance(item, list):
                        next_values.extend(
                            element
                            for element in item
                            if isinstance(element, dict)
                            and str(element.get(key)) == expected
                        )
            current = next_values
            pos = end + 1
        else:
            raise ValueError("unsupported JSONPath syntax at position {}".format(pos))
    return current


def value_matches(actual, expected):
    if isinstance(actual, bool) or isinstance(expected, bool):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return abs(float(actual) - float(expected)) <= 1e-9
    return actual == expected


def verify_env_dependencies(run_dir, mode, failures, warnings, details):
    if mode == "quickrun":
        return
    env_path = run_dir / "ENV_DEPENDENCIES.json"
    if not env_path.exists():
        return
    try:
        env_data = read_json(env_path)
    except json.JSONDecodeError as exc:
        failures.append("ENV_DEPENDENCIES.json invalid JSON: {}".format(exc))
        return
    missing = [k for k in ENV_REQUIRED_KEYS if k not in env_data]
    if missing:
        failures.append(
            "ENV_DEPENDENCIES.json missing keys: {}".format(",".join(missing))
        )
    verdict = env_data.get("validation_verdict")
    env_val_id = env_data.get("env_validation_id")
    details["validation_verdict"] = verdict
    details["env_validation_id"] = env_val_id
    blocking_verdicts = ("failed", "exploratory_only")
    placeholder_verdicts = ("unverified_by_train_script", "unverified", "", None)
    placeholder_ids = ("unverified", "", None)
    if mode in ("confirmation", "claim"):
        if verdict in blocking_verdicts:
            failures.append(
                "validation_verdict={} cannot support mode={}".format(verdict, mode)
            )
        elif verdict in placeholder_verdicts:
            failures.append(
                "validation_verdict={!r} is a train-script placeholder; mode={} requires a real "
                "env-validation verdict (run env-validation skill first)".format(verdict, mode)
            )
        if env_val_id in placeholder_ids:
            failures.append(
                "env_validation_id={!r} is a placeholder; mode={} requires a real "
                "env_validation_id".format(env_val_id, mode)
            )
    else:
        if verdict in blocking_verdicts:
            warnings.append(
                "validation_verdict={} limits results to exploratory use".format(verdict)
            )
        elif verdict in placeholder_verdicts:
            warnings.append(
                "validation_verdict is a train-script placeholder; fine for pilot/daily, "
                "must be upgraded before confirmation/claim"
            )


def verify_quickrun_constraints(run_dir, failures, warnings, details):
    ctx = read_run_context(run_dir, failures)
    if ctx is not None:
        mode_field = ctx.get("mode")
        details["run_context_mode"] = mode_field
        if mode_field != "exploratory_quickrun":
            failures.append(
                "quickrun verifier requires RUN_CONTEXT.json.mode == 'exploratory_quickrun', "
                "got: {!r}".format(mode_field)
            )

    verified_path = run_dir / "verified_results.jsonl"
    if verified_path.exists() and verified_path.read_text(encoding="utf-8").strip():
        failures.append(
            "quickrun run must not have non-empty verified_results.jsonl; "
            "promote to pilot/confirmation/claim first"
        )

    forbidden = [
        "claims/CLAIMS_FROM_RESULTS.md",
        "reports/AUTOMATION_STATE.json",
    ]
    for rel in forbidden:
        if (run_dir / rel).exists():
            failures.append(
                "quickrun run must not have {}; remove it or promote run to higher mode".format(rel)
            )


def verify_not_quickrun_mode(run_dir, mode, failures, details):
    ctx = read_run_context(run_dir, failures)
    if ctx is None:
        return
    mode_field = ctx.get("mode")
    details["run_context_mode"] = mode_field
    if mode_field == "exploratory_quickrun":
        failures.append(
            "RUN_CONTEXT.json.mode is exploratory_quickrun; promote the run before --mode {}".format(
                mode
            )
        )


def verify_metrics_status(run_dir, mode, failures, warnings):
    if mode not in ("confirmation", "claim"):
        return
    p = run_dir / "metrics" / "results_summary.json"
    if not p.exists():
        failures.append(
            "metrics/results_summary.json missing; run evaluate.py before {}".format(mode)
        )
        return
    try:
        data = read_json(p)
    except json.JSONDecodeError as exc:
        failures.append("metrics/results_summary.json invalid JSON: {}".format(exc))
        return
    status = data.get("status")
    if status != "evaluated":
        failures.append(
            "metrics/results_summary.json status={!r}; mode={} requires evaluate.py output "
            "(status='evaluated'), a training-only stub cannot pass".format(status, mode)
        )
    if not data.get("results") and not data.get("summary"):
        failures.append(
            "metrics/results_summary.json has empty results/summary; episode evidence is "
            "required for {}".format(mode)
        )
    evaluations_dir = run_dir / "evaluations"
    if evaluations_dir.is_dir() and not any(evaluations_dir.iterdir()):
        failures.append("evaluations/ is empty; episode evidence is required for {}".format(mode))


def verify_seeds_summary(run_dir, mode, failures, warnings, details):
    if mode not in ("confirmation", "claim"):
        return
    p = run_dir / "seeds_summary.json"
    if not p.exists():
        # 缺失已由 CONFIRMATION_EXTRA_FILES 的 check_files 报告，这里不重复。
        return
    try:
        data = read_json(p)
    except json.JSONDecodeError as exc:
        failures.append("seeds_summary.json invalid JSON: {}".format(exc))
        return
    n_seeds = data.get("n_seeds")
    details["n_seeds"] = n_seeds
    insufficient = data.get("insufficient_seeds") is True or (
        isinstance(n_seeds, int) and n_seeds < MIN_SEEDS_FOR_CONCLUSION
    )
    if insufficient:
        failures.append(
            "seeds_summary.json n_seeds={} < {}; single/insufficient seeds cannot support {}".format(
                n_seeds, MIN_SEEDS_FOR_CONCLUSION, mode
            )
        )
    if not data.get("overall"):
        failures.append(
            "seeds_summary.json has empty overall aggregation; run evaluate.py per seed first"
        )


def verify_audit_for_claim(run_dir, failures, warnings, details):
    json_path = run_dir / "audit" / "EXPERIMENT_AUDIT.json"
    md_path = run_dir / "audit" / "EXPERIMENT_AUDIT.md"
    if not json_path.exists():
        failures.append("missing audit/EXPERIMENT_AUDIT.json")
    else:
        try:
            data = read_json(json_path)
        except json.JSONDecodeError as exc:
            failures.append("audit/EXPERIMENT_AUDIT.json invalid JSON: {}".format(exc))
        else:
            verdict = str(data.get("verdict", "")).upper()
            details["audit_verdict"] = verdict
            if verdict in ("FAIL", "FAILED", "BLOCKED", "REJECTED"):
                failures.append("audit verdict cannot support claim: {}".format(verdict))
            elif verdict not in ("PASS", "WARN", "PASS_WITH_WARNINGS"):
                warnings.append(
                    "audit verdict is not a recognized PASS/WARN value: {}".format(verdict)
                )
    if not md_path.exists():
        warnings.append("missing audit/EXPERIMENT_AUDIT.md (recommended)")


def verify_verified_results(run_dir, failures, warnings, details):
    p = run_dir / "verified_results.jsonl"
    if not p.exists():
        return
    records, fail_lines, warn_lines = validate_jsonl(p)
    failures.extend(fail_lines)
    warnings.extend(warn_lines)
    if not records:
        failures.append("verified_results.jsonl is empty; cannot claim")
    for record_no, record in enumerate(records, 1):
        src = record.get("source_file")
        source_json_path = record.get("source_json_path")
        source_path = artifact_path(run_dir, src) if src else None
        if src and source_path is None:
            failures.append(
                "verified_results.jsonl record {} has unsafe source_file: {}".format(
                    record_no, src
                )
            )
            continue
        if src and not source_path.exists():
            failures.append(
                "verified result source_file not found under run_dir: {}".format(src)
            )
            continue
        if not source_json_path or not src:
            continue
        try:
            source_data = read_json(source_path)
        except json.JSONDecodeError as exc:
            failures.append(
                "verified result source_file is invalid JSON ({}): {}".format(src, exc)
            )
            continue
        try:
            resolved = resolve_json_path(source_data, source_json_path)
        except ValueError as exc:
            failures.append(
                "verified result source_json_path invalid for {}: {}".format(src, exc)
            )
            continue
        if not resolved:
            failures.append(
                "verified result source_json_path resolved no value: {} {}".format(
                    src, source_json_path
                )
            )
            continue
        expected = record.get("value")
        if not any(value_matches(value, expected) for value in resolved):
            failures.append(
                "verified result value does not match source_json_path: {} {} expected={!r} resolved={!r}".format(
                    src, source_json_path, expected, resolved
                )
            )
    details["verified_result_count"] = len(records)


def verify_automation_state(run_dir, failures, warnings, details):
    p = run_dir / "reports" / "AUTOMATION_STATE.json"
    if not p.exists():
        return
    try:
        data = read_json(p)
    except json.JSONDecodeError as exc:
        failures.append("reports/AUTOMATION_STATE.json invalid JSON: {}".format(exc))
        return
    missing = [k for k in AUTOMATION_STATE_REQUIRED_KEYS if k not in data]
    if missing:
        failures.append(
            "reports/AUTOMATION_STATE.json missing keys: {}".format(",".join(missing))
        )
    cf = data.get("consecutive_failures")
    if isinstance(cf, int) and cf >= 3:
        failures.append(
            "automation has consecutive_failures={} (>=3); should be paused or closed".format(cf)
        )
    blocked = data.get("blocked_reason")
    if blocked:
        warnings.append("automation reports blocked_reason={}".format(blocked))
    details["automation_last_decision"] = data.get("last_decision")
    details["automation_consecutive_failures"] = cf


def verify(run_dir, mode):
    failures, warnings = [], []
    details = {"mode": mode, "run_dir": str(run_dir)}

    if mode == "quickrun":
        check_files(run_dir, QUICKRUN_REQUIRED_FILES, failures)
        verify_quickrun_constraints(run_dir, failures, warnings, details)
    elif mode == "pilot":
        check_files(run_dir, PILOT_REQUIRED_FILES, failures)
        check_dirs(run_dir, PILOT_REQUIRED_DIRS, failures)
        verify_not_quickrun_mode(run_dir, mode, failures, details)
        verify_env_dependencies(run_dir, mode, failures, warnings, details)
    elif mode == "confirmation":
        check_files(run_dir, PILOT_REQUIRED_FILES + CONFIRMATION_EXTRA_FILES, failures)
        check_dirs(run_dir, CONFIRMATION_REQUIRED_DIRS, failures)
        verify_not_quickrun_mode(run_dir, mode, failures, details)
        verify_env_dependencies(run_dir, mode, failures, warnings, details)
        verify_metrics_status(run_dir, mode, failures, warnings)
        verify_seeds_summary(run_dir, mode, failures, warnings, details)
    elif mode == "claim":
        check_files(
            run_dir,
            PILOT_REQUIRED_FILES + CONFIRMATION_EXTRA_FILES + CLAIM_EXTRA_FILES,
            failures,
        )
        check_dirs(run_dir, CLAIM_REQUIRED_DIRS, failures)
        verify_not_quickrun_mode(run_dir, mode, failures, details)
        verify_env_dependencies(run_dir, mode, failures, warnings, details)
        verify_metrics_status(run_dir, mode, failures, warnings)
        verify_seeds_summary(run_dir, mode, failures, warnings, details)
        verify_audit_for_claim(run_dir, failures, warnings, details)
        verify_verified_results(run_dir, failures, warnings, details)
    elif mode == "automation":
        check_files(run_dir, AUTOMATION_REQUIRED_FILES, failures)
        check_dirs(run_dir, AUTOMATION_REQUIRED_DIRS, failures)
        verify_not_quickrun_mode(run_dir, mode, failures, details)
        verify_automation_state(run_dir, failures, warnings, details)
    else:
        failures.append("unknown mode: {}".format(mode))

    status = "FAIL" if failures else ("WARN" if warnings else "PASS")
    return {
        "status": status,
        "failures": failures,
        "warnings": warnings,
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--mode",
        choices=["quickrun", "pilot", "confirmation", "claim", "automation"],
        default="pilot",
    )
    parser.add_argument("--json-out")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit("Missing run dir: {}".format(run_dir))

    result = verify(run_dir, args.mode)
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    if result["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
