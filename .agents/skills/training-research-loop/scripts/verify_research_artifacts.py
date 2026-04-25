#!/usr/bin/env python3
"""Verify minimal Gym-Ocean DRL research artifacts before interpretation."""

import argparse
import json
from pathlib import Path


BASE_REQUIRED = [
    "RUN_CONTEXT.json",
    "METHOD_CONTEXT.json",
    "ENV_DEPENDENCIES.json",
    "TRAINING_CONTRACT.md",
]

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
    "commit",
    "config_hash",
]


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def has_any(run_dir, candidates):
    return [path for path in candidates if (run_dir / path).exists()]


def validate_jsonl(path):
    records = []
    failures = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            failures.append("{}:{} invalid jsonl: {}".format(path, line_no, exc))
            continue
        missing = [key for key in VERIFIED_REQUIRED_KEYS if key not in record]
        if missing:
            failures.append("{}:{} missing keys: {}".format(path, line_no, ",".join(missing)))
        records.append(record)
    return records, failures


def verify(run_dir, mode):
    failures = []
    warnings = []
    details = {"mode": mode, "run_dir": str(run_dir)}

    for rel_path in BASE_REQUIRED:
        if not (run_dir / rel_path).exists():
            failures.append("missing required file: {}".format(rel_path))

    env_path = run_dir / "ENV_DEPENDENCIES.json"
    env_data = None
    if env_path.exists():
        try:
            env_data = read_json(env_path)
        except json.JSONDecodeError as exc:
            failures.append("ENV_DEPENDENCIES.json is invalid JSON: {}".format(exc))
        else:
            missing = [key for key in ENV_REQUIRED_KEYS if key not in env_data]
            if missing:
                failures.append("ENV_DEPENDENCIES.json missing keys: {}".format(",".join(missing)))
            verdict = env_data.get("validation_verdict")
            details["validation_verdict"] = verdict
            if mode in ("confirmation", "claim") and verdict in ("failed", "exploratory_only"):
                failures.append(
                    "validation_verdict={} cannot support mode={}".format(verdict, mode)
                )
            elif verdict in ("failed", "exploratory_only"):
                warnings.append("validation_verdict={} limits results to exploratory use".format(verdict))

    if mode in ("confirmation", "claim"):
        if not (run_dir / "metrics" / "results_summary.json").exists():
            failures.append("missing metrics/results_summary.json")
        if not has_any(run_dir, ["evaluations", "evaluation", "eval"]):
            warnings.append("no evaluations/ directory found; episode evidence may be missing")

    if mode == "claim":
        audit_paths = has_any(
            run_dir,
            [
                "audit/EXPERIMENT_AUDIT.md",
                "audit/EXPERIMENT_AUDIT.json",
                "EXPERIMENT_AUDIT.md",
                "EXPERIMENT_AUDIT.json",
            ],
        )
        if not audit_paths:
            failures.append("missing experiment audit artifact")

        verified_path = run_dir / "verified_results.jsonl"
        if not verified_path.exists():
            failures.append("missing verified_results.jsonl")
        else:
            records, jsonl_failures = validate_jsonl(verified_path)
            failures.extend(jsonl_failures)
            if not records:
                failures.append("verified_results.jsonl is empty")
            for record in records:
                source = record.get("source_file")
                if source and not (run_dir / source).exists():
                    warnings.append("verified result source_file not found under run_dir: {}".format(source))
            details["verified_result_count"] = len(records)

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
    parser.add_argument("--mode", choices=["pilot", "confirmation", "claim"], default="pilot")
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
