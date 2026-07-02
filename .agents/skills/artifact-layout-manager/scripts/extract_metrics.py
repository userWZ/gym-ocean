#!/usr/bin/env python3
"""Extract metrics from a training log with regexes."""

import argparse
import json
import re
from pathlib import Path


def extract(pattern, text):
    if not pattern:
        return None
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if not matches:
        return None
    value = matches[-1]
    if isinstance(value, tuple):
        value = value[0]
    try:
        return float(value)
    except ValueError:
        return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--metric-name", required=True)
    parser.add_argument("--metric-regex", required=True)
    parser.add_argument("--memory-regex")
    parser.add_argument("--secondary-regex", action="append", default=[])
    parser.add_argument("--json-out")
    args = parser.parse_args()

    log_path = Path(args.log)
    text = log_path.read_text(errors="replace")
    metric = extract(args.metric_regex, text)
    memory = extract(args.memory_regex, text)

    result = {
        "log": str(log_path),
        "metric_name": args.metric_name,
        "metric": metric,
        "memory": memory,
        "crashed": metric is None,
        "secondary": {},
    }

    for item in args.secondary_regex:
        if "=" not in item:
            raise SystemExit("--secondary-regex must be name=regex, got {!r}".format(item))
        name, regex = item.split("=", 1)
        result["secondary"][name] = extract(regex, text)

    out = json.dumps(result, indent=2, sort_keys=True)
    print(out)
    if args.json_out:
        Path(args.json_out).write_text(out + "\n")


if __name__ == "__main__":
    main()
