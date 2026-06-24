#!/usr/bin/env python3
"""Check immutable file hashes listed in TRAINING_CONTRACT.md.

The contract table is expected to contain rows like:

| path/to/file.py | reason | <sha256> |
"""

import argparse
import hashlib
import re
from pathlib import Path


ROW_RE = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*([a-fA-F0-9]{32,128})\s*\|\s*$")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contract", default="TRAINING_CONTRACT.md")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root)
    contract = Path(args.contract)
    if not contract.exists():
        raise SystemExit("Missing contract: {}".format(contract))

    mismatches = []
    checked = 0
    for line in contract.read_text(errors="replace").splitlines():
        match = ROW_RE.match(line)
        if not match:
            continue
        path_s, _reason, expected = [x.strip() for x in match.groups()]
        if path_s.lower() == "path" or set(expected) == {"-"}:
            continue
        path = (root / path_s).resolve()
        if not path.exists():
            mismatches.append((path_s, expected, "MISSING"))
            continue
        actual = sha256(path)
        checked += 1
        if actual.lower() != expected.lower():
            mismatches.append((path_s, expected, actual))

    print("checked={}".format(checked))
    if mismatches:
        print("MISMATCHES:")
        for path, expected, actual in mismatches:
            print("{}\n  expected: {}\n  actual:   {}".format(path, expected, actual))
        raise SystemExit(1)
    print("all immutable hashes match")


if __name__ == "__main__":
    main()
