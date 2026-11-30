#!/usr/bin/env python3
"""Compare complete HumanEval pass@1 judgments without executing completions."""

import argparse
import gzip
import json
import sys


TASK_IDS = {"HumanEval/{}".format(index) for index in range(164)}
MAX_DROP_PP = 2


def load_judgments(path):
    judgments = {}
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("{}:{} must contain a JSON object".format(path, line_number))
            task_id = row.get("task_id")
            passed = row.get("passed")
            if not isinstance(task_id, str) or task_id not in TASK_IDS or not isinstance(passed, bool):
                raise ValueError("{}:{} requires an official task_id and boolean passed".format(path, line_number))
            if task_id in judgments:
                raise ValueError("{}:{} duplicate task_id {}".format(path, line_number, task_id))
            judgments[task_id] = passed
    if len(judgments) != len(TASK_IDS):
        raise ValueError("{} contains {}/{} required tasks".format(path, len(judgments), len(TASK_IDS)))
    return judgments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-results", required=True, help="BF16 judgment JSONL or JSONL.gz")
    parser.add_argument("--quant-results", required=True, help="Quantized model judgment JSONL or JSONL.gz")
    args = parser.parse_args()
    try:
        baseline = load_judgments(args.baseline_results)
        quantized = load_judgments(args.quant_results)
    except (OSError, ValueError, EOFError) as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 2

    total = len(TASK_IDS)
    baseline_passed = sum(baseline.values())
    quant_passed = sum(quantized.values())
    delta = quant_passed - baseline_passed
    precision_ok = -delta * 100 <= MAX_DROP_PP * total
    print(json.dumps({
        "total": total,
        "baseline_passed": baseline_passed,
        "quant_passed": quant_passed,
        "baseline_pass_at_1": baseline_passed / total,
        "quant_pass_at_1": quant_passed / total,
        "delta_percentage_points": 100 * delta / total,
        "drop_percentage_points": 100 * max(0, -delta) / total,
        "max_drop_percentage_points": MAX_DROP_PP,
        "precision_ok": precision_ok,
    }, indent=2))
    return 0 if precision_ok else 1


if __name__ == "__main__":
    sys.exit(main())
