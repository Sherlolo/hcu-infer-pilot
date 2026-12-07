import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "skills/one-click-quant/scripts/report_humaneval_delta.py"


def write_judgments(path, passed):
    with path.open("w", encoding="utf-8") as stream:
        for index in range(164):
            judgment = {"task_id": f"HumanEval/{index}", "passed": index < passed}
            stream.write(json.dumps(judgment) + "\n")


class HumanEvalDeltaTests(unittest.TestCase):
    def test_one_fewer_pass_is_accepted_and_two_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.jsonl"
            candidate = Path(directory) / "candidate.jsonl"
            write_judgments(baseline, 133)
            for passed, exit_code in ((132, 0), (131, 1)):
                with self.subTest(passed=passed):
                    write_judgments(candidate, passed)
                    result = subprocess.run(
                        [sys.executable, str(SCRIPT), "--baseline-results", str(baseline),
                         "--quant-results", str(candidate)],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, exit_code, result.stderr)
                    report = json.loads(result.stdout)
                    self.assertEqual(report["max_drop_percentage_points"], 1)
                    self.assertEqual(report["precision_ok"], exit_code == 0)
