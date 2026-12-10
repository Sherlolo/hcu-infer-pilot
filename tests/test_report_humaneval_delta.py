import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "skills/one-click-quant/scripts/report_humaneval_delta.py"


def write_reviews(path, passed, *, prompt="matching prompt", legacy=False):
    with path.open("w", encoding="utf-8") as stream:
        for index in range(164):
            task_id = f"HumanEval/{index}"
            review = {"task_id": task_id, "passed": index < passed} if legacy else {
                "sample_score": {
                    "sample_metadata": {"task_id": task_id, "prompt": prompt},
                    "generation_index": 0,
                    "score": {"status": "success", "value": {"acc": index < passed}},
                },
            }
            stream.write(json.dumps(review) + "\n")


class HumanEvalDeltaTests(unittest.TestCase):
    def compare(self, baseline, candidate):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--baseline-reviews", str(baseline),
             "--quant-reviews", str(candidate)],
            capture_output=True, text=True,
        )

    def test_one_fewer_pass_is_accepted_and_two_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.jsonl"
            candidate = Path(directory) / "candidate.jsonl"
            write_reviews(baseline, 133)
            for passed, exit_code in ((132, 0), (131, 1)):
                with self.subTest(passed=passed):
                    write_reviews(candidate, passed)
                    result = self.compare(baseline, candidate)
                    self.assertEqual(result.returncode, exit_code, result.stderr)
                    report = json.loads(result.stdout)
                    self.assertEqual(report["max_drop_percentage_points"], 1)
                    self.assertEqual(report["precision_ok"], exit_code == 0)

    def test_rejects_legacy_judgments_and_different_task_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline = Path(directory) / "baseline.jsonl"
            candidate = Path(directory) / "candidate.jsonl"
            write_reviews(baseline, 133)
            write_reviews(candidate, 132, legacy=True)
            self.assertEqual(self.compare(baseline, candidate).returncode, 2)
            write_reviews(candidate, 132, prompt="different prompt")
            self.assertEqual(self.compare(baseline, candidate).returncode, 2)
