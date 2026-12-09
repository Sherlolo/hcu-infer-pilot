import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/one-click-quant/scripts"))
from pair_calibration_answers import paired_answers


class PairedCalibrationTests(unittest.TestCase):
    def test_handles_reordered_teacher_results_and_matches_budgets(self):
        def generate(prompts, max_tokens):
            self.assertEqual(max_tokens, 2)
            return [{"index": 1, "prompt_token_ids": prompts[1], "token_ids": [20]},
                    {"index": 0, "prompt_token_ids": prompts[0], "token_ids": [22, 23, 24]}]

        result = paired_answers([([1], [2, 3, 4]), ([5, 6], [7, 8])], generate, max_answer_tokens=2)
        self.assertEqual(result["pairs"], [
            {"prompt": [1], "original": [2, 3], "bf16": [22, 23]},
            {"prompt": [5, 6], "original": [7], "bf16": [20]},
        ])
        self.assertEqual(result["summary"], {"pairs": 2, "prompt_tokens": 3, "answer_tokens_per_recipe": 3})

    def test_rejects_changed_teacher_prefix(self):
        def generate(prompts, max_tokens):
            return [{"index": 0, "prompt_token_ids": [99], "token_ids": [22]}]

        with self.assertRaisesRegex(ValueError, "different prompt"):
            paired_answers([([1], [2])], generate)


if __name__ == "__main__":
    unittest.main()
