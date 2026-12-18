import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "skills/one-click-quant/scripts/prune_quant_candidates.py"


class PruneQuantCandidatesTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name) / "run"
        self.root = self.workspace / "models"
        self.views = self.workspace / "views"
        self.best = self.root / "best"
        self.retired = self.root / "retired"
        self.best.mkdir(parents=True)
        self.retired.mkdir()
        self.views.mkdir()
        self.best_weights = self.best / "model.safetensors"
        self.best_weights.write_bytes(b"best")
        self.retired_weights = self.retired / "model.safetensors"
        self.retired_weights.write_bytes(b"retired")
        self.retired_view = self.views / "retired"
        self.retired_view.mkdir()
        (self.retired_view / "model.safetensors").symlink_to(self.retired_weights)
        self.log = self.workspace / "eval.json"
        self.log.write_text("{}")

    def cleanup(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--workspace", str(self.workspace),
             "--candidate-root", str(self.root), "--candidate-root", str(self.views),
             "--keep", str(self.best), *map(str, args)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
        )

    def test_removes_explicit_artifacts_and_can_be_retried(self):
        shared_link = self.views / "retired-alias"
        shared_link.symlink_to(self.best, target_is_directory=True)
        args = ("--discard", self.retired, "--discard", self.retired_view, "--discard", shared_link)
        preview = self.cleanup(*args, "--dry-run")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        self.assertTrue(self.retired_weights.is_file())
        for expected in ("removed", "already_absent"):
            result = self.cleanup(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([json.loads(row)["status"] for row in result.stdout.splitlines()], [expected] * 3)
            self.assertFalse(self.retired.exists())
            self.assertFalse(self.retired_view.exists())
            self.assertFalse(shared_link.is_symlink())
            self.assertEqual(self.best_weights.read_bytes(), b"best")
            self.assertEqual(self.log.read_text(), "{}")

    def test_refuses_to_remove_weights_referenced_by_kept_view(self):
        best_view = self.views / "best"
        best_view.mkdir()
        (best_view / "inherited.safetensors").symlink_to(self.retired_weights)
        result = self.cleanup("--keep", best_view, "--discard", self.retired_view, "--discard", self.retired)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("retained candidate or its weights", result.stderr)
        self.assertTrue(self.retired_view.is_dir())
        self.assertTrue(self.retired_weights.is_file())

    def test_validates_all_paths_before_deletion(self):
        for invalid in (self.best, self.root, self.log):
            with self.subTest(path=invalid):
                result = self.cleanup("--discard", self.retired, "--discard", invalid)
                self.assertNotEqual(result.returncode, 0)
                self.assertTrue(self.retired_weights.is_file())


if __name__ == "__main__":
    unittest.main()
