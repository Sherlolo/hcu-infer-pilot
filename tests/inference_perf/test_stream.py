"""Offline tests for IFB streaming and workload generation. No live model or network."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
import bench_stream as bench
import make_prompts


def response(*events, done=True):
    data = "".join("data: " + json.dumps({"meta_info": e}) + "\n\n" for e in events)
    if done:
        data += "data: [DONE]\n\n"
    return io.BytesIO(data.encode())


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(input_len=4, output_len=3, waves=5, timeout=60, url="http://localhost")
        self.first = dict(prompt_tokens=4, completion_tokens=1)
        self.last = dict(completion_tokens=3, cached_tokens=1, finish_reason={"type": "length"})

    def run_request(self, *events, done=True):
        with patch.object(bench.urllib.request, "urlopen", return_value=response(*events, done=done)), \
             patch.object(bench.time, "monotonic", side_effect=[0, 0.1, 0.2, 1, 1.1]):
            return bench.request_one(self.args, [1, 2, 3, 4])

    def test_metrics(self):
        record = self.run_request(self.first, self.last)
        self.assertTrue(record["ok"])
        self.args.waves = 1
        row = bench.summarize(self.args, [record], 1)
        self.assertEqual(row["mean_ttft"], 100)
        self.assertEqual(row["mean_tpot"], 50)
        self.assertEqual(row["cache_hit"], 0.25)
        self.assertEqual(row["input_new"], 3)
        self.assertEqual(row["total_tps"], 7)
        self.assertEqual(row["peak_tps"], 3)
        self.assertEqual(row["avg_concurrency"], 1)

    def test_token_weighted_acceptance(self):
        a = self.run_request(self.first, dict(self.last, spec_num_correct_drafts=1,
                                             spec_num_proposed_drafts=1, spec_verify_ct=2))
        b = self.run_request(self.first, dict(self.last, spec_num_correct_drafts=1,
                                             spec_num_proposed_drafts=3, spec_verify_ct=2))
        self.assertEqual(bench.summarize(self.args, [a, b], 2)["acceptance"], "50.00% / 1.500")

    def test_invalid_stream_is_not_successful(self):
        for changes in ({"finish_reason": {"type": "abort"}}, {"finish_reason": "error"},
                        {"completion_tokens": 2}, {"completion_tokens": 4}, {"prompt_tokens": 7},
                        {"cached_tokens": True}, {"cached_tokens": 5}, {"spec_num_proposed_drafts": 3,
                        "spec_num_correct_drafts": 9}, {"spec_num_proposed_drafts": -1}):
            with self.subTest(changes=changes):
                self.assertFalse(self.run_request(self.first, dict(self.last, **changes))["ok"])
        self.assertFalse(self.run_request(self.first, self.last, {"completion_tokens": 2})["ok"])
        self.assertFalse(self.run_request(self.first, dict(self.last, finish_reason=None), done=False)["ok"])
        self.assertFalse(self.run_request(self.first, dict(self.last, finish_reason="abort"), done=False)["ok"])

    def test_partial_cache_and_buffered_samples_do_not_fake_metrics(self):
        normal = self.run_request(self.first, self.last)
        for buffered in (self.run_request(dict(self.last, prompt_tokens=4, cached_tokens=None)),
                         self.run_request(dict(self.first, completion_tokens=2), dict(self.last, cached_tokens=None))):
            self.assertTrue(buffered["ok"])
            row = bench.summarize(self.args, [normal, buffered], 2)
            for key in ("cache_hit", "input_new", "mean_tpot", "p99_tpot"):
                self.assertNotIn(key, row)
            self.assertIn("TPOT", row["note"])


class WorkloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.prompts = self.tmp / "prompts.jsonl"
        self.out = self.tmp / "run"

    def generate(self, path, *args):
        tokenizer = SimpleNamespace(get_vocab=lambda: {str(i): i for i in range(32)}, all_special_ids=[0])
        fake = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer))
        argv = ["make_prompts", "--length", "4", "--count", "15", "--tokenizer", "stub", "--out", str(path), *args]
        with patch.dict(sys.modules, {"transformers": fake}), patch.object(sys, "argv", argv), \
             contextlib.redirect_stdout(io.StringIO()):
            make_prompts.main()
        return json.loads(Path(str(path) + ".meta.json").read_text(encoding="utf-8"))

    def execute(self, *args):
        argv = ["bench_stream", "--prompts", str(self.prompts), "--url", "http://localhost",
                "--concurrency", "1,2", "--input-len", "4", "--output-len", "3", "--out", str(self.out), *args]
        with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            bench.main()

    def rows(self):
        return [json.loads(row) for row in (self.out / "rows.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_distinct_rounds_and_replay(self):
        meta = self.generate(self.prompts, "--shared-prefix", "2")
        other = self.generate(self.tmp / "other", "--shared-prefix", "2")
        replay = self.generate(self.tmp / "replay", "--round-id", meta["round_id"], "--shared-prefix", "2")
        self.assertNotEqual(meta["prompts_sha256"], other["prompts_sha256"])
        self.assertEqual(meta, replay)
        ids = [json.loads(line) for line in self.prompts.read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(row[:2] == ids[0][:2] and 0 not in row for row in ids))

    def test_preflight_fails_before_traffic(self):
        self.generate(self.prompts)
        with patch.object(bench.urllib.request, "urlopen") as mock:
            for kind in ("Decode", "Prefill"):
                with self.assertRaises(SystemExit):
                    self.execute("--kind", kind, "--stage-evidence", "x")
            self.prompts.write_bytes(self.prompts.read_bytes() + b"\n")
            with self.assertRaises(SystemExit):
                self.execute()
            mock.assert_not_called()

    def test_cli_five_waves(self):
        meta = self.generate(self.prompts)
        with patch.object(bench.urllib.request, "urlopen", side_effect=lambda *a, **kw: response(
                dict(prompt_tokens=4, completion_tokens=1), dict(completion_tokens=3, cached_tokens=0))) as mock:
            self.execute("--kind", "IFB")
            self.assertEqual(mock.call_count, 15)
        rows = self.rows()
        self.assertEqual([r["completed"] for r in rows], [5, 10])
        self.assertTrue(all(r["prompts_sha256"] == meta["prompts_sha256"] and r["eligible"] for r in rows))
        self.assertEqual(rows[1]["prompt_first_row"], 6)
        self.assertEqual(rows[1]["prompt_last_row"], 15)
        self.assertEqual(rows[1]["cache_hit"], 0)

    def test_failure_stops_new_traffic(self):
        self.generate(self.prompts)
        with patch.object(bench.urllib.request, "urlopen", side_effect=[
                response(dict(prompt_tokens=4, completion_tokens=3)), TimeoutError("timeout")]) as mock:
            with self.assertRaises(SystemExit):
                self.execute()
            self.assertEqual(mock.call_count, 2)
        row, = self.rows()
        self.assertEqual((row["requests"], row["completed"], row["planned_requests"]), (2, 1, 5))
        self.assertFalse(row["eligible"])
        self.assertEqual(row["success"], 0.5)
        self.assertFalse((self.out / "c2.json").exists())

    def test_smoke_and_custom_waves_are_diagnostic_only(self):
        self.generate(self.prompts)
        for label, opts, expected in (("smoke", ["--smoke"], 1), ("custom", ["--waves", "2"], 2)):
            self.out = self.tmp / label
            with patch.object(bench.urllib.request, "urlopen", side_effect=lambda *a, **kw: response(
                    dict(prompt_tokens=4, completion_tokens=1), dict(completion_tokens=3))):
                self.execute("--concurrency", "1", *opts)
            row, = self.rows()
            self.assertEqual(row["completed"], expected)
            self.assertFalse(row["eligible"])
            self.assertEqual(row["smoke"], label == "smoke")

    def test_real_lengths_one_buffered_event(self):
        self.prompts.write_bytes((b"[1" + b",1" * 131071 + b"]\n") * 5)
        with patch.object(bench.urllib.request, "urlopen", side_effect=lambda *a, **kw: response(
                dict(prompt_tokens=131072, completion_tokens=1024, finish_reason={"type": "length"}))):
            self.execute("--concurrency", "1", "--input-len", "131072", "--output-len", "1024")
        row, = self.rows()
        self.assertEqual(row["total_input_tokens"], 655360)
        self.assertEqual(row["total_output_tokens"], 5120)
        self.assertNotIn("mean_tpot", row)
        self.assertIn("TPOT", row["note"])


if __name__ == "__main__":
    unittest.main()
