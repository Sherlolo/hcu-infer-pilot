import contextlib
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch

KIT = Path(__file__).resolve().parents[2] / "skills"
for skill in ("inference-perf-run", "inference-perf-fill"):
    sys.path.insert(0, str(KIT / skill / "scripts"))

import bench_stage
import concurrency_search
import controlled_prefill as cp
import prefix_probe
from collect_suite import read_case, case_settings
from service_script import parse_script

SCRIPT = ("export HIP_VISIBLE_DEVICES=0,1\n"
          "exec python -m sglang.launch_server --model-path /models/M --tp-size 2 "
          "--disaggregation-mode prefill --disaggregation-transfer-backend mooncake "
          "--port 31611\n")


class ControlledPrefillTest(unittest.TestCase):
    def test_exact_128k_grid(self):
        for c in concurrency_search.DEFAULT_LEVELS:
            lengths = cp.page_lengths(131072, 256, c * 5, .90)
            self.assertEqual(set(lengths), {117760, 118016})
            self.assertEqual(sum(lengths) / (c * 5 * 131072), .9)
        self.assertEqual(cp.page_lengths(131072, 256, 5, 0), [0] * 5)
        for hit in (-1, .999999, 1, True, float("nan")):
            with self.assertRaises(ValueError):
                cp.page_lengths(131072, 256, 5, hit)

    def run_mock(self, rate=.9, bad=False, disabled=False, requests=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        cache, calls = {}, requests if requests is not None else []
        lock = threading.Lock()
        def endpoint(base, path, body, timeout):
            self.assertEqual(path, "/generate")
            self.assertNotIn("rid", body)
            self.assertEqual((body["bootstrap_host"], body["bootstrap_room"]), ("peer", 0))
            ids, rank = body["input_ids"], body["routed_dp_rank"]
            self.assertEqual(body["sampling_params"]["max_new_tokens"], 1)
            with lock:
                previous = cache.setdefault(rank, [])
                def overlap(old):
                    pairs = zip(ids, old)
                    n = sum(1 for _ in itertools.takewhile(lambda pair: pair[0] == pair[1], pairs))
                    return n // 16 * 16
                matched = max(map(overlap, previous), default=0)
                previous.append(ids)
                calls.append((rank, len(ids), matched))
                return {"meta_info": dict(id=str(len(calls)), prompt_tokens=len(ids), completion_tokens=1,
                                          cached_tokens=0 if bad else matched, dp_rank=rank)}
        report = dict(framework="sglang", role="prefill", backend="mooncake", model="/models/M",
                      fake_decode=False, requires_fake_prefill=True, reported_context=1024,
                      effective=dict(tp_size=2, pp_size=1, dp_size=1, attn_dp_size=2,
                                     disaggregation_mode="prefill", disaggregation_transfer_backend="mooncake",
                                     speculative_algorithm="DSPARK", speculative_dspark_block_size=5))
        config = dict(framework="sglang", benchmark_model="/models/M", launch_command=SCRIPT,
                      input_len=512, p_cards=2, sglang_pd_backend="mooncake", prefill_cache_hit_rate=rate)
        modules = {"sglang.srt.disaggregation.utils": types.SimpleNamespace(FAKE_BOOTSTRAP_HOST="peer")}
        with patch.dict(sys.modules, modules), patch.object(cp, "token_pool", return_value=list(range(4096))), \
             patch.object(cp, "http", return_value=dict(page_size=16, disable_radix_cache=disabled)), \
             patch.object(prefix_probe, "http", side_effect=endpoint), patch.object(bench_stage, "wait_ready"), \
             patch.object(bench_stage, "preflight", return_value=report), contextlib.redirect_stdout(io.StringIO()):
            bench_stage.measure(SCRIPT, root / "Prefill", "Prefill", [1, 2, 4], 512, 1,
                                prefill_cache_hit_rate=rate, sglang_pd_backend="mooncake")
        return root, config, calls

    def replay(self, root, cfg, c):
        entry = {}
        row = read_case(root, root / "Prefill" / f"c{c}", "Prefill", c, case_settings(cfg),
                        entry, native_config=cfg)
        self.assertTrue(entry["raw_verified"])
        self.assertFalse(entry["issues"], entry)
        return row

    def test_evidence_replay(self):
        root, cfg, calls = self.run_mock()
        self.assertEqual(len(calls), 2 + 5 * 2 * 2 + 35)
        for c in (1, 2, 4):
            r = self.replay(root, cfg, c)
            self.assertEqual(r["requests"], 5*c)
            self.assertEqual(r["cache_hit"], .9)
            self.assertAlmostEqual(r["input_new"] / r["input_all"], .1)
            self.assertIn("block 5", r["draft"])
        with self.assertRaises(ValueError):
            self.replay(root, dict(cfg, sglang_pd_backend=None), 1)
        with self.assertRaises(ValueError):
            self.replay(root, dict(cfg, prefill_cache_hit_rate=.8), 1)
        for name, key, value in (("meta", "cached_tokens", 0), ("meta", "fake_peer", False),
                                 (None, "input_sha256", "bad")):
            f = root / "Prefill/c2/result.jsonl"
            original = f.read_text(encoding="utf8")
            lines = list(map(json.loads, original.splitlines()))
            (lines[0][name] if name else lines[0])[key] = value
            f.write_text("\n".join(map(json.dumps, lines)), encoding="utf8")
            with self.assertRaises(ValueError):
                self.replay(root, cfg, 2)
            f.write_text(original, encoding="utf8")

    def test_zero_and_failure(self):
        root, cfg, calls = self.run_mock(0.)
        self.assertEqual(len(calls), 2+35)
        self.assertEqual(self.replay(root, cfg, 4)["cache_hit"], 0.)
        requests = []
        with self.assertRaisesRegex(ValueError, "native cache probe mismatch.*simulated peer"):
            self.run_mock(bad=True, requests=requests)
        self.assertEqual([length for _, length, _ in requests], [128,128,449,465,449,465])
        with self.assertRaisesRegex(ValueError, "disabled"):
            self.run_mock(disabled=True)

    def test_modified_plugin_results_excluded_even_on_direct_workbook_input(self):
        from validate_rows import check_scenarios
        old = {"prefill_cache_adapter": {"name": "legacy"}}
        with self.assertRaisesRegex(ValueError, "插件"):
            check_scenarios([], old)
        with self.assertRaisesRegex(ValueError, "插件"):
            check_scenarios([dict(old, type="Prefill")], {})
