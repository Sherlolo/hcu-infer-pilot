"""Exercise unmodified SGLang request shapes and native prefix reuse checks."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

KIT = Path(__file__).resolve().parents[2] / "skills"
for skill in ("inference-perf-run", "inference-perf-fill"):
    sys.path.insert(0, str(KIT / skill / "scripts"))

import concurrency_search
import controlled_prefill as cp
import prefix_probe
from collect_suite import case_settings, read_case
from service_script import parse_script


SCRIPT = ("export HIP_VISIBLE_DEVICES=0,1\n"
          "exec python -m sglang.launch_server --model-path /models/M --tp-size 2 "
          "--port 31611\n")
PAGE = 16
ISL = 512


class PrewarmTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "Prefill"
        self.folder.mkdir()
        self.config = dict(framework="sglang", benchmark_model="/models/M", launch_command=SCRIPT,
                           input_len=ISL, p_cards=2, prefill_cache_hit_rate=.90)
        self.cache = {}
        self.calls = []
        self.lock = threading.Lock()
        self.allow_writes = True

    def endpoint(self, base, path, body, timeout):
        self.assertEqual(path, "/generate")
        self.assertEqual(set(body), {"input_ids", "stream", "routed_dp_rank", "sampling_params"})
        self.assertEqual(body["sampling_params"]["max_new_tokens"], 1)
        ids, rank = body["input_ids"], body["routed_dp_rank"]
        with self.lock:
            cache = self.cache.setdefault(rank, set())
            # Only exact page-aligned endpoints are cached by this fixture.
            hit = max((len(key) for key in cache if ids[:len(key)] == list(key)), default=0)
            if self.allow_writes:
                cache.add(tuple(ids[:(len(ids) - 1) // PAGE * PAGE]))
            self.calls.append((rank, len(ids), hit))
            return {"meta_info": dict(id=f"{len(self.calls):032x}", dp_rank=rank,
                                      prompt_tokens=len(ids), completion_tokens=1, cached_tokens=hit)}

    def run_grid(self, levels):
        report = dict(framework="sglang", role="null", backend="mooncake", model="/models/M",
                      fake_decode=False, reported_context=1024,
                      smoke=dict(text="Paris", tokens=1, finish_reason="length"),
                      effective=dict(tp_size=2, pp_size=1, dp_size=1, attn_dp_size=2,
                                     disaggregation_mode="null", disaggregation_transfer_backend="mooncake"))
        with patch.object(cp, "token_pool", return_value=list(range(4096))), \
             patch.object(cp, "http", return_value=dict(page_size=PAGE, disable_radix_cache=False)), \
             patch.object(prefix_probe, "http", side_effect=self.endpoint), contextlib.redirect_stdout(io.StringIO()):
            return cp.run_grid(self.folder, parse_script(SCRIPT), report, "http://127.0.0.1:31611",
                               ISL, concurrency_search.policy(levels), self.config["prefill_cache_hit_rate"], 30, "", None)

    def replay(self, c, config=None):
        cfg = self.config if config is None else config
        entry = {}
        result = read_case(self.root, self.folder / f"c{c}", "Prefill", c, case_settings(cfg),
                           entry, native_config=cfg)
        self.assertTrue(entry["raw_verified"])
        self.assertFalse(entry["issues"], entry)
        return result

    def test_regular_generation_no_special_flags_and_formal_counts_are_isolated(self):
        levels = [1, 2, 32]
        self.run_grid(levels)
        self.assertEqual(len(self.calls), 2 + 4 * (1 + 2 + 2) + sum(levels) * 5)
        for c in levels:
            row = self.replay(c)
            self.assertEqual(row["method"], "first-token")
            self.assertEqual((row["completed"], row["requests"]), (5*c, 5*c))
            self.assertEqual(row["cache_hit"], .9)
            self.assertEqual(row["cached_tokens"], c * (4*464 + 448))
            self.assertAlmostEqual(row["input_new"] / row["input_all"], .1)
            self.assertEqual(row["prefix_warmups"], 2 * min(c, 2))
            records = (self.folder / f"c{c}" / "result.jsonl").read_text(encoding="utf8").splitlines()
            self.assertEqual(len(records), 5*c)
            self.assertTrue(all(json.loads(line)["meta"]["fake_peer"] is False for line in records))

    def test_probe_stops_cold_run(self):
        self.allow_writes = False
        with self.assertRaises(ValueError):
            self.run_grid([1, 2])
        self.assertTrue(self.calls)
        self.assertFalse(any(n == ISL for _,n,_ in self.calls))
        self.assertFalse((self.folder / "c1/result.jsonl").exists())
        self.assertFalse((self.folder / "c1/rows.jsonl").exists())
        self.assertFalse((self.folder / "c2").exists())

    def test_one_endpoint_at_fifty_percent(self):
        self.config["prefill_cache_hit_rate"] = .5
        self.run_grid([1, 4])
        for c in (1, 4):
            row = self.replay(c)
            self.assertEqual(row["cache_hit"], .5)
            self.assertEqual(row["prefix_warmups"], min(2, c))
            self.assertEqual(row["prefix_probes"], min(2, c))
            self.assertEqual(row["cached_tokens"], c * 5 * ISL // 2)

    def test_imperfect_page_alignment_reports_observed_ratio(self):
        self.config["prefill_cache_hit_rate"] = .73
        self.run_grid([1, 2])
        for c in (1, 2):
            row = self.replay(c)
            total = 5 * c * ISL
            observed = round(.73 * total / PAGE) * PAGE
            self.assertEqual(row["target_cache_hit"], .73)
            self.assertEqual(row["cached_tokens"], observed)
            self.assertEqual(row["cache_hit"], observed / total)
            self.assertNotEqual(row["cache_hit"], .73)
            self.assertAlmostEqual(row["input_new"], (total-observed)/row["duration_s"])

    def test_regular_service_cannot_claim_dedicated_role(self):
        self.run_grid([1])
        with self.assertRaises(ValueError):
            self.replay(1, dict(self.config, launch_command=SCRIPT.strip()+" --disaggregation-mode prefill "
                                 "--disaggregation-transfer-backend mooncake"))
        path = self.folder / "effective.json"
        data = json.loads(path.read_text("utf8"))
        data.pop("smoke")
        path.write_text(json.dumps(data), encoding="utf8")
        with self.assertRaises(ValueError):
            self.replay(1)

    def test_replay_rejects_modified_service_and_damaged_evidence(self):
        self.run_grid([1])
        self.replay(1)
        with self.assertRaises(ValueError):
            self.replay(1, dict(self.config, prefill_cache_adapter={}))
        case = self.folder / "c1"
        auxiliary = list(case.glob("*/responses.jsonl"))
        self.assertEqual(len(auxiliary), 2)
        for path in auxiliary + [case / "result.jsonl"]:
            with self.subTest(path=path.name, phase=path.parent.name):
                raw = path.read_text(encoding="utf8")
                records = list(map(json.loads, raw.splitlines()))
                meta = records[0]["meta"]
                meta["fake_peer"] = True
                path.write_text("\n".join(map(json.dumps, records)), encoding="utf8")
                with self.assertRaises(ValueError):
                    self.replay(1)
                path.write_text(raw, encoding="utf8")
