"""Fixed cache workloads through the live measurement and offline fill paths."""
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

KIT = Path(__file__).resolve().parents[2] / "skills"
for skill in ("inference-perf-run", "inference-perf-fill"):
    sys.path.insert(0, str(KIT / skill / "scripts"))

import bench_stage
import cache_grid as grid
import cache_metrics
import run_suite
from collect_suite import case_settings, read_case
from service_script import parse_script


VLLM = "vllm serve /models/M --tensor-parallel-size 1 --data-parallel-size 2"
SG = "sglang serve --model-path /models/M --tp-size 2 --dp-size 2 --enable-dp-attention"
ISL = 512


class CacheGridTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.calls = []
        self.queries = [1024, 2048]
        self.hits = [10, 20]
        self.misroute = False

    def metrics(self, base, timeout):
        return "\n".join(
            f'vllm:{name}_total{{model_name="M",engine="{rank}"}} {value}.0'
            for name, counts in (("prompt_tokens", self.queries), ("prompt_tokens_cached", self.hits))
            for rank, value in enumerate(counts))

    def send(self, prepared, timeout):
        req, framework, _, _, _ = prepared
        body = json.loads(req.data)
        if framework == "vllm":
            ids, output = body["prompt"], body["max_tokens"]
            header = req.get_header("X-data-parallel-rank")
            rank = int(header) if header is not None else None
        else:
            ids, output = body["input_ids"], body["sampling_params"]["max_new_tokens"]
            rank = body.get("routed_dp_rank")
        self.calls.append((rank, output, ids))
        engine = len(self.calls) % 2 if rank is None else rank ^ int(self.misroute)
        # Warmups and smoke have different cache counts from formal requests.
        hit = self.formal_hit if len(ids) == ISL and rank is None else 0
        self.queries[engine] += len(ids)
        self.hits[engine] += hit
        return dict(id=str(len(self.calls)), prompt_tokens=len(ids), completion_tokens=output,
                    cached_tokens=hit if framework == "sglang" else None,
                    dp_rank=engine if framework == "sglang" else None,
                    ttft_s=.01, latency_s=output * .01)

    def measure(self, kind="Prefill", rate=.9, script=VLLM, name="trial"):
        self.kind = kind
        self.folder = self.root / name
        self.formal_hit = 448 if rate else 0  # Deliberately below the requested 90%.
        sg = script == SG
        fw = "sglang" if sg else "vllm"
        key = kind.lower() + "_cache_hit_rate"
        self.config = dict(framework=fw, benchmark_model="/models/M", launch_command=script,
                           input_len=ISL, output_len=16, p_cards=2, d_cards=2, **{key: rate})
        effective = (dict(tp_size=2, dp_size=1, attn_dp_size=2, disaggregation_mode="null")
                     if sg else dict(tp_size=1, dp_size=2))
        report = dict(framework=fw, role="null" if sg else None, backend=None, model="/models/M",
                      fake_decode=False, reported_context=2048, effective=effective,
                      smoke=dict(text="Paris", tokens=1, finish_reason="length"))
        with patch.object(bench_stage, "wait_ready"), patch.object(bench_stage, "preflight", return_value=report), \
                patch.object(grid, "token_pool", return_value=list(range(4096))), \
                patch.object(grid.cache_http, "send", side_effect=self.send), \
                patch.object(grid.cache_http, "get_metrics", side_effect=self.metrics), \
                patch.object(grid, "time") as clock:
            clock.monotonic.side_effect = itertools.count()
            bench_stage.measure(script, self.folder, kind, [1], ISL, 16, **{key: rate})
        return self.replay()

    def replay(self):
        entry = {}
        row = read_case(self.root, self.folder / "c1", self.kind, 1, case_settings(self.config),
                        entry, native_config=self.config)
        self.assertTrue(entry["raw_verified"])
        self.assertEqual(entry["issues"], [])
        return row

    def test_prefill_concurrency_one_warms_both_replicas_twice(self):
        row = self.measure()
        self.assertEqual([rank for rank, _, _ in self.calls], [None, 0, 1, 0, 1] + [None]*5)
        self.assertEqual((row["prefix_warmups"], row["completed"], row["output_len"]), (4, 5, 1))
        self.assertEqual(row["target_cache_hit"], .9)
        self.assertEqual(row["cache_hit"], 448/ISL)
        self.assertAlmostEqual(row["input_new"] / row["input_all"], 1 - 448/ISL)
        shared = round(ISL * .9)
        prompts = [ids for _, _, ids in self.calls[1:]]
        self.assertEqual(len({tuple(ids[:shared]) for ids in prompts}), 1)
        self.assertEqual(len({ids[shared] for ids in prompts}), len(prompts))

    def test_zero_ifb_repeated_rounds_do_not_replay_prompts(self):
        a = self.measure("IFB", 0)
        b = self.measure("IFB", 0, name="repeat")
        self.assertNotEqual(a["seed"], b["seed"])
        self.assertEqual([output for _, output, _ in self.calls], ([8] + [16]*5)*2)
        self.assertTrue(all(rank is None for rank, _, _ in self.calls))
        self.assertNotEqual(self.calls[1][2][64:], self.calls[7][2][64:])
        for row in (a, b):
            self.assertEqual((row["prefix_warmups"], row["cache_hit"]), (0, 0))
            self.assertEqual(row["input_all"], row["input_new"])

    def test_ifb_output_lengths(self):
        for name, script in (("vllm", VLLM), ("sglang", SG)):
            with self.subTest(framework=name):
                self.calls.clear()
                row = self.measure("IFB", script=script, name=name)
                self.assertEqual([(r, n) for r, n, _ in self.calls],
                                 [(None, 8)] + [(0, 1), (1, 1)]*2 + [(None, 16)]*5)
                self.assertEqual(row["cache_hit"], 448/ISL)
                self.assertAlmostEqual(row["mean_tpot"], 10)

    def test_sglang_attention_dp_layouts(self):
        self.measure("IFB", script=SG)
        report = grid.read(self.folder / "effective.json")
        cfg = report["effective"]
        cfg["dp_size"] = 2
        self.assertEqual(grid.layout(parse_script(SG), report, "IFB", ISL, 16, .9)[0], 4)
        del cfg["attn_dp_size"]
        cfg["enable_dp_attention"] = True
        self.assertEqual(grid.layout(parse_script(SG), report, "IFB", ISL, 16, .9)[0], 2)

    def test_preview_counts_physical_replicas_only(self):
        path = self.root / "serve.sh"
        for script in (VLLM, VLLM.replace("--data-parallel-size", "-dp"), SG):
            path.write_text(script, encoding="utf8")
            opts = run_suite.arguments([str(path), "--plan", "--stages", "IFB", "--ifb-cache-hit-rate", "90"])
            plan = run_suite.stage_plan(opts)
            config = run_suite.configured(opts, plan)
            self.assertEqual((config["p_cards"], config["ifb_cache_hit_rate"]), (2, .9))
            opts.card_count = 1
            with self.assertRaises(ValueError):
                run_suite.stage_plan(opts)

    def test_misrouted_warmup_stops_before_formal_requests(self):
        self.misroute = True
        with self.assertRaisesRegex(ValueError, "rank"):
            self.measure()
        self.assertEqual(len(self.calls), 2)  # Smoke, then the rejected warmup.
        self.assertFalse((self.folder / "c1/result.json").exists())

    def test_replay_rejects_missing_or_modified_evidence(self):
        self.measure()
        for file, change in (
                ("c1/after.json", lambda x: x.update(queries=[q + ISL for q in x["queries"]])),
                ("c1/result.json", lambda x: x[1]["meta"].update(id=x[0]["meta"]["id"])),
                ("c1/result.json", lambda x: x[0]["meta"].update(dp_rank=2)),
                ("c1/result.json", lambda x: x[0].update(digest="wrong")),
                ("c1/warmup.json", lambda x: x["requests"].pop()),
                ("effective.json", lambda x: x.update(backend="DecodeBenchConnector"))):
            with self.subTest(file=file):
                path = self.folder / file
                original = grid.read(path)
                edited = grid.read(path)
                change(edited)
                bench_stage.save(path, edited)
                with self.assertRaises(ValueError):
                    self.replay()
                bench_stage.save(path, original)
        (self.folder / "smoke.json").unlink()
        with self.assertRaisesRegex(ValueError, "smoke"):
            self.replay()

    def test_reject_missing_engine_and_bad_deltas(self):
        text = self.metrics(None, None)
        for bad in (text.replace('engine="1"', 'engine="0"'), text.replace('engine="1"', 'engine="X"')):
            with self.assertRaises(ValueError):
                cache_metrics.snapshot(bad, 2)
        before = cache_metrics.snapshot(text, 2)
        for changes in (dict(queries=[1536, 2560]), dict(queries=[1023, 2561]),
                        dict(queries=[1280, 2304]), dict(queries=[1536, 2048], hits=[10, 21])):
            with self.assertRaises(ValueError):
                cache_metrics.delta(before, dict(before, **changes), 2, ISL, 1)
