"""Offline native client contract tests. No network, accelerator or inference packages."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
import bench_capture
import fake_decode
import native_bench


def config(framework, kind, dedicated=False):
    if framework == "sglang":
        role = "decode" if kind == "Decode" else ("prefill" if dedicated else "null")
        return dict(model_path="/model/checkpoint", served_model_name="test", context_length=160,
                    disaggregation_mode=role,
                    disaggregation_transfer_backend="fake" if role == "decode" else "mooncake")
    settings = dict(model_config=dict(model="/model/checkpoint", served_model_name=["test"], max_model_len=160))
    if kind == "Decode":
        settings["kv_transfer_config"] = dict(kv_connector="DecodeBenchConnector", kv_role="kv_consumer")
    elif dedicated:
        settings["kv_transfer_config"] = dict(kv_connector="NixlConnector", kv_role="kv_producer")
    return dict(vllm_config=settings)


def result(kind="Decode", n=10, c=2):
    osl = 1 if kind == "Prefill" else 8
    return dict(completed=n, failed=0, max_concurrency=c, random_input_len=128, random_output_len=osl,
                total_input_tokens=128*n, total_output_tokens=n*osl, input_lens=[128]*n,
                output_lens=[osl]*n, duration=10.0, output_throughput=n*osl/10,
                request_throughput=n/10, concurrency=0.9*c, mean_ttft_ms=60, mean_tpot_ms=10,
                p99_tpot_ms=45.0, max_output_tokens_per_s=15, errors=[""]*n,
                cache_report=dict(total_prompt_tokens=128*n, total_cached_tokens=8*n))


class NativeTests(unittest.TestCase):
    def cli(self, framework, kind, *extra):
        return ["--framework", framework, "--kind", kind, "--url", "http://localhost:9001",
                "--model", "test", "--input-len", "128", "--concurrency", "2", "--out", "placeholder",
                "--output-len", "1" if kind == "Prefill" else "8", *extra]

    def test_mooncake_rejects_unsupported_modes_and_ordinary_backends(self):
        choice = ["--sglang-pd-backend", "mooncake"]
        for framework, stage, extra in (("sglang","IFB",[]), ("vllm","Decode",[]),
                                        ("sglang","Prefill",["--prefill-mode","first-token"])):
            with self.subTest(stage=stage), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                native_bench.parse_args(self.cli(framework,stage,*choice,*extra))
        for stage in ("Prefill","Decode"):
            args=native_bench.parse_args(self.cli("sglang",stage,*choice))
            command=native_bench.build_command(args)
            self.assertIn("--verify-fake-bootstrap",command)
            self.assertEqual(command.count("--fake-prefill"),1)
            args.execute=True
            flags=" ".join(command).replace("--fake-prefill","")+" --flush-cache"
            with patch.object(native_bench,"client_help",return_value=flags), self.assertRaisesRegex(ValueError,"fake-prefill"):
                native_bench.build_command(args)
            cfg=config("sglang",stage,True)
            for wrong in ("fake","mooncake_tcp","nixl",None):
                cfg["disaggregation_transfer_backend"]=wrong
                with self.subTest(stage=stage,wrong=wrong), self.assertRaises(ValueError):
                    fake_decode.verify_config(cfg,"sglang","test",stage,128,args.output_len,args.prefill_mode,
                                              sglang_pd_backend="mooncake")
        with self.assertRaises(ValueError):
            fake_decode.verify_config(dict(cfg,disaggregation_transfer_backend="mooncake"),
                                      "sglang","test","Decode",128,8)

    def test_mooncake_guard_blocks_invalid_requests_and_collects_only_counts(self):
        posts=[]
        class Session:
            def post(self,url,**kwargs):
                posts.append((url,kwargs))
                return "sent"
        modules={"aiohttp":SimpleNamespace(ClientSession=Session),
                 "sglang.srt.disaggregation.utils":SimpleNamespace(FAKE_BOOTSTRAP_HOST="mock")}
        base="http://localhost:9001"
        payload=dict(bootstrap_host="mock",bootstrap_room=0,input_ids=[1234])
        original=Session.post
        with patch.dict(sys.modules,modules), tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"counts.json"
            with bench_capture.guard_bootstrap(path,base,1):
                self.assertEqual(Session().post(base+"/generate",json=payload),"sent")
            self.assertIs(Session.post,original)
            self.assertFalse(posts[0][1]["allow_redirects"])
            self.assertEqual(json.loads(path.read_text()),dict(generate_requests=1,fake_prefill_requests=1))
            for i,wrong in enumerate((None,{},dict(payload,bootstrap_host="peer"),
                                      dict(payload,bootstrap_room=1),dict(payload,bootstrap_room=False))):
                with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError,"blocked"):
                    with bench_capture.guard_bootstrap(Path(tmp)/str(i),base,1):
                        Session().post(base+"/generate",json=wrong)
                self.assertIs(Session.post,original)
            with self.assertRaisesRegex(ValueError,"not all planned"):
                with bench_capture.guard_bootstrap(Path(tmp)/"missing",base,1):
                    pass
            self.assertEqual(len(posts),1)

    def test_mooncake_requires_complete_matched_request_and_response_counts(self):
        for stage in ("Decode","Prefill"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp)
                args=native_bench.parse_args(self.cli("sglang",stage,"--sglang-pd-backend","mooncake","--out",tmp))
                cfg=dict(config("sglang",stage,True),disaggregation_transfer_backend="mooncake")
                service=fake_decode.verify_config(cfg,"sglang","test",stage,128,args.output_len,args.prefill_mode,
                                                  sglang_pd_backend="mooncake")
                self.assertIs(service["fake_decode"],False)
                self.assertIs(service["requires_fake_prefill"],True)
                raw=dict(result(stage),server_info=cfg)
                (folder/"result.jsonl").write_text(json.dumps(raw))
                proof=folder/"result.bootstrap.json"
                events=folder/"result.spec"
                lines=[json.dumps(dict(id=str(i),prompt_tokens=128,completion_tokens=args.output_len,cached_tokens=8))
                       for i in range(10)]
                events.write_text("\n".join(lines))
                for record in (None,{},dict(generate_requests=10,fake_prefill_requests=9),
                               dict(generate_requests=11,fake_prefill_requests=10)):
                    if record is not None:
                        proof.write_text(json.dumps(record))
                    with self.assertRaisesRegex(ValueError,"bootstrap"):
                        native_bench.read_result(args,service)
                proof.write_text(json.dumps(dict(generate_requests=10,fake_prefill_requests=10)))
                row=native_bench.read_result(args,service)
                self.assertEqual(row["fake_prefill_requests"],10)
                self.assertTrue(row["eligible"])
                for corrupt in ([],lines[:-1],lines[:-1]+[lines[0]],lines[:-1]+['{}']):
                    events.write_text("\n".join(corrupt))
                    with self.assertRaisesRegex(ValueError,"final responses"):
                        native_bench.read_result(args,service)

    def run_case(self, framework, kind, out, raw, *extra):
        opts = self.cli(framework, kind, "--out", str(out), "--execute", *extra)
        dry = native_bench.parse_args(opts[:-1-len(extra)] + list(extra))
        help_text = " ".join(native_bench.build_command(dry)) + " --flush-cache"
        cfg = config(framework, kind, "dedicated" in extra)
        def execute(cmd, **kwargs):
            target = out / ("result.jsonl" if framework == "sglang" else "result.json")
            target.write_text(json.dumps(raw), encoding="utf-8")
        # This test replaces the installed client for every simulated invocation.
        native_bench.client_help.cache_clear()
        self.addCleanup(native_bench.client_help.cache_clear)
        with patch.object(native_bench.subprocess, "check_output", return_value=help_text), \
             patch.object(native_bench.subprocess, "run", side_effect=execute), \
             patch.object(native_bench.decode_counters, "snapshot", return_value={}), \
             patch.object(fake_decode, "urlopen", return_value=io.BytesIO(json.dumps(cfg).encode())), \
             contextlib.redirect_stdout(io.StringIO()):
            native_bench.main(opts)
        return json.loads((out / "rows.jsonl").read_text(encoding="utf-8"))

    def test_both_frameworks_all_stages(self):
        for framework in ("sglang", "vllm"):
            for kind in ("Prefill", "Decode", "IFB"):
                with self.subTest(framework=framework, kind=kind), tempfile.TemporaryDirectory() as d:
                    out = Path(d) / "case"
                    raw = result(kind)
                    if framework == "vllm":
                        raw["total_generated_tokens"] = raw.pop("total_output_tokens")
                    row = self.run_case(framework, kind, out, raw)
                    self.assertTrue(row["eligible"])
                    self.assertTrue(Path(row["evidence"]).exists())
                    self.assertEqual((row["duration_s"], row["completed"], row["requests"]), (10, 10, 10))
                    expected = {"IFB": 14583, "Prefill": 114583, "Decode": 214583}
                    self.assertEqual((row["seed"], row["warmups"]), (expected[kind], 0))
                    self.assertEqual(row["input_all"], 128)
                    self.assertEqual(row["input_new"], 120)
                    self.assertEqual(row["output_tps"], 1 if kind == "Prefill" else 8)
                    self.assertEqual("cache_hit" in row, kind != "Decode")
                    self.assertEqual("mean_ttft" in row, kind != "Decode")
                    self.assertEqual("mean_tpot" in row, kind != "Prefill")
                    self.assertEqual(row["total_tps"], row["input_all"] + row["output_tps"])
                    self.assertEqual(row.get("peak_tps"), None if kind == "Prefill" else 15)

    def test_failed_client_summary_never_creates_row(self):
        for framework in ("sglang", "vllm"):
            for kind in ("Prefill", "Decode", "IFB"):
                with self.subTest(framework=framework, kind=kind), tempfile.TemporaryDirectory() as d:
                    out = Path(d) / "case"
                    with self.assertRaises(ValueError):
                        self.run_case(framework, kind, out, {"completed": 0, "failed": 10})
                    self.assertFalse((out / "rows.jsonl").exists())

    def test_disjoint_seed_by_stage_and_smoke(self):
        for framework in ("sglang", "vllm"):
            observed = set()
            for stage, base in (("IFB", 14582), ("Prefill", 114582), ("Decode", 214582)):
                cli = self.cli(framework, stage, "--concurrency", "1")
                for extra, expected in (([], base), (["--smoke"], base + 300000)):
                    args = native_bench.parse_args(cli + extra)
                    self.assertEqual(args.seed, expected)
                    command = native_bench.build_command(args)
                    self.assertEqual(int(command[command.index("--seed") + 1]), expected)
                    observed.add(expected)
                self.assertEqual(native_bench.parse_args(cli + ["--seed", "17"]).seed, 17)
            self.assertEqual(len(observed), 6)

    def test_vllm_grouped_and_flat_help(self):
        client = ("vllm", "bench", "serve")
        full = "--backend --num-prompts --ready-check-timeout-sec"
        for outputs in (["Argument groups only", full], [full]):
            with self.subTest(outputs=outputs), patch.object(
                    native_bench.subprocess, "check_output", side_effect=outputs) as read:
                self.assertEqual(native_bench.client_help.__wrapped__(client), full)
                self.assertEqual([c.args[0] for c in read.call_args_list],
                                 [[*client, opt] for opt in ("--help", "--help=all")[:len(outputs)]])

    def test_decode_readiness_only_suppressed_when_supported(self):
        args = native_bench.parse_args(self.cli("vllm", "Decode"))
        command = native_bench.build_command(args)
        args.execute = True
        with patch.object(native_bench, "client_help", return_value=" ".join(command)):
            self.assertEqual(native_bench.build_command(args), command)
        help_text = " ".join(command) + " --ready-check-timeout-sec"
        smoke = native_bench.parse_args(self.cli("vllm", "Decode", "--smoke", "--concurrency", "1"))
        args.execute = smoke.execute = True
        with patch.object(native_bench, "client_help", return_value=help_text):
            self.assertEqual(native_bench.build_command(args)[-2:], ["--ready-check-timeout-sec", "0"])
            self.assertNotIn("--ready-check-timeout-sec", native_bench.build_command(smoke))

    def test_vllm_local_tokenizer_compat_only_when_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp)
            compat = model / "tokenizer-compat"
            compat.mkdir()
            args = native_bench.parse_args(self.cli("vllm", "Decode", "--model", model.as_posix()))
            command = native_bench.build_command(args)
            help_text = " ".join(command) + " --tokenizer --ready-check-timeout-sec"
            ready = ["--ready-check-timeout-sec", "0"]
            with patch.object(native_bench, "client_help", return_value=help_text):
                args.execute = True
                self.assertEqual(native_bench.build_command(args), command + ready)
                (compat / "tokenizer.json").touch()
                self.assertEqual(native_bench.build_command(args), command + ["--tokenizer", compat.as_posix()] + ready)
                args.tokenizer = "explicit"
                self.assertEqual(native_bench.build_command(args), command + ["--tokenizer", "explicit"] + ready)
                args.tokenizer = None
                args.execute = False
                self.assertEqual(native_bench.build_command(args), command)
                (model / "tokenizer.json").touch()
                args.execute = True
                self.assertEqual(native_bench.build_command(args), command + ready)

    def test_null_context_must_match_the_target_model(self):
        cfg = dict(config("sglang", "Decode"), context_length=None)
        for entry, accepted in (({"id": "test", "max_model_len": 136}, True),
                                ({"id": "/model/checkpoint", "max_model_len": 136}, True),
                                ({"id": "test", "max_model_len": 135}, False),
                                ({"id": "test", "max_model_len": None}, False),
                                ({"id": "other", "max_model_len": 4096}, False)):
            models = dict(data=[{"id": "unrelated", "max_model_len": 9999}, entry])
            replies = [io.BytesIO(json.dumps(x).encode()) for x in (dict(server_args=cfg), models)]
            with self.subTest(entry=entry), patch.object(fake_decode, "urlopen", side_effect=replies) as fetch:
                def check():
                    return fake_decode.check_service("sglang", "http://localhost:9001", 136,
                                                     model="test", kind="Decode", input_len=128)
                if accepted:
                    self.assertEqual(check()["reported_context"], 136)
                else:
                    with self.assertRaises(ValueError):
                        check()
                self.assertEqual([call.args[0].selector for call in fetch.call_args_list],
                                 ["/server_info", "/v1/models"])

    def test_no_stage_evidence_bypass(self):
        for framework in ("sglang", "vllm"):
            for kind, supplied in (("Prefill", "Decode"), ("IFB", "Decode"), ("Decode", "IFB")):
                with self.subTest(framework=framework, kind=kind), self.assertRaises(ValueError):
                    fake_decode.verify_config(config(framework, supplied), framework, "test", kind, 128, 8)
            for model, length in (("test", 164), ("different", 128)):
                with self.assertRaises(ValueError):
                    fake_decode.verify_config(config(framework, "IFB"), framework, model, "IFB", length, 8)
        cfg = config("vllm", "IFB")
        cfg["unused"] = {"kv_connector": "DecodeBenchConnector"}
        with self.assertRaises(ValueError):
            fake_decode.verify_config(cfg, "vllm", "test", "Decode", 128, 8)
        cfg = config("sglang", "Decode")
        del cfg["context_length"]
        with self.assertRaises(ValueError):
            fake_decode.verify_config(cfg, "sglang", "test", "Decode", 128, 8)

    def test_dedicated_prefill_is_distinct(self):
        for framework in ("sglang", "vllm"):
            with tempfile.TemporaryDirectory() as d:
                row = self.run_case(framework, "Prefill", Path(d)/"p", result("Prefill"),
                                    "--prefill-mode", "dedicated")
                self.assertEqual(row["method"], "dedicated")
                with self.assertRaises(ValueError):
                    fake_decode.verify_config(config(framework, "Prefill"), framework, "test",
                                              "Prefill", 128, 1, "dedicated")

    def test_reject_inconsistent_raw_fields(self):
        for key, value in (("max_concurrency", 1), ("concurrency", 55), ("failed", 1),
                           ("duration", 0), ("duration", float("inf")), ("output_throughput", 9999),
                           ("mean_tpot_ms", float("nan")), ("total_output_tokens", 79),
                           ("input_lens", [127, 129] + [128]*8), ("errors", ["timeout"]),
                           ("output_lens", [7, 9] + [8]*8), ("total_input_tokens", 1279)):
            raw = result()
            raw[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                fake_decode.decode_row(raw, 10, 128, 8, 2)

    def test_sg_capture_and_aggregated_acceptance(self):
        stream = io.StringIO()
        for i in range(10):
            meta = dict(id=str(i), finish_reason={"type": "length"}, prompt_tokens=128, completion_tokens=8,
                        spec_num_correct_drafts=1 if i < 5 else 2,
                        spec_num_proposed_drafts=2 if i < 5 else 6, spec_verify_ct=3,
                        private_text="never write this")
            bench_capture.capture_event({"meta_info": meta}, stream)
        self.assertNotIn("never write", stream.getvalue())
        events = list(map(json.loads, stream.getvalue().splitlines()))
        row = fake_decode.native_row(result(), 10, 128, 8, 2, "Decode", events=events)
        self.assertEqual(row["acceptance"], "37.50% / 2.667")
        events[1]["completion_tokens"] = 7
        with self.assertRaises(ValueError):
            fake_decode.native_row(result(), 10, 128, 8, 2, "Decode", events=events)

    def test_vllm_acceptance_uses_counters_not_target_or_client_percentage(self):
        raw = dict(result(), spec_decode_accepted_tokens=32, spec_decode_draft_tokens=60,
                   spec_decode_num_drafts=20, spec_decode_acceptance_rate=66.67)
        row = fake_decode.decode_row(raw, 10, 128, 8, 2)
        self.assertEqual(row["acceptance"], "53.33% / 2.600")
        self.assertEqual((row["spec_num_correct_drafts"], row["spec_num_proposed_drafts"],
                          row["spec_verify_ct"]), (32, 60, 20))
        for key, value in (("spec_decode_num_drafts", -1), ("spec_decode_accepted_tokens", 61),
                           ("spec_decode_draft_tokens", 2.5)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                fake_decode.decode_row(dict(raw, **{key: value}), 10, 128, 8, 2)
        raw.pop("spec_decode_num_drafts")
        raw.pop("cache_report")
        row = fake_decode.decode_row(raw, 10, 128, 8, 2)
        self.assertNotIn("acceptance", row)
        self.assertNotIn("input_new", row)
        self.assertNotIn("cache_hit", row)

    def test_vllm_decode_metrics_use_deltas_without_double_counting(self):
        counters = native_bench.decode_counters
        def sample(step):
            raw = ["# HELP not part of output", "vllm:other_total 777"]
            for rank in range(2):
                for key, value in (("prompt_tokens", 640), ("generation_tokens", 40),
                                   ("prompt_tokens_cached", 635), ("spec_decode_num_drafts", 10),
                                   ("spec_decode_num_draft_tokens", 30), ("spec_decode_num_accepted_tokens", 16)):
                    raw.append(f'vllm:{key}_total{{engine="{rank}"}} {step*value:.5e}')
            with patch.object(counters, "urlopen", return_value=io.BytesIO("\n".join(raw).encode())):
                return counters.snapshot("http://localhost")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "decode_metrics.json"
            counts = dict(before=sample(10), after=sample(11))
            self.assertNotIn("other", counts["before"])
            out.write_text(json.dumps(counts))
            raw = result()
            raw.pop("cache_report")
            counters.reconcile(out, raw, 1280, 80)
            row = fake_decode.decode_row(raw, 10, 128, 8, 2)
            self.assertEqual(row["acceptance"], "53.33% / 2.600")
            self.assertEqual(row["input_new"], 1)
            self.assertNotIn("cache_hit", row)
            with self.assertRaisesRegex(ValueError, "formal token counts"):
                counters.reconcile(out, raw, 1281, 80)
            with self.assertRaisesRegex(ValueError, "disagree"):
                counters.reconcile(out, dict(raw, total_cached_tokens=0), 1280, 80)
            for name in ("prompt_tokens_cached", "spec_decode_num_accepted_tokens"):
                partial = json.loads(json.dumps(counts))
                for snapshot in partial.values():
                    snapshot[name].pop('{engine="1"}')
                out.write_text(json.dumps(partial))
                with self.assertRaisesRegex(ValueError, "engine coverage"):
                    counters.reconcile(out, {}, 1280, 80)
            counts["after"] = sample(9)
            out.write_text(json.dumps(counts))
            with self.assertRaisesRegex(ValueError, "reset"):
                counters.reconcile(out, raw, 1280, 80)

    def test_cache_evidence_and_smoke(self):
        raw = result("Prefill")
        raw.pop("cache_report")
        row = fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill")
        self.assertNotIn("input_new", row)
        self.assertFalse(row["eligible"])
        with tempfile.TemporaryDirectory() as d:
            row = self.run_case("sglang", "Decode", Path(d)/"smoke", result("Decode", 1, 1),
                                "--concurrency", "1", "--smoke")
            self.assertFalse(row["eligible"])
            self.assertEqual(row["completed"], 1)

    def test_partial_cache_counts_bound_the_total(self):
        raw = result("Prefill")
        events = [{"cached_tokens": 8}] + [{} for _ in range(9)]
        def read():
            return fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)
        row = read()
        self.assertEqual((row["cache_hit"], row["input_new"]), (80 / 1280, 120))
        for total in (0, 8 + 9 * 128 + 1):
            raw["cache_report"]["total_cached_tokens"] = total
            with self.subTest(total=total), self.assertRaises(ValueError):
                read()
        events[0]["cached_tokens"] = 0
        raw["cache_report"]["total_cached_tokens"] = 0
        self.assertEqual(read()["cache_hit"], 0)
        raw.pop("cache_report")
        self.assertNotIn("input_new", read())
        for invalid in (-1, True, 129, 1.5):
            raw["cached_tokens"] = [invalid] + [None] * 9
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                read()

    def test_cache_distributions_ignore_completion_order(self):
        raw = result("Prefill")
        raw["cached_tokens"] = [0, 16] + [8] * 8
        events = [dict(id=str(i), cached_tokens=n)
                  for i, n in reversed(list(enumerate(raw["cached_tokens"])))]
        def read():
            return fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)
        self.assertEqual(read()["input_new"], 120)
        raw["cached_tokens"] = [8] * 10
        with self.assertRaises(ValueError):
            read()  # Same sum, different distribution.
        raw["cached_tokens"] = [0, 16] + [8] * 8
        raw["request_ids"] = [str(i) for i in range(10)]
        self.assertEqual(read()["input_new"], 120)
        events[-1]["cached_tokens"], events[-2]["cached_tokens"] = 16, 0
        with self.assertRaises(ValueError):
            read()  # Same distribution, different counts for the same IDs.

    def test_partial_cache_counts_must_fit_one_population(self):
        raw = result("Prefill")
        raw["cached_tokens"] = [60] + [None] * 9
        events = [{"cached_tokens": 40}] + [{} for _ in range(9)]
        with self.assertRaises(ValueError):
            fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)
        raw["cached_tokens"][0] = 40
        row = fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)
        self.assertEqual(row["total_cached_tokens"], 80)

        raw["request_ids"] = list(range(10))
        raw["cache_report"]["total_cached_tokens"] = 40
        events = [{"id": i, "cached_tokens": 40 if i == 1 else None} for i in range(10)]
        with self.assertRaises(ValueError):
            fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)
        raw["cached_tokens"][:2] = [None, 40]
        row = fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events[::-1])
        self.assertEqual(row["total_cached_tokens"], 40)

    def test_vllm_usage_and_conflicts(self):
        stream = io.StringIO()
        for i in range(10):
            usage = dict(prompt_tokens=128, completion_tokens=1, prompt_tokens_details={"cached_tokens": 8})
            bench_capture.capture_usage({"id": str(i), "usage": usage, "choices": []}, stream)
        events = list(map(json.loads, stream.getvalue().splitlines()))
        raw = result("Prefill")
        raw.pop("cache_report")
        row = fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)
        self.assertEqual(row["input_new"], 120)
        raw["total_cached_tokens"] = 0
        with self.assertRaises(ValueError):
            fake_decode.native_row(raw, 10, 128, 1, 2, "Prefill", events=events)

    def test_bad_arguments_and_command_defaults(self):
        for extension in (("--requests", "3"), ("--output-len", "1024"), ("--concurrency", "0")):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                native_bench.parse_args(self.cli("sglang", "Prefill", *extension))
        args = native_bench.parse_args(self.cli("sglang", "Prefill"))
        command = native_bench.build_command(args)
        self.assertEqual(command[command.index("--num-prompts")+1], "10")
        self.assertEqual(command[command.index("--warmup-requests")+1], "0")
        self.assertIn("--output-details", command)
        self.assertIn("--cache-report", command)
        self.assertNotIn("--fake-prefill", command)


if __name__ == "__main__":
    unittest.main()
