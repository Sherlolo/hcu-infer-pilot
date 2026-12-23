"""Synthetic schema-2 collection tests. No service or benchmark process is run."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-fill" / "scripts"))
from collect_suite import collect, read_suite
from verify_native import check_command, native_tools


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def fixture(root, framework="sglang", stage="Decode"):
    native, _, _ = native_tools()
    sg = framework == "sglang"
    command = "python -m sglang.launch_server --model-path test" if sg else "vllm serve test"
    if stage == "Decode":
        command += (" --disaggregation-mode decode --disaggregation-transfer-backend fake" if sg
                    else """ --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_consumer"}'""")
    port = 30000 if sg else 8000
    folder = root / stage / "c2"
    folder.mkdir(parents=True)
    osl = 1 if stage == "Prefill" else 8
    config = dict(framework=framework, benchmark_model="test", model="test TP1",
                  launch_command={stage: command}, input_len=128, output_len=8, p_cards=1, d_cards=1)
    spec = dict(cases=[f"{stage}/c2"], concurrency=[2])
    write(root / "manifest.json", dict(schema_version=2, complete=True, config=config, stages={stage: spec}))
    args = native.parse_args(["--framework", framework, "--kind", stage, "--model", "test",
                              "--url", f"http://127.0.0.1:{port}", "--concurrency", "2", "--out",
                              str(folder), "--input-len", "128", "--output-len", str(osl)])
    argv = native.build_command(args)
    raw = folder / ("result.jsonl" if sg else "result.json")
    server_dir = f"/remote/runs/demo/{stage}/c2"
    # Preserve the real server path in the copied case but read the local copy.
    argv[argv.index("--output-file" if sg else "--result-dir") + 1] = (
        f"{server_dir}/{raw.name}" if sg else server_dir)
    argv[:2] = ["/opt/env/bin/python", "/opt/tools/bench_capture.py"]
    if sg:
        argv.insert(argv.index("--model"), "--disable-flush-cache")
    service = dict(framework=framework, model="test", model_path="/models/test", version="demo",
                   reported_context=160, fake_decode=stage == "Decode", role=None, backend=None)
    if stage == "Decode":
        service.update(role="decode" if sg else "kv_consumer", backend="fake" if sg else "DecodeBenchConnector")
    write(folder / "case.json", dict(argv=argv, kind=stage, service=service, method=args.method,
                                     warmups=0, smoke=False, seed=args.seed, requests=10, concurrency=2,
                                     input_len=128, output_len=osl, allow_flush_cache=False))
    write(folder.parent / "effective.json", dict(service, effective={}, model_ids=["test"],
                                                smoke=dict(text="Paris.",finish_reason="stop",tokens=2)))
    result = dict(completed=10, total_input_tokens=1280, total_output_tokens=10*osl,
                  input_lens=[128]*10, output_lens=[osl]*10, duration=10.0, failed=0,
                  mean_ttft_ms=35.0, mean_tpot_ms=11.0, p95_tpot_ms=22.0, total_cached_tokens=80)
    write(raw, result)
    row = native.read_result(args, service)
    row.update(parallel="TP1", draft="test", note="operator", evidence=f"{server_dir}/{raw.name}")
    write(folder / "rows.jsonl", row)
    return folder


class VerifyNativeTests(unittest.TestCase):
    def test_compat_tokenizer_replay_is_lexical_and_model_scoped(self):
        native, _, _ = native_tools()
        args = native.parse_args(["--framework", "vllm", "--kind", "Decode", "--model", "/remote/model",
                                  "--url", "http://localhost:8000", "--concurrency", "2", "--out", "c2"])
        cmd = native.build_command(args)
        ready = ["--ready-check-timeout-sec", "0"]
        with patch.object(Path, "stat", side_effect=AssertionError("offline replay accessed the model")):
            check_command(native, args, cmd + ["--tokenizer", "/remote/model/tokenizer-compat"] + ready,
                          "c2/result.json")
            for override in (["--tokenizer", "/other/tokenizer-compat"], ["--trust-remote-code"],
                             ["--tokenizer", "/remote/model/tokenizer-compat/../arbitrary"]):
                with self.subTest(override=override), self.assertRaises(ValueError):
                    check_command(native, args, cmd + override + ready, "c2/result.json")

    def test_replay_old_vllm_rows_from_raw_evidence(self):
        for stage, fields in (("Prefill", ("total_tps", "output_tps")),
                              ("Decode", ("total_tps", "input_all", "input_new", "total_cached_tokens"))):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = fixture(root, "vllm", stage)
                path = folder / "rows.jsonl"
                old = json.loads(path.read_text())
                for key in fields:
                    old.pop(key)
                write(path, old)
                if stage == "Decode":
                    manifest = json.loads((root / "manifest.json").read_text())
                    spec = dict(method="mtp", num_speculative_tokens=3, rejection_sample_method="synthetic",
                                synthetic_acceptance_length=3)
                    manifest["config"]["launch_command"][stage] += " --speculative-config '" + json.dumps(spec) + "'"
                    write(root / "manifest.json", manifest)
                    raw = folder / "result.json"
                    write(raw, dict(json.loads(raw.read_text()), spec_decode_accepted_tokens=18,
                                    spec_decode_draft_tokens=30, spec_decode_num_drafts=10))
                rows, _, audit = read_suite(root)
                self.assertTrue(audit["complete"], audit)
                actual, = rows
                self.assertEqual(actual["total_tps"], actual["input_all"] + actual["output_tps"])
                if stage == "Decode":
                    self.assertNotIn("cache_hit", actual)
                    self.assertIn("66.67%", actual["acceptance_simulation"])
                    self.assertEqual(actual["acceptance"], "60.00% / 2.800")
                write(path, dict(old, total_tps=2.0))
                self.assertFalse(read_suite(root)[2]["complete"])

    def test_check_draft_against_effective_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=fixture(root)
            actual=folder.parent/"effective.json"
            report=json.loads(actual.read_text(encoding="utf8"))
            report["effective"]["speculative_algorithm"]=None
            write(actual,report)
            self.assertFalse(read_suite(root)[2]["complete"])
            row=json.loads((folder/"rows.jsonl").read_text(encoding="utf8"))
            row.pop("draft")
            write(folder/"rows.jsonl",row)
            rows,_,audit=read_suite(root)
            self.assertTrue(audit["complete"])
            self.assertEqual(rows[0]["draft"],"未启用")

    def test_decode_counters_replay_requires_matched_totals_and_no_readiness_traffic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = fixture(root, "vllm", "Decode")
            case = json.loads((folder / "case.json").read_text())
            case["argv"] += ["--ready-check-timeout-sec", "0"]
            write(folder / "case.json", case)
            metrics = dict(prompt_tokens=1280, generation_tokens=80, prompt_tokens_cached=80,
                           spec_decode_num_drafts=10, spec_decode_num_draft_tokens=30,
                           spec_decode_num_accepted_tokens=18)
            record = dict(before={k: {"": 10} for k in metrics}, after={k: {"": 10+v} for k, v in metrics.items()})
            write(folder / "decode_metrics.json", record)
            rows, _, audit = read_suite(root)
            self.assertTrue(audit["complete"], audit)
            self.assertEqual(rows[0]["acceptance"], "60.00% / 2.800")
            case["argv"][-1] = "5"
            write(folder / "case.json", case)
            self.assertFalse(read_suite(root)[2]["complete"])
            case["argv"][-1] = "0"
            write(folder / "case.json", case)
            record["after"]["prompt_tokens"][""] += 128
            write(folder / "decode_metrics.json", record)
            self.assertFalse(read_suite(root)[2]["complete"])

    def test_wrong_card_denominator_rejected_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fixture(root)
            manifest=json.loads((root/"manifest.json").read_text(encoding="utf8"))
            config=manifest["config"]
            config["launch_command"]["Decode"]="export HIP_VISIBLE_DEVICES=7\n"+config["launch_command"]["Decode"]
            config["d_cards"]=8
            write(root/"manifest.json",manifest)
            self.assertFalse(read_suite(root)[2]["complete"])
            config["d_cards"]=1
            write(root/"manifest.json",manifest)
            self.assertTrue(read_suite(root)[2]["complete"])

    def test_both_frameworks_all_stages_offline(self):
        with patch("subprocess.Popen", side_effect=AssertionError("unexpected process")), \
             patch("socket.create_connection", side_effect=AssertionError("unexpected network access")):
            for framework in ("sglang", "vllm"):
                for stage in ("Prefill", "Decode", "IFB"):
                    with self.subTest(framework=framework, stage=stage), tempfile.TemporaryDirectory() as tmp:
                        root = Path(tmp)
                        fixture(root, framework, stage)
                        rows, _, report = read_suite(root)
                        self.assertTrue(report["complete"], report["problems"])
                        self.assertTrue(report["cases"][0]["raw_verified"])
                        self.assertEqual(rows[0]["parallel"], "TP1")
                        self.assertEqual(rows[0]["note"], "operator")
                        if framework == "sglang" and stage == "Decode":
                            self.assertIn(6, collect(root, root / "result.xlsx")["summary_sources"])

    def test_rejects_modified_case_service_results_and_rows(self):
        for path, key, value in (
                ("case.json", "requests", 3), ("case.json", "kind", "IFB"),
                ("case.json", "smoke", True), ("case.json", "seed", 42),
                ("case.json", "argv", "--num-prompts"), ("case.json", "argv", "--base-url"),
                ("../effective.json", "role", "prefill"), ("../effective.json", "model_path", "other"),
                ("result.jsonl", "completed", 1), ("result.jsonl", "total_output_tokens", 160),
                ("result.jsonl", "input_lens", [120]*10), ("result.jsonl", "mean_tpot_ms", 22),
                ("result.jsonl", "placeholder", True), ("rows.jsonl", "duration_s", 30.0),
                ("rows.jsonl", "output_tps", 999), ("rows.jsonl", "mean_tpot", 0.5),
                ("rows.jsonl", "p95_tpot", 1), ("rows.jsonl", "acceptance", "100%")):
            with self.subTest(file=path, key=key, value=value), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                target = fixture(root) / path
                obj = json.loads(target.read_text(encoding="utf-8"))
                if key == "argv":
                    obj["argv"][obj["argv"].index(value) + 1] = "3"
                elif key == "placeholder":
                    obj = {"completed": 10}
                else:
                    obj[key] = value
                write(target, obj)
                rows, _, report = read_suite(root)
                self.assertFalse(report["complete"])
                self.assertFalse(report["cases"][0]["raw_verified"])
                self.assertFalse(rows)


if __name__ == "__main__":
    unittest.main()
