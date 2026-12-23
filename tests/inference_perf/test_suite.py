"""Real CLI, loopback HTTP, mock native client and Excel export. No GPU or live endpoint."""
import contextlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from urllib.request import urlopen

SUITE = Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts" / "run_suite.py"
MODEL = "/models/SuiteTest"
GRID = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]


def stub_server():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    def arg(name, default):
        return sys.argv[sys.argv.index(name)+1] if name in sys.argv else default

    role = arg("--disaggregation-mode", "null")
    error = os.environ.get("SUITE_SERVER_ERROR")
    config = dict(model_path=MODEL, served_model_name="mock", context_length=None,
                  tp_size=2, dp_size=1, version="test-build", kv_cache_dtype="bf16",
                  disaggregation_mode=role, disaggregation_transfer_backend=arg(
                      "--disaggregation-transfer-backend", "mooncake"))
    if error == "role":
        config.update(disaggregation_mode="decode", disaggregation_transfer_backend="fake")
    if error == "tp":
        config.update(tp_size=8)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, body):
            payload = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/health":
                return self.reply({"pid": os.getpid()})
            if self.path in ("/server_info", "/get_server_info"):
                if error == "unavailable":
                    return self.send_error(503)
                return self.reply(config)
            if self.path == "/v1/models":
                # The requested alias is deliberately not the first entry. Neither
                # ID selection nor capacity checks may use the unrelated model.
                return self.reply({"data": [{"id": "another", "max_model_len": 64},
                                            {"id": "mock", "max_model_len": 4096}]})
            self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/v1/completions":
                if body["model"] != "mock":
                    return self.send_error(400, "wrong model ID in generation probe")
                text = "" if error == "empty" else "Paris"
                return self.reply(dict(model=body["model"], usage=dict(completion_tokens=1),
                                       choices=[dict(text=text, finish_reason="stop")]))
            if self.path == "/generate":
                return self.reply(dict(meta_info=dict(id=str(body["i"]), finish_reason="length",
                                       prompt_tokens=body["isl"], completion_tokens=body["osl"],
                                       cached_tokens=8, spec_num_correct_drafts=2,
                                       spec_num_proposed_drafts=4, spec_verify_ct=4)))
            self.send_error(404)

    parent = os.getppid()

    class LocalServer(HTTPServer):
        def service_actions(self):
            # The test harness may time out a managed CLI that owns this mock.
            if os.name == "posix" and os.getppid() != parent:
                raise SystemExit(0)

    with LocalServer(("127.0.0.1", int(arg("--port", 0))), Handler) as server:
        if "SUITE_READY" in os.environ:
            Path(os.environ["SUITE_READY"]).write_text(str(server.server_port), encoding="ascii")
        server.serve_forever()


# This fake module is invoked via python -m for --help and via the real bench_capture.py
# in execution mode. It can only target our local synthetic request handler.
CLIENT = r'''
import json, os, orjson, sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

if "--help" in sys.argv:
    print("--backend --dataset-name --tokenize-prompt --random-range-ratio --output-file "
          "--output-details --warmup-requests --fake-prefill --cache-report --flush-cache "
          "--model --base-url --seed --random-input-len --random-output-len --max-concurrency "
          "--request-rate --num-prompts --tokenizer")
    raise SystemExit(0)

def arg(name):
    return sys.argv[sys.argv.index(name)+1]

url = arg("--base-url")
assert urlsplit(url).hostname == "127.0.0.1"
with urlopen(url + "/server_info", timeout=5) as response:
    config = json.load(response)
c, n, isl, osl = (int(arg(k)) for k in (
    "--max-concurrency", "--num-prompts", "--random-input-len", "--random-output-len"))
assert ("--fake-prefill" in sys.argv) == (config["disaggregation_mode"] in ("prefill", "decode"))
assert (n == 1 and c == 1) or n == 5*c
offset = 200000 if config["disaggregation_mode"] == "decode" else (100000 if osl == 1 else 0)
assert arg("--warmup-requests") == "0" and 0 <= int(arg("--seed")) < 2**32
if n == 1 or config["disaggregation_mode"] == "decode":
    assert int(arg("--seed")) == 14581+c+offset+(300000 if n==1 else 0)
assert "--output-details" in sys.argv
with Path(os.environ["SUITE_MOCK_VISITS"]).open("a", encoding="utf-8") as visits:
    visits.write(json.dumps([c, n]) + "\n")
if config["disaggregation_mode"] != "decode":
    assert "--cache-report" in sys.argv
for i in range(n):
    body = dict(i=i, isl=isl, osl=osl)
    if "--fake-prefill" in sys.argv and config["disaggregation_transfer_backend"] == "mooncake":
        from aiohttp import ClientSession
        from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
        assert "--verify-fake-bootstrap" not in sys.argv
        body.update(bootstrap_host=FAKE_BOOTSTRAP_HOST, bootstrap_room=0)
        request = ClientSession().post(url+"/generate",json=body)
    else:
        request = urlopen(Request(url+"/generate",json.dumps(body).encode()),timeout=5)
    with request as response:
        orjson.loads(response.read())

raw = dict(completed=n, failed=0, duration=5, max_concurrency=c, concurrency=0.9*c, seed=int(arg("--seed")),
           random_input_len=isl, random_output_len=osl, input_lens=[isl]*n, output_lens=[osl]*n,
           total_input_tokens=n*isl, total_output_tokens=n*osl, output_throughput=n*osl/5,
           mean_ttft_ms=10*c, mean_tpot_ms=18+c, max_output_tokens_per_s=20*c, server_info=config)
if n > 1:
    if os.getenv("SUITE_PLATEAU"):
        raw["duration"] = 5 * c / min(c, 4)
        raw["output_throughput"] = n * osl / raw["duration"]
    issue = os.getenv("SUITE_BAD_RESULT")
    if issue == "count" or (issue == "count_at_2" and c == 2):
        raw["completed"] -= 1
    if os.getenv("SUITE_BOUNDARIES") == "1":
        raw["mean_tpot_ms"] = {1:19, 2:20, 4:29, 8:30, 12:50}.get(c, 51)
    if issue == "length":
        raw["input_lens"][0] -= 1
        raw["input_lens"][1] += 1  # totals still match
Path(arg("--output-file")).write_text(json.dumps(raw), encoding="utf-8")
'''


class SuiteTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        self.script = self.tmp / "launch.sh"
        pkg = self.tmp / "sglang" / "benchmark"
        pkg.mkdir(parents=True)
        for folder in (pkg.parent, pkg):
            (folder / "__init__.py").touch()
        (pkg / "serving.py").write_text(CLIENT, encoding="utf-8")
        (self.tmp / "orjson.py").write_text("from json import loads\n", encoding="utf-8")
        # Hardware images may preload their full framework at interpreter start.
        # Keep the fake server and client isolated from these site hooks.
        (self.tmp / "sitecustomize.py").touch()
        bindir = self.tmp / "bin"
        bindir.mkdir()
        for name, body in (
            ("sglang", 'exec "$SUITE_PY" -B "$SUITE_MOCK" --stub "$@"'),
            ("hy-smi", 'printf "HCU[0] Used Memory (MiB): 0\\nHCU[1] Used Memory (MiB): 0\\n"'),
        ):
            path = bindir / name
            path.write_bytes(("#!/bin/sh\n" + body + "\n").encode())
            path.chmod(0o755)
        self.env = dict(os.environ, PATH=str(bindir)+os.pathsep+os.environ["PATH"],
                        PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(
                            filter(None,[str(self.tmp), os.environ.get("PYTHONPATH")])),
                        PYTHONUTF8="1", NO_PROXY="*", no_proxy="*",
                        SUITE_MOCK_VISITS=str(self.tmp / "visited.jsonl"),
                        SUITE_PY=sys.executable, SUITE_MOCK=str(Path(__file__).resolve()))
        for name in ("BENCH_API_KEY", "SUITE_BAD_RESULT", "SUITE_READY", "SUITE_SERVER_ERROR", "SUITE_BOUNDARIES"):
            self.env.pop(name, None)

    def launch_script(self, port, role="null"):
        stage = ""
        if role != "null":
            backend = "fake" if role == "decode" else "mooncake_tcp"
            stage = f" --disaggregation-mode {role} --disaggregation-transfer-backend {backend}"
        script = (f"export HIP_VISIBLE_DEVICES=0,1\nexec sglang serve --model {MODEL} --tp 2"
                  f" --host 127.0.0.1 --port {port}{stage}\n")
        self.script.write_bytes(script.encode())

    @contextlib.contextmanager
    def attached_service(self, role="null", error=""):
        ready = self.tmp / ("ready-" + role + error)
        command = [sys.executable, "-B", self.env["SUITE_MOCK"], "--stub",
                   "--port", "0", "--disaggregation-mode", role, "--disaggregation-transfer-backend",
                   "fake" if role == "decode" else "mooncake_tcp"]
        env = dict(self.env, SUITE_READY=str(ready), SUITE_SERVER_ERROR=error)
        proc = subprocess.Popen(command, cwd=self.tmp, env=env)
        try:
            deadline = time.monotonic() + 10
            while not (ready.exists() and ready.stat().st_size):
                self.assertIsNone(proc.poll())
                self.assertLess(time.monotonic(), deadline, "mock HTTP startup timed out")
                time.sleep(0.02)
            port = int(ready.read_text(encoding="ascii"))
            self.launch_script(port, role)
            yield port
            self.assertIsNone(proc.poll(), "an existing service was stopped")
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                self.assertEqual(json.load(response)["pid"], proc.pid)
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)

    def invoke(self, name, *options, attach=True, success=True, bad="", default_grid=False):
        out = self.tmp / name
        command = [sys.executable, "-B", str(SUITE), str(self.script), "--out", str(out),
                   "--input-len", "256", "--output-len", "16",
                   "--ready-timeout", "15", "--case-timeout", "10", *options]
        if not default_grid:
            command.extend(["--concurrency", "1,2"])
        if attach:
            command.append("--attach")
        result = subprocess.run(command, cwd=self.tmp, capture_output=True, text=True, encoding="utf-8",
                                timeout=60, env=dict(self.env, SUITE_BAD_RESULT=bad))
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        if success:
            report=json.loads(result.stdout.splitlines()[-1])
            self.assertTrue(Path(report["excel"]).is_file())
            self.assertIn("总表按已测档位选优",report["report_text"])
            audit=self.read(out / "audit.json")
            self.assertEqual(report["report_text"].count("明细 B"), len(audit["summary_sources"])+int("IFB" in report["stages"]))
            if "IFB" in report["stages"]:
                self.assertIn("IFB 端到端",report["report_text"])
                self.assertEqual(report["ifb_summary"]["detail"],audit["ifb_source"]["detail"])
                self.assertEqual(report["ifb_summary"]["stage"],"IFB")
            else:
                self.assertIsNone(report["ifb_summary"])
            if "Decode" in report["stages"]:
                self.assertIn("模拟单 D 不计输入缓存",report["report_text"])
            if "Prefill" in report["stages"]:
                self.assertIn("缓存命中率",report["report_text"])
            sources=self.read(out / "audit.json")["summary_sources"]
            for k,stage,row in (("Prefill","Prefill","3"),("Decode<20ms","Decode","6"),
                                ("Decode<30ms","Decode","7"),("Decode<50ms","Decode","8")):
                value=report["summary"][k]
                if row in sources:
                    self.assertEqual(value["status"],"measured")
                    self.assertEqual(value["detail"],sources[row]["detail"])
                    self.assertEqual(value["concurrency"],sources[row]["concurrency"])
                    rate=value["new_input_tokens_per_s" if row=="3" else "output_tokens_per_s"]
                    self.assertEqual(value["tokens_per_s_per_card"],rate/2)
                else:
                    self.assertEqual(value,dict(status="no_passing_point" if stage in report["stages"] else "untested"))
            self.assertEqual(report["search"], audit["search"])
            self.assertNotIn("自动寻优",report["report_text"])
            if not default_grid:
                self.assertEqual(len(report["results"]), len(report["stages"])*2)
            for row in report["results"]:
                self.assertEqual(row["completed"],row["concurrency"]*5)
                self.assertAlmostEqual(row["total_tokens_per_s"], row["input_tokens_per_s"] + row["output_tokens_per_s"])
                self.assertEqual("cache_fraction" in row, row["stage"] != "Decode")
                self.assertEqual("mean_ttft_ms" in row,row["stage"]!="Decode")
                self.assertEqual("mean_tpot_ms" in row,row["stage"]!="Prefill")
                if row.get("acceptance_simulation"):
                    self.assertIn(row["acceptance_simulation"],report["report_text"])
                    self.assertIn("不代表自然接受率",report["report_text"])
        if not success:
            self.assertFalse(list(out.glob("*.xlsx")))
            if (out/"manifest.json").exists():
                self.assertFalse(self.read(out/"manifest.json")["complete"])
        return out, result.stderr

    @staticmethod
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    def workbook(self, out, stages):
        from openpyxl import load_workbook
        audit = self.read(out / "audit.json")
        self.assertEqual(self.read(out / "manifest.json")["schema_version"], 2)
        self.assertEqual(audit["schema_version"], 2)
        self.assertTrue(all(case["raw_verified"] for case in audit["cases"]))
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["collected"], len(stages)*2)
        self.assertEqual(set(audit["stages"]), set(stages))
        for stage in stages:
            self.assertEqual(self.read(out / stage / "effective.json")["reported_context"], 4096)
            smoke = self.read(out/stage/"smoke"/"rows.jsonl")
            first = self.read(out/stage/"c1"/"rows.jsonl")
            if stage == "Decode":
                self.assertEqual(smoke["seed"], first["seed"] + 300000)
            else:
                case = self.read(out/stage/"c1"/"case.json")
                self.assertEqual(first["seed"], int(case["argv"][case["argv"].index("--seed")+1]))
            self.assertFalse(smoke["eligible"])
            self.assertEqual(smoke["requests"], 1)
            row = self.read(out/stage/"c2"/"rows.jsonl")
            self.assertEqual((row["requests"], row["completed"]), (10, 10))
            self.assertEqual(row["output_len"], 1 if stage == "Prefill" else 16)
            self.assertEqual(row["parallel"], "tp2 + MoE 待核")
        book = load_workbook(out / "SuiteTest.xlsx", data_only=True)
        try:
            summary, detail = book["性能总表"], book["测试明细"]
            self.assertIsNone(detail.freeze_panes)
            self.assertTrue(all(s.pane is None for s in detail.sheet_view.selection))
            self.assertIn("sglang serve", detail["A13"].value)
            self.assertEqual(detail["B13"].value, stages[0])
            self.assertIsNone(detail[f"B{13 + 2 * len(stages)}"].value)
            self.assertEqual(summary["L3"].value, 496 if "Prefill" in stages else None)
            expected = [16, 32, 32] if "Decode" in stages else [None]*3
            self.assertEqual([summary[f"L{i}"].value for i in (6, 7, 8)], expected)
            if "Decode" in stages:
                self.assertEqual(summary["K6"].value, 19)
                self.assertEqual(summary["K7"].value, 20)
            if "Prefill" in stages:
                self.assertEqual(detail[f"T{14+2*stages.index('Prefill')}"].value, 248)
        finally:
            book.close()

    def test_attached_ifb_and_first_token_to_excel(self):
        from openpyxl import load_workbook
        with self.attached_service():
            out, _ = self.invoke("result", "--stages", "IFB,Prefill","--card-model","MockCard",
                                 "--card-memory","96G","--supernode","no")
            self.workbook(out, ["IFB", "Prefill"])
            book=load_workbook(out/"SuiteTest.xlsx",data_only=True)
            for sheet in book:
                self.assertEqual(sheet["A1"].value,"SuiteTest")
                for n in (3,6,7,8):
                    self.assertEqual([sheet[f"{k}{n}"].value for k in "GHI"],["MockCard","96G","否"])
                self.assertTrue(sheet["E3"].value)
                for n,limit in ((6,20),(7,30),(8,50)):
                    self.assertIsNone(sheet[f"E{n}"].value)
                    self.assertIsNone(sheet[f"J{n}"].value)
                    self.assertEqual(sheet[f"F{n}"].value,f"单d测试 · TPOT < {limit} ms")
                    self.assertIsNone(sheet[f"F{n}"].hyperlink)
            book.close()

    def test_ifb_only_returns_separate_summary(self):
        from openpyxl import load_workbook
        with self.attached_service():
            out,_=self.invoke("ifb-only","--stages","IFB")
            audit=self.read(out/"audit.json")
            self.assertEqual(audit["summary_sources"],{})
            self.assertEqual(audit["ifb_source"]["concurrency"],2)
            workbook=load_workbook(out/"SuiteTest.xlsx",data_only=True)
            for sheet in workbook:
                self.assertEqual(sheet["N4"].value,32)
                self.assertEqual(sheet["M4"].value,20)
                self.assertIsNone(sheet["L8"].value)
            workbook.close()

    def test_attached_fake_decode_to_excel(self):
        with self.attached_service("decode"):
            out, _ = self.invoke("result")
            self.workbook(out, ["Decode"])

    def test_simulated_acceptance_labels_and_legacy_replay_keep_actual_counts(self):
        from openpyxl import load_workbook
        with self.attached_service("decode"):
            script=self.script.read_text(encoding="utf8").strip()
            self.script.write_text("export SGLANG_SIMULATE_ACC_LEN=5\n"
                                   "export SGLANG_SIMULATE_ACC_METHOD=match-expected\n"+script+
                                   " --speculative-algorithm DSPARK --speculative-dspark-block-size 5\n",encoding="utf8")
            out,_=self.invoke("simulated")
        label="模拟接受率（目标猜 5 中 4）"
        raw=out/"Decode"/"c1"/"rows.jsonl"
        row=self.read(raw)
        self.assertIn(label,row["note"])
        self.assertEqual(row["acceptance"],"50.00% / 4.000")
        self.assertIsNone(row.get("cache_hit"))
        self.assertEqual(row["input_new"], 248)
        self.assertEqual((row["spec_num_correct_drafts"],row["spec_num_proposed_drafts"]),(10,20))
        book=load_workbook(out/"SuiteTest.xlsx",data_only=True)
        try:
            self.assertIn(label,book["性能总表"]["E6"].value)
            self.assertIn(label,book["测试明细"]["B10"].value)
            self.assertIn(label,book["测试明细"]["D13"].value)
            self.assertEqual(book["测试明细"]["L13"].value,row["acceptance"])
            self.assertIsNone(book["测试明细"]["K13"].value)
            self.assertEqual(book["测试明细"]["N13"].value, 272)
        finally:
            book.close()
        # Older schema-2 archives record only the script and unlabelled telemetry.
        row["note"]="old archive"
        raw.write_text(json.dumps(row),encoding="utf8")
        effective=out/"Decode"/"effective.json"
        settings=self.read(effective)
        settings.pop("acceptance_simulation")
        effective.write_text(json.dumps(settings),encoding="utf8")
        sys.path.insert(0,str(SUITE.parents[2]/"inference-perf-fill"/"scripts"))
        try:
            from collect_suite import read_suite
            rows,_,audit=read_suite(out)
        finally:
            sys.path.pop(0)
        self.assertTrue(audit["complete"])
        self.assertEqual(rows[0]["acceptance_simulation"],label)
        self.assertEqual(rows[0]["acceptance"],row["acceptance"])

    def test_dedicated_prefill_is_labeled_separately(self):
        with self.attached_service("prefill"):
            out, _ = self.invoke("dedicated")
            self.workbook(out, ["Prefill"])
            self.assertEqual(self.read(out / "Prefill" / "c1" / "rows.jsonl")["method"], "dedicated")

    def test_sglang_default_plan_covers_ifb_prefill_and_decode(self):
        self.launch_script(31100)
        out = self.tmp / "plan-only"
        result = subprocess.run([sys.executable, "-B", str(SUITE), str(self.script),
                                 "--out", str(out), "--plan"], cwd=self.tmp, env=self.env,
                                timeout=15, capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        plan = json.loads(result.stdout[result.stdout.index("{"):])
        self.assertEqual(set(plan["stages"]), {"IFB", "Prefill", "Decode"})
        self.assertEqual(plan["config"]["search_policy"], {"mode":"fixed", "levels":GRID})
        for stage, spec in plan["stages"].items():
            self.assertEqual(spec["concurrency"], GRID)
            self.assertEqual(spec["cases"], [f"{stage}/c{c}" for c in GRID])
        self.assertFalse(plan["preview"]["adaptive"])
        self.assertTrue(plan["preview"]["final_grid_known"])
        self.assertEqual(plan["preview"]["initial_requests"],
                         [{"concurrency":c,"requests":5*c} for c in GRID])
        self.assertEqual(plan["preview"]["requests_per_stage"], 735)
        self.assertEqual(plan["preview"]["total_requests"], 2205)
        scripts = plan["config"]["launch_command"]
        self.assertEqual(scripts["IFB"], scripts["Prefill"])
        self.assertIn("--disaggregation-mode decode", scripts["Decode"])
        self.assertIn("--disaggregation-transfer-backend fake", scripts["Decode"])
        self.assertFalse(out.exists())

    def check_grid(self, out, stage, expected):
        audit = self.read(out / "audit.json")
        spec = self.read(out / "manifest.json")["stages"][stage]
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["search"][stage], spec["search"])
        self.assertEqual(spec["search"]["reason"], "fixed_grid")
        self.assertEqual(spec["concurrency"], expected)
        self.assertEqual(spec["cases"], [f"{stage}/c{c}" for c in expected])
        self.assertEqual(spec["search"]["order"], expected)
        visits = (self.tmp / "visited.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line) for line in visits],
                         [[1, 1]] + [[c, 5*c] for c in spec["search"]["order"]])
        self.assertEqual([case["concurrency"] for case in audit["cases"]], expected)
        self.assertTrue(all(case["raw_verified"] for case in audit["cases"]))
        return audit["summary_sources"]

    def test_fixed_prefill_chooses_new_input_and_rejects_truncated_grid(self):
        with self.attached_service("prefill"):
            out, _ = self.invoke("capped", "--max-concurrency", "7", default_grid=True)
        winners = self.check_grid(out, "Prefill", [1,2,4])
        self.assertEqual(winners["3"]["detail"], "B15")
        from openpyxl import load_workbook
        book = load_workbook(out / "SuiteTest.xlsx", data_only=True)
        try:
            self.assertEqual(book["性能总表"]["L3"].value, (256 - 8)*4)
        finally:
            book.close()

        # Replay without a server. Even consistent edits to both recorded lists
        # cannot turn an omitted required level into a completed grid.
        sys.path.insert(0, str(SUITE.parents[2] / "inference-perf-fill" / "scripts"))
        try:
            from collect_suite import read_suite
        finally:
            sys.path.pop(0)
        path = out / "manifest.json"
        original = path.read_text(encoding="utf-8")
        self.assertTrue(read_suite(out)[2]["complete"])
        for issue in ("missing_level", "false_reason"):
            with self.subTest(issue=issue):
                manifest = json.loads(original)
                stage = manifest["stages"]["Prefill"]
                if issue == "missing_level":
                    stage["concurrency"].remove(2)
                    stage["cases"].remove("Prefill/c2")
                    stage["search"]["order"].remove(2)
                else:
                    stage["search"]["reason"] = "made-up reason"
                path.write_text(json.dumps(manifest), encoding="utf-8")
                try:
                    audit = read_suite(out)[2]
                except ValueError:
                    continue
                self.assertFalse(audit["complete"])

    def test_decode_applies_strict_boundaries_without_adding_cases(self):
        self.env["SUITE_BOUNDARIES"] = "1"
        with self.attached_service("decode"):
            out, _ = self.invoke("capped", "--max-concurrency", "15", default_grid=True)
        winners = self.check_grid(out, "Decode", [1,2,4,8,12])
        self.assertEqual([winners[str(n)]["detail"] for n in (6, 7, 8)], ["B13", "B15", "B16"])
        from openpyxl import load_workbook
        book = load_workbook(out / "SuiteTest.xlsx", data_only=True)
        try:
            s = book["性能总表"]
            self.assertEqual([(s[f"K{i}"].value, s[f"L{i}"].value) for i in (6, 7, 8)],
                             [(19, 16), (29, 64), (30, 128)])
        finally:
            book.close()

    def test_bad_case_stops_fixed_grid_without_retry(self):
        with self.attached_service("decode"):
            out, _ = self.invoke("failed", "--max-concurrency", "4", default_grid=True,
                                 success=False, bad="count_at_2")
        self.assertTrue((out / "Decode/c1/rows.jsonl").is_file())
        self.assertTrue((out / "Decode/c2/result.jsonl").is_file())
        self.assertFalse((out / "Decode/c4").exists())
        failure=self.read(out / "manifest.json")["failure_info"]
        self.assertEqual((failure["stage"],failure["concurrency"]),("Decode",2))
        self.assertFalse(failure["auto_retry"])
        self.assertIsNone(failure["excel"])
        if (out / "audit.json").exists():
            self.assertFalse(self.read(out / "audit.json")["complete"])

    def test_bad_formal_count_and_per_request_lengths_stop_sweep(self):
        with self.attached_service():
            for mode, marker in (("count", "completed"), ("length", "input_lens")):
                with self.subTest(mode=mode):
                    out, error = self.invoke(mode, success=False, bad=mode)
                    self.assertIn(marker, error)
                    self.assertTrue((out / "IFB" / "smoke" / "rows.jsonl").exists())
                    self.assertFalse((out / "IFB" / "c2").exists())

    def test_preflight_rejects_wrong_role_or_broken_service(self):
        for mode, marker in (("role", "role"), ("tp", "TP mismatch"), ("empty", "generation"),
                             ("unavailable", "503")):
            with self.subTest(mode=mode), self.attached_service(error=mode):
                out, error = self.invoke(mode, success=False)
                self.assertIn(marker, error)
                self.assertFalse((out / "IFB" / "smoke").exists())

    def test_occupied_port_does_not_stop_existing_service(self):
        with self.attached_service():
            out, error = self.invoke("occupied", attach=False, success=False)
            self.assertIn("occupied", error)
            self.assertFalse(list(out.glob("*.pid")))
            _, error = self.invoke("switch", "--stages", "Decode", success=False)
            self.assertIn("--attach", error)

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires POSIX process groups")
    def test_managed_default_ten_levels_in_all_stages(self):
        self.env["SUITE_PLATEAU"]="1"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port=sock.getsockname()[1]
        self.launch_script(port)
        out,_=self.invoke("default",attach=False,default_grid=True)
        audit=self.read(out/"audit.json")
        self.assertEqual(set(audit["search"]),{"IFB","Prefill","Decode"})
        for trace in audit["search"].values():
            self.assertEqual(trace["reason"],"fixed_grid")
            self.assertEqual(trace["order"], GRID)
        self.assertEqual([audit["summary_sources"][str(i)]["concurrency"] for i in (3,6,7,8)],
                         [4,1,4,4])
        self.assertEqual(audit["collected"],30)
        self.assertEqual(audit["ifb_source"]["concurrency"],4)
        visits = (self.tmp / "visited.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line) for line in visits],
                         ([[1, 1]] + [[c, 5*c] for c in GRID])*3)
        with socket.socket() as sock:
            sock.settimeout(1)
            self.assertNotEqual(sock.connect_ex(("127.0.0.1", port)),0)

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires POSIX process groups")
    def test_mooncake_simulated_peers_and_ifb_to_excel(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port=sock.getsockname()[1]
        self.launch_script(port)
        stub=self.tmp/"sglang"/"srt"/"disaggregation"
        stub.mkdir(parents=True)
        (stub/"utils.py").write_text("FAKE_BOOTSTRAP_HOST = 'mock-peer'\n",encoding="utf8")
        (self.tmp/"aiohttp.py").write_text("""
from json import dumps
from urllib.request import Request,urlopen
class ClientSession:
    def post(self,url,*,json,allow_redirects=True):
        assert not allow_redirects
        return urlopen(Request(url,dumps(json).encode()),timeout=5)
""",encoding="utf8")
        out,_=self.invoke("mooncake","--stages","IFB,Prefill,Decode","--sglang-pd-backend","mooncake",attach=False)
        self.workbook(out,["IFB","Prefill","Decode"])
        self.assertEqual(self.read(out/"manifest.json")["config"]["sglang_pd_backend"],"mooncake")
        for case,n in (("smoke",1),("c1",5),("c2",10)):
            self.assertFalse((out/"IFB"/case/"result.bootstrap.json").exists())
            for stage in ("Prefill","Decode"):
                folder=out/stage/case
                meta=self.read(folder/"case.json")
                self.assertIn("--fake-prefill",meta["argv"])
                self.assertIn("--verify-fake-bootstrap",meta["argv"])
                self.assertFalse(meta["service"]["fake_decode"])
                self.assertTrue(meta["service"]["requires_fake_prefill"])
                self.assertEqual(meta["service"]["backend"],"mooncake")
                self.assertEqual(self.read(folder/"rows.jsonl")["fake_prefill_requests"],n)
                self.assertEqual(self.read(folder/"result.bootstrap.json"),
                                 dict(generate_requests=n,fake_prefill_requests=n))

        sys.path.insert(0,str(SUITE.parents[2]/"inference-perf-fill"/"scripts"))
        try:
            from collect_suite import read_suite
        finally:
            sys.path.pop(0)
        self.assertTrue(read_suite(out)[2]["complete"])
        for stage in ("Prefill","Decode"):
            for name,edit in (
                ("effective.json",lambda x: x["effective"].update(disaggregation_transfer_backend="nixl")),
                ("c2/case.json",lambda x: x["argv"].remove("--fake-prefill")),
                ("c2/case.json",lambda x: x["argv"].remove("--verify-fake-bootstrap")),
                ("c2/case.json",lambda x: x["service"].update(fake_decode=True)),
                ("c2/result.bootstrap.json",lambda x: x.update(fake_prefill_requests=9)),
                ("c2/rows.jsonl",lambda x: x.update(fake_prefill_requests=8)),
            ):
                with self.subTest(stage=stage,name=name):
                    path=out/stage/name
                    original=path.read_bytes()
                    record=json.loads(original)
                    edit(record)
                    path.write_text(json.dumps(record),encoding="utf8")
                    try:
                        self.assertFalse(read_suite(out)[2]["complete"])
                    finally:
                        path.write_bytes(original)

    @unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires POSIX process groups")
    def test_managed_service_switch_and_cleanup(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.launch_script(port)
        out, _ = self.invoke("all", "--stages", "IFB,Prefill,Decode", attach=False)
        self.workbook(out, ["IFB", "Prefill", "Decode"])
        with socket.socket() as sock:
            sock.settimeout(1)
            self.assertNotEqual(sock.connect_ex(("127.0.0.1", port)), 0)


if __name__ == "__main__":
    if "--stub" in sys.argv:
        stub_server()
    else:
        unittest.main()
