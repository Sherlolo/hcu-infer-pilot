"""Exercise the native first-token path over loopback, through the Excel export."""
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch


KIT = Path(__file__).resolve().parents[2] / "skills"
sys.path.insert(0, str(KIT / "inference-perf-run" / "scripts"))
import controlled_prefill
import run_suite
from export_excel import load_workbook


MODEL = "/models/LocalCacheTest"
PAGE = 16


class NativeHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, value):
        data = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self.reply({})
        if self.path == "/server_info":
            return self.reply(dict(model_path=MODEL, context_length=2048,
                                   version="mock", tp_size=1, dp_size=1,
                                   disaggregation_mode="null", page_size=PAGE,
                                   disable_radix_cache=False, enable_cache_report=True))
        if self.path == "/v1/models":
            return self.reply(dict(data=[dict(id=MODEL, max_model_len=2048)]))
        self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/completions":
            return self.reply(dict(choices=[dict(text="Paris", finish_reason="stop")],
                                   usage=dict(completion_tokens=1)))
        if self.path != "/generate":
            return self.send_error(404)
        ids = tuple(body["input_ids"])
        # Compute hits from prior requests alone, without access to the target rate.
        pages = [ids[:n] for n in range(PAGE, len(ids), PAGE)]
        hits = max((len(p) for p in pages if p in self.server.cache), default=0)
        self.server.cache.update(pages)
        self.server.requests.append((body, hits))
        return self.reply(dict(meta_info=dict(id=str(len(self.server.requests)), dp_rank=0,
                                              prompt_tokens=len(ids), completion_tokens=1,
                                              cached_tokens=hits, finish_reason="length")))


class NativeCacheHTTPTest(unittest.TestCase):
    def test_first_token_preview_measure_audit_and_excel(self):
        with tempfile.TemporaryDirectory() as tmp, HTTPServer(("127.0.0.1", 0), NativeHandler) as server:
            server.cache, server.requests = set(), []
            worker = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
            worker.start()
            try:
                script = Path(tmp) / "serve.sh"
                script.write_text(f"sglang serve {MODEL} --host 127.0.0.1 --port {server.server_port}\n",
                                  encoding="utf8")
                out = Path(tmp) / "result"
                args = [str(script), "--attach", "--out", str(out), "--stages", "Prefill",
                        "--prefill-mode", "first-token", "--prefill-cache-hit-rate", "0.90",
                        "--concurrency", "1", "--input-len", "512", "--ready-timeout", "5",
                        "--case-timeout", "10", "--plan"]
                preview = io.StringIO()
                with contextlib.redirect_stdout(preview):
                    run_suite.run(run_suite.arguments(args))
                plan = json.loads(preview.getvalue().split("\n", 1)[1])
                self.assertEqual(plan["preview"]["prefill_method"], "first-token")
                self.assertEqual(plan["preview"]["total_requests"], 5)
                self.assertEqual(plan["config"]["launch_command"], {"Prefill": script.read_text()})
                self.assertFalse(out.exists())
                self.assertFalse(server.requests)

                # The controlled HTTP client uses standard JSON and no GPU/native bench.
                stdout = io.StringIO()
                with patch.dict(os.environ, BENCH_API_KEY="", NO_PROXY="*", no_proxy="*"), \
                     patch.dict(sys.modules, orjson=json), \
                     patch.object(run_suite, "record_hardware", return_value={}), \
                     patch.object(controlled_prefill, "token_pool", return_value=list(range(4096))), \
                     contextlib.redirect_stdout(stdout):
                    command = shlex.split(plan["run_command"])[3:]
                    path = run_suite.run(run_suite.arguments(command))
                report = json.loads(stdout.getvalue().splitlines()[-1])
            finally:
                server.shutdown()
                worker.join()

            self.assertEqual(len(server.requests), 1 + 2 + 2 + 5)
            for body, _ in server.requests:
                self.assertEqual(set(body), {"input_ids", "stream", "routed_dp_rank", "sampling_params"})
                self.assertEqual(body["sampling_params"]["max_new_tokens"], 1)
            hits = [hit for body, hit in server.requests if len(body["input_ids"]) == 512]
            self.assertCountEqual(hits, [448] + [464] * 4)
            self.assertEqual(sum(hits) / (512 * 5), .9)

            manifest = json.loads((out / "manifest.json").read_text("utf8"))
            self.assertEqual(manifest["plan_id"], plan["plan_id"])
            self.assertTrue(manifest["matched_preview"])
            audit = json.loads((out / "audit.json").read_text("utf8"))
            self.assertTrue(audit["complete"])
            self.assertEqual(len(audit["cases"]), 1)
            self.assertTrue(audit["cases"][0]["raw_verified"])
            self.assertEqual(audit["summary_sources"]["3"]["method"], "first-token")
            row = report["summary"]["Prefill"]
            self.assertEqual((row["method"], row["completed"], row["cache_fraction"]),
                             ("first-token", 5, .9))
            book = load_workbook(path, data_only=True)
            try:
                self.assertEqual(book["性能总表"]["D3"].value, .9)
                self.assertIn("在线首 token", book["性能总表"]["F3"].value)
                self.assertEqual(book["测试明细"]["K13"].value, .9)
                self.assertEqual(book["测试明细"]["F13"].value, 5)
            finally:
                book.close()
