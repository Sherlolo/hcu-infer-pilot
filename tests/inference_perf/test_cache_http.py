"""Loopback tests for controlled vLLM and SGLang token-ID traffic."""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
import cache_http


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, data, content_type):
        if self.headers.get("Authorization") != "Bearer mock-key":
            return self.send_error(401)
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/metrics":
            return self.reply(b"# HELP test\ntest_total 12.0\n", "text/plain")
        self.send_error(404)

    def do_POST(self):
        self.server.last = self.path, self.headers, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.reply(self.server.stream, "text/event-stream")


def stream(*events, done=True):
    lines = ["data: " + json.dumps(e) + "\n\n" for e in events]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


class CacheHTTPTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, BENCH_API_KEY="mock-key", NO_PROXY="*", no_proxy="*")
        env.start()
        self.addCleanup(env.stop)
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.server.server_port}/"
        worker = threading.Thread(target=self.server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)

    def request(self, framework, wire, output=2, rank=None):
        self.server.stream = wire
        # One tick per SSE line, including interleaved blank lines.
        with patch.object(cache_http, "monotonic", side_effect=range(100)):
            return cache_http.generate(self.base, framework, "test-model", [17, 23, 42], output, 30, rank=rank)

    def test_vllm_empty_first_token_and_separate_usage(self):
        data = stream(
            dict(id="cmpl-1", choices=[{"role": "assistant"}]),
            dict(id="cmpl-1", choices=[dict(text="")], usage=dict(prompt_tokens=3, completion_tokens=1)),
            dict(id="cmpl-1", choices=[dict(text="Paris", finish_reason="length")]),
            dict(id="cmpl-1", choices=[], usage=dict(prompt_tokens=3, completion_tokens=2,
                                                     prompt_tokens_details=dict(cached_tokens=2))))
        record = self.request("vllm", data, rank=0)
        self.assertEqual(record, dict(id="cmpl-1", prompt_tokens=3, completion_tokens=2,
                                      cached_tokens=2, dp_rank=None, ttft_s=3, latency_s=5))
        path, headers, body = self.server.last
        self.assertEqual(path, "/v1/completions")
        self.assertEqual(headers["X-data-parallel-rank"], "0")
        self.assertEqual(body, dict(model="test-model", prompt=[17, 23, 42], max_tokens=2, temperature=0,
                                    stream=True, add_special_tokens=False, ignore_eos=True,
                                    stream_options=dict(include_usage=True, continuous_usage_stats=True)))
        self.request("vllm", data)
        self.assertNotIn("X-data-parallel-rank", self.server.last[1])

    def test_vllm_hidden_single_token_and_missing_cache(self):
        data = stream(dict(choices=[dict(text="", finish_reason="length")], dp_rank=0),
                      dict(choices=[], usage=dict(prompt_tokens=3, completion_tokens=1)))
        record = self.request("vllm", data, output=1)
        self.assertEqual(record["ttft_s"], 1)
        self.assertEqual(record["dp_rank"], 0)
        self.assertIsNone(record["cached_tokens"])
        no_token = stream(dict(choices=[dict(role="assistant", finish_reason="length")]),
                          dict(choices=[], usage=dict(prompt_tokens=3, completion_tokens=1)))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.request("vllm", no_token, output=1)

    def test_sglang_optional_route_and_spec_counters(self):
        data = stream(dict(meta_info=dict(id="abc", prompt_tokens=3, completion_tokens=1)),
                      dict(meta_info=dict(id="abc", completion_tokens=2, finish_reason={"type": "length"},
                                          cached_tokens=0, dp_rank=1, spec_verify_ct=1,
                                          spec_num_correct_drafts=1, spec_num_proposed_drafts=3)))
        record = self.request("sglang", data, rank=1)
        self.assertEqual(record, dict(id="abc", prompt_tokens=3, completion_tokens=2, cached_tokens=0, dp_rank=1,
                                      spec_verify_ct=1, spec_num_correct_drafts=1, spec_num_proposed_drafts=3,
                                      ttft_s=1, latency_s=3))
        path, headers, body = self.server.last
        self.assertEqual(path, "/generate")
        self.assertNotIn("X-data-parallel-rank", headers)
        self.assertEqual(body, dict(input_ids=[17, 23, 42], stream=True, routed_dp_rank=1,
                                    sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True)))
        self.request("sglang", data)
        self.assertNotIn("routed_dp_rank", self.server.last[2])
        with self.assertRaisesRegex(ValueError, "rank"):
            self.request("sglang", data, rank=0)

    def test_missing_or_invalid_sse_evidence(self):
        finish = dict(choices=[dict(text="word", finish_reason="length")])
        usage = dict(choices=[], usage=dict(prompt_tokens=3, completion_tokens=2))
        for wire in (stream(finish), stream(usage), stream(finish, usage, done=False),
                     stream(finish, usage, {"error": "failed"}),
                     stream(dict(choices=[dict(text="word", finish_reason="error")]), usage),
                     stream(dict(choices=[dict(role="assistant", finish_reason="stop")]), usage),
                     stream(finish, dict(usage, usage=dict(prompt_tokens=4, completion_tokens=2))),
                     stream(finish, dict(usage, usage=dict(prompt_tokens=3, completion_tokens=1))),
                     stream(dict(finish, id="one"), dict(usage, id="two")),
                     b'data: invalid JSON\n\n'):
            with self.subTest(wire=wire), self.assertRaises(ValueError):
                self.request("vllm", wire)
        final = dict(prompt_tokens=3, completion_tokens=2, cached_tokens=0, finish_reason={"type": "length"})
        for fields in (dict(cached_tokens=True), dict(cached_tokens=4), dict(completion_tokens=1),
                       dict(finish_reason={"type": "abort"}), dict(finish_reason=None),
                       dict(spec_num_correct_drafts=2, spec_num_proposed_drafts=1)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.request("sglang", stream(dict(meta_info=dict(final, **fields))))

    def test_metrics_auth_and_http_failure(self):
        self.assertEqual(cache_http.get_metrics(self.base, 5), "# HELP test\ntest_total 12.0\n")
        with patch.dict(os.environ, BENCH_API_KEY=""):
            with self.assertRaises(HTTPError):
                cache_http.get_metrics(self.base, 5)
            with self.assertRaises(HTTPError):
                self.request("vllm", stream())
