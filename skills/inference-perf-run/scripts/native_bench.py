"""Plan or execute one validated native serving benchmark case."""
import argparse
import os
from functools import lru_cache
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import decode_counters
from fake_decode import check_service, native_row, verify_config


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=["sglang", "vllm"], required=True)
    parser.add_argument("--kind", choices=["IFB", "Prefill", "Decode"], default="IFB")
    parser.add_argument("--stage-evidence", help="optional operator notes, never a substitute for checking server_info")
    parser.add_argument("--prefill-mode", choices=["first-token", "dedicated"])
    parser.add_argument("--sglang-pd-backend", choices=["mooncake"])
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer")
    parser.add_argument("--input-len", type=int, default=131072)
    parser.add_argument("--output-len", type=int)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--requests", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--legacy-sglang", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="one request at C=1; never enters summary")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--allow-flush-cache", action="store_true", help="dedicated SGLang service only")
    cache.add_argument("--disable-flush-cache", action="store_true", help="default for SGLang")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.prefill_mode is None:
        args.prefill_mode = "dedicated" if args.sglang_pd_backend and args.kind == "Prefill" else "first-token"
    if args.sglang_pd_backend and not (args.framework == "sglang" and (args.kind == "Decode"
                                      or (args.kind == "Prefill" and args.prefill_mode == "dedicated"))):
        parser.error("--sglang-pd-backend requires dedicated SGLang Prefill or Decode")
    url = urlsplit(args.url)
    if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
            or url.query or url.fragment):
        parser.error("use an HTTP(S) base URL without credentials, query or fragment")
    if args.output_len is None:
        args.output_len = 1 if args.kind == "Prefill" else 1024
    if min(args.input_len, args.output_len, args.concurrency) < 1:
        parser.error("lengths and concurrency must be positive")
    if args.kind == "Prefill" and args.output_len != 1:
        parser.error("online Prefill requires --output-len 1")
    if args.kind != "Prefill" and (args.output_len < 2 or args.prefill_mode != "first-token"):
        parser.error("Decode/IFB requires at least two output tokens and no dedicated Prefill mode")
    if args.framework != "sglang" and (args.legacy_sglang or args.allow_flush_cache or args.disable_flush_cache):
        parser.error("legacy and cache flush flags are SGLang only")
    if args.smoke and args.concurrency != 1:
        parser.error("--smoke requires --concurrency 1")
    expected = 1 if args.smoke else 5 * args.concurrency
    if args.requests is not None and args.requests != expected:
        parser.error(f"expected --requests {expected} at concurrency {args.concurrency}")
    args.requests = expected
    if args.seed is None:
        args.seed = 14581 + args.concurrency + {"IFB":0, "Prefill":100000, "Decode":200000}[args.kind] + (300000 if args.smoke else 0)
    if not 0 <= args.seed < 2 ** 32:
        parser.error("seed must be a nonnegative 32-bit integer")
    args.url = args.url.rstrip("/")
    args.method = {"Prefill": args.prefill_mode, "Decode": "fake-decode", "IFB": "IFB"}[args.kind]
    return args


def has_flag(help_text, flag):
    return bool(re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text))


@lru_cache(maxsize=4)
def client_help(client):
    def read_help(option):
        return subprocess.check_output([*client, option], text=True, stderr=subprocess.STDOUT, timeout=240)

    text = read_help("--help")
    # Newer vLLM versions list argument groups only in the default help.
    if client == ("vllm", "bench", "serve") and not has_flag(text, "--backend"):
        text = read_help("--help=all")
    return text


def compat_tokenizer(model):
    """Derive the only automatic tokenizer override without probing a recorded host path."""
    return str(PurePosixPath(model) / "tokenizer-compat")


def build_command(args):
    if args.framework == "sglang":
        module = "sglang.bench_serving" if args.legacy_sglang else "sglang.benchmark.serving"
        client = [sys.executable, "-m", module]
        cmd = [sys.executable, str(Path(__file__).with_name("bench_capture.py")), module]
        opts = ["--backend", "sglang", "--dataset-name", "random-ids", "--tokenize-prompt",
                "--random-range-ratio", "1", "--output-file", str(args.out / "result.jsonl"),
                "--output-details", "--warmup-requests", "0"]
        if args.kind == "Decode" or args.prefill_mode == "dedicated":
            # On the dedicated P service this passes the fake *peer* bootstrap
            # address. The real server must still run in prefill mode.
            opts.append("--fake-prefill")
            if args.sglang_pd_backend:
                cmd.append("--verify-fake-bootstrap")
        if args.kind != "Decode":
            opts.append("--cache-report")
    else:
        client = ["vllm", "bench", "serve"]
        cmd = [sys.executable, str(Path(__file__).with_name("bench_capture.py")), *client]
        metrics = {"Prefill": "ttft", "Decode": "tpot", "IFB": "ttft,tpot"}[args.kind]
        opts = ["--backend", "openai", "--endpoint", "/v1/completions",
                "--temperature", "0", "--dataset-name", "random", "--ignore-eos",
                "--random-range-ratio", "0", "--random-prefix-len", "0", "--num-warmups", "0",
                "--save-result", "--result-dir", str(args.out), "--result-filename", "result.json",
                "--save-detailed", "--percentile-metrics", metrics, "--metric-percentiles", "50,95,99"]
    help_text = None
    if args.execute:
        help_text = client_help(tuple(client))
    if args.framework == "sglang":
        if args.allow_flush_cache:
            if help_text is None or has_flag(help_text, "--flush-cache"):
                opts.append("--flush-cache")
        elif help_text is not None and has_flag(help_text, "--disable-flush-cache"):
            opts.append("--disable-flush-cache")
        elif help_text is not None and not has_flag(help_text, "--flush-cache"):
            raise ValueError("client cache policy unknown; use an isolated instance and --allow-flush-cache")
    opts.extend(["--model", args.model, "--base-url", args.url, "--seed", str(args.seed),
                 "--random-input-len", str(args.input_len), "--random-output-len", str(args.output_len),
                 "--max-concurrency", str(args.concurrency), "--request-rate", "inf",
                 "--num-prompts", str(args.requests)])
    if (args.framework == "vllm" and not args.smoke and args.kind != "Decode"
            and help_text is not None and has_flag(help_text, "--ready-check-timeout-sec")):
        opts.extend(["--ready-check-timeout-sec", "0"])
    if args.tokenizer:
        opts.extend(["--tokenizer", args.tokenizer])
    elif args.framework == "vllm" and args.execute:
        compat = compat_tokenizer(args.model)
        if (not (Path(args.model) / "tokenizer.json").exists()
                and (Path(compat) / "tokenizer.json").is_file()):
            opts.extend(["--tokenizer", compat])
    # The suite already sent a separate smoke request. Do not let the
    # client's readiness probe pollute the isolated Decode counter interval.
    if (args.framework == "vllm" and args.kind == "Decode" and not args.smoke
            and help_text is not None and has_flag(help_text, "--ready-check-timeout-sec")):
        opts.extend(["--ready-check-timeout-sec", "0"])
    if help_text is not None:
        missing = [v for v in opts if v.startswith("--") and not has_flag(help_text, v)]
        if missing:
            raise ValueError("local benchmark lacks flags: " + ", ".join(missing))
    return cmd + opts


def read_events(path):
    if not path.exists():
        return []
    events, seen = [], {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            event = json.loads(line)
            rid = event.get("id")
            if rid:
                if rid in seen:
                    if seen[rid] != event:
                        raise ValueError("conflicting final responses for the same id")
                    continue
                seen[rid] = event
            events.append(event)
    return events


def verify_fake_requests(args, service, events):
    """The service uses a real transfer backend. Require proof for every simulated request."""
    if (args.framework != "sglang" or args.sglang_pd_backend != "mooncake"
            or args.kind not in ("Prefill", "Decode") or service.get("role") != args.kind.lower()
            or service.get("backend") != "mooncake" or service.get("fake_decode") is not False
            or service.get("requires_fake_prefill") is not True):
        raise ValueError("fake peer check requires the planned Mooncake service")
    proof = args.out / "result.bootstrap.json"
    if not proof.is_file() or proof.is_symlink():
        raise ValueError("missing local fake bootstrap evidence")
    counts = json.loads(proof.read_text(encoding="utf-8"))
    if (not isinstance(counts, dict) or set(counts) != {"generate_requests", "fake_prefill_requests"}
            or any(type(n) is not int or n != args.requests for n in counts.values())):
        raise ValueError("fake bootstrap counts differ from planned requests")
    if len(events) != args.requests or any(
            not isinstance(event.get("id"), str) or not event["id"]
            or event.get("prompt_tokens") is None or event.get("completion_tokens") is None
            for event in events):
        raise ValueError("incomplete final responses for simulated requests")


def read_result(args, service):
    path = args.out / ("result.jsonl" if args.framework == "sglang" else "result.json")
    with path.open(encoding="utf-8") as source:
        result = json.load(source)  # exactly one native run in this new case directory
    if not isinstance(result, dict):
        raise ValueError("expected one native result object")
    if result.get("server_info") is not None:
        reported = verify_config(result["server_info"], args.framework, args.model, args.kind,
                                 args.input_len, args.output_len, args.prefill_mode, service.get("reported_context"),
                                 args.sglang_pd_backend)
        if reported["model_path"] != service["model_path"]:
            raise ValueError("server model changed during test")
    for key, expected in (("seed", args.seed), ("num_warmups", 0), ("warmup_requests", 0)):
        if key in result and result[key] != expected:
            raise ValueError(f"{key} differs from test configuration")
    event_path = path.with_suffix(".spec")
    if args.sglang_pd_backend and (event_path.is_symlink() or not event_path.is_file()):
        raise ValueError("missing local final responses for simulated requests")
    events = read_events(event_path)
    if args.sglang_pd_backend:
        verify_fake_requests(args, service, events)
    elif service.get("requires_fake_prefill") or (args.framework == "sglang" and args.kind == "Decode"
                                                  and service.get("backend") != "fake"):
        raise ValueError("unverified SGLang fake peer")
    if args.framework == "vllm" and args.kind == "Decode" and not args.smoke:
        decode_counters.reconcile(args.out / "decode_metrics.json", result,
                                  args.requests * args.input_len, args.requests * args.output_len)
    row = native_row(result, args.requests, args.input_len, args.output_len, args.concurrency,
                     args.kind, method=args.method, events=events, smoke=args.smoke)
    row.update(evidence=str(path.resolve()), method=args.method, seed=args.seed, warmups=0,
               model=args.model, framework=args.framework, smoke=args.smoke,
               dataset="random-ids" if args.framework == "sglang" else "random",
               cache_policy="flush" if args.allow_flush_cache else "keep")
    if args.sglang_pd_backend:
        row["fake_prefill_requests"] = args.requests
        row["note"] += f"。Mooncake 服务，已核验 {args.requests} 个请求的模拟对端"
    if service.get("version"):
        row["framework_version"] = service["version"]
    if args.framework == "vllm":
        row["temperature"] = 0
    if args.stage_evidence:
        row["note"] = "。".join(filter(None, [row["note"], args.stage_evidence]))
    return row


def main(argv=None):
    args = parse_args(argv)
    command = build_command(args)
    print(json.dumps(command), flush=True)
    if not args.execute:
        return
    service = check_service(args.framework, args.url, args.input_len + args.output_len,
                            model=args.model, kind=args.kind, input_len=args.input_len,
                            prefill_mode=args.prefill_mode, sglang_pd_backend=args.sglang_pd_backend)
    args.out.mkdir(parents=True, exist_ok=False)
    case = dict(argv=command, kind=args.kind, stage_evidence=args.stage_evidence, service=service,
                method=args.method, seed=args.seed, warmups=0, requests=args.requests,
                concurrency=args.concurrency, input_len=args.input_len, output_len=args.output_len,
                smoke=args.smoke, allow_flush_cache=args.allow_flush_cache)
    if args.sglang_pd_backend:
        case["sglang_pd_backend"] = args.sglang_pd_backend
    (args.out / "case.json").write_text(json.dumps(case, indent=2, allow_nan=False), encoding="utf-8")
    decode = args.framework == "vllm" and args.kind == "Decode" and not args.smoke
    before = decode_counters.snapshot(args.url) if decode else {}
    with (args.out / "client.log").open("wb") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                       timeout=int(os.environ.get("PERF_CASE_TIMEOUT","7200")))
    if before:
        counts = {"before": before, "after": decode_counters.snapshot(args.url)}
        (args.out / "decode_metrics.json").write_text(json.dumps(counts), encoding="utf-8")
    row = read_result(args, service)
    payload = json.dumps(row, ensure_ascii=False, allow_nan=False)
    (args.out / "rows.jsonl").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)
    if not args.smoke and not row["eligible"]:
        raise SystemExit("ineligible result; inspect rows.jsonl and client.log before continuing")


if __name__ == "__main__":
    main()
