"""Benchmark SGLang /generate IFB with fixed-length token-ID prompts."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import statistics
import threading
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


def check_metadata(meta, output):
    """Optional counters must be usable if reported. Absent counters stay unknown."""
    for name in ("spec_num_correct_drafts", "spec_num_proposed_drafts", "spec_verify_ct"):
        value = meta.get(name)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"invalid {name}")
    correct = meta.get("spec_num_correct_drafts")
    proposed = meta.get("spec_num_proposed_drafts")
    if correct is not None and proposed is not None and correct > proposed:
        raise ValueError("accepted drafts exceed proposed drafts")
    for name, high in (("spec_accept_rate", 1), ("spec_accept_length", output)):
        value = meta.get(name)
        if value is not None and (type(value) not in (int, float) or not 0 <= value <= high):
            raise ValueError(f"invalid {name}")


def parse_stream(response, input_len, output_len):
    counts = []
    meta = {}
    done = finished = False
    for raw in response:
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError(str(event["error"])[:180])
        fields = event.get("meta_info", {})
        if fields.get("error"):
            raise ValueError(str(fields["error"])[:180])
        for reason in (fields.get("finish_reason"), event.get("finish_reason")):
            if reason is None:
                continue
            status = reason.get("type") if isinstance(reason, dict) else reason
            if status not in ("length", "stop", "max_tokens", "eos", "eos_token"):
                raise ValueError(f"unsuccessful stream finish: {status}")
            finished = True
        meta.update(fields)
        if "prompt_tokens" in fields:
            prompt = fields["prompt_tokens"]
            if type(prompt) is not int or prompt != input_len:
                raise ValueError("actual prompt token count differs from requested length")
        previous = counts[-1][1] if counts else 0
        n = fields.get("completion_tokens", previous)
        if type(n) is not int or not previous <= n <= output_len:
            raise ValueError("invalid or decreasing completion token count")
        if n > previous:
            counts.append((time.monotonic(), n))
    if not counts or not (done or finished):
        raise ValueError("incomplete token stream")
    if counts[-1][1] != output_len or meta.get("prompt_tokens") != input_len:
        raise ValueError("actual token count differs from requested length")
    cache = meta.get("cached_tokens")
    if cache is not None and (type(cache) is not int or not 0 <= cache <= input_len):
        raise ValueError("invalid cached_tokens")
    check_metadata(meta, output_len)
    return dict(events=counts, input=input_len, cached=cache, output=counts[-1][1],
                correct=meta.get("spec_num_correct_drafts"), proposed=meta.get("spec_num_proposed_drafts"),
                verify=meta.get("spec_verify_ct"), accepted_length=meta.get("spec_accept_length"),
                accepted_rate=meta.get("spec_accept_rate"))


def request_one(args, ids):
    # The CLI passes already validated JSON bytes. Avoid re-encoding 128K integers
    # during the measured interval or keeping all prompts in memory.
    if not isinstance(ids, bytes):
        ids = json.dumps(ids).encode()
    sampling = json.dumps({"temperature": 0, "max_new_tokens": args.output_len, "ignore_eos": True})
    payload = b'{"input_ids":' + ids + b',"stream":true,"sampling_params":' + sampling.encode() + b'}'
    headers = {"Content-Type": "application/json"}
    if os.getenv("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    req = urllib.request.Request(args.url.rstrip("/") + "/generate", payload, headers)
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as response:
            result = parse_stream(response, args.input_len, args.output_len)
        return dict(ok=True, start=start, end=time.monotonic(), **result)
    except Exception as error:
        return dict(ok=False, start=start, end=time.monotonic(), error=str(error)[:250])


def percentiles(values, suffix):
    ordered = sorted(values)
    result = {"mean_" + suffix: statistics.mean(values), "median_" + suffix: statistics.median(values)}
    for p in (95, 99):
        index = (len(values) - 1) * p / 100
        lo = math.floor(index)
        result[f"p{p}_{suffix}"] = ordered[lo] + (ordered[math.ceil(index)] - ordered[lo]) * (index - lo)
    return result


def peak_tokens(records):
    arrivals = []
    for request in records:
        previous = 0
        for stamp, cumulative in request["events"]:
            arrivals.append((stamp, cumulative - previous))
            previous = cumulative
    arrivals.sort()
    left = total = peak = 0
    for stamp, delta in arrivals:
        total += delta
        while arrivals[left][0] <= stamp - 1:
            total -= arrivals[left][1]
            left += 1
        peak = max(peak, total)
    return peak


def summarize(args, records, concurrency):
    start = min(r["start"] for r in records)
    elapsed = max(r["end"] for r in records) - start
    if elapsed <= 0:
        raise ValueError("nonpositive wall time")
    ok = [r for r in records if r["ok"]]
    inp = sum(r["input"] for r in ok)
    out = sum(r["output"] for r in ok)
    waves = getattr(args, "waves", 5)
    smoke = getattr(args, "smoke", False)
    planned = concurrency * waves
    row = dict(type="IFB", concurrency=concurrency, requests=len(records), planned_requests=planned,
               completed=len(ok), success=len(ok) / len(records), input_len=args.input_len,
               output_len=args.output_len, sending="保持固定并发", duration_s=elapsed,
               total_input_tokens=inp, total_output_tokens=out, temperature=0,
               avg_concurrency=sum(r["end"] - r["start"] for r in records) / elapsed,
               framework="sglang", method="stream-IFB", warmups=0, smoke=smoke,
               eligible=not smoke and waves == 5 and len(ok) == planned == len(records), rps=len(ok) / elapsed)
    notes = []
    if smoke:
        notes.append("冒烟检查，不参加正式测试")
    elif waves != 5:
        notes.append(f"自定义请求数为并发的 {waves} 倍，仅供诊断")
    if len(ok) != planned:
        notes.append(f"未完成计划请求，成功 {len(ok)}/{planned}")
    if ok:
        if all(all(r.get(k) is not None for k in ("correct", "proposed", "verify")) for r in ok):
            proposed = sum(r["proposed"] for r in ok)
            verifies = sum(r["verify"] for r in ok)
            if proposed > 0 and verifies > 0:
                row["acceptance"] = f'{sum(r["correct"] for r in ok) / proposed:.2%} / {out / verifies:.3f}'
        row.update(input_all=inp / elapsed, output_tps=out / elapsed, total_tps=(inp + out) / elapsed)
        row.update(percentiles([(r["events"][0][0] - r["start"]) * 1000 for r in ok], "ttft"))
        if all(r["cached"] is not None for r in ok):
            cached = sum(r["cached"] for r in ok)
            row.update(cached_tokens=cached, input_new=(inp - cached) / elapsed, cache_hit=cached / inp)
        else:
            notes.append("缺少实测缓存计数，缓存命中率与新增输入吞吐留空")
        # Do not report zero TPOT for a buffered response or silently drop
        # unobservable samples from the latency distribution.
        if all(r["output"] > 1 and r["events"][0][1] == 1 and
               r["events"][-1][0] > r["events"][0][0] for r in ok):
            row.update(percentiles([(r["events"][-1][0] - r["events"][0][0]) * 1000 / (r["output"] - 1)
                                    for r in ok], "tpot"))
        else:
            notes.append("有请求无法分别观测首末 token，整档 TPOT 留空。TTFT 按首个非空响应块计算")
        if elapsed >= 1:
            row["peak_tps"] = peak_tokens(ok)
            notes.append("峰值为客户端 1 秒滑动窗口输出 token/s")
    if notes:
        row["note"] = "。".join(notes)
    return row


def index_prompts(path, required, input_len):
    """Validate before sending traffic. Store offsets and hashes, not Python int arrays."""
    index = []
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                break
            digest.update(raw)
            line = raw.removeprefix(b"\xef\xbb\xbf").strip()
            if not line:
                continue
            count += 1
            if count > required:
                continue
            ids = json.loads(line.decode("utf-8"))
            if not isinstance(ids, list) or len(ids) != input_len or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError(f"invalid prompt {count}, expected {input_len} nonnegative token IDs")
            index.append((offset, len(raw), hashlib.sha256(raw).digest()))
    if count < required:
        raise ValueError(f"need {required} valid fixed-length prompts, got {count}")
    info = {"prompts_sha256": digest.hexdigest()}
    metadata = Path(str(path) + ".meta.json")
    if metadata.exists():
        meta = json.loads(metadata.read_text(encoding="utf-8"))
        if (not isinstance(meta, dict) or meta.get("prompts_sha256") != info["prompts_sha256"]
                or meta.get("count") != count or meta.get("length") != input_len
                or type(meta.get("seed")) is not int or type(meta.get("shared_prefix")) is not int
                or not 0 <= meta["shared_prefix"] <= input_len
                or not isinstance(meta.get("round_id"), str) or not meta["round_id"].strip()):
            raise ValueError("prompt metadata or checksum mismatch")
        info.update({key: meta[key] for key in ("seed", "shared_prefix", "round_id")})
    return index, info


def run_level(args, prompts, concurrency, offset_rows):
    # Keep at most C requests active. Stop issuing new requests on first failure,
    # but drain in-flight calls and preserve their results in the denominator.
    remaining = iter(enumerate(prompts))
    lock = threading.Lock()
    stop = threading.Event()
    results = {}

    def worker():
        with args.prompts.open("rb") as stream:
            while not stop.is_set():
                with lock:
                    item = next(remaining, None)
                if item is None:
                    break
                i, (offset, size, expected) = item
                stream.seek(offset)
                raw = stream.read(size)
                if hashlib.sha256(raw).digest() != expected:
                    stop.set()
                    raise ValueError("prompt file changed after validation")
                if stop.is_set():
                    break
                record = request_one(args, raw.removeprefix(b"\xef\xbb\xbf").strip())
                record["prompt_row"] = offset_rows + i + 1
                if not record["ok"]:
                    stop.set()
                with lock:
                    results[i] = record

    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        futures = [pool.submit(worker) for _ in range(concurrency)]
        for future in futures:
            future.result()
    return [results[i] for i in sorted(results)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--prompts", type=Path, required=True, help="JSONL arrays of tokenizer IDs, one per request")
    p.add_argument("--kind", choices=["IFB"], default="IFB")
    p.add_argument("--concurrency", help="comma-separated levels, default: 1,2,4,8")
    p.add_argument("--input-len", type=int, default=131072)
    p.add_argument("--output-len", type=int, default=1024)
    p.add_argument("--waves", type=int, help="requests per level = waves * C, default 5; custom runs are diagnostic")
    p.add_argument("--smoke", action="store_true", help="one diagnostic request at concurrency 1")
    p.add_argument("--timeout", type=int, default=120, help="socket timeout in seconds")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    try:
        url = urlsplit(args.url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                or url.query or url.fragment):
            p.error("use an HTTP(S) base URL without credentials, query or fragment")
        if args.concurrency is None:
            args.concurrency = "1" if args.smoke else "1,2,4,8"
        if args.waves is None:
            args.waves = 1 if args.smoke else 5
        levels = [int(v) for v in args.concurrency.split(",")]
        if args.smoke and (levels != [1] or args.waves != 1):
            p.error("--smoke requires --concurrency 1 and --waves 1")
        if min(levels + [args.waves, args.input_len, args.output_len, args.timeout]) < 1 or len(set(levels)) != len(levels):
            p.error("lengths, waves and unique concurrency levels must be positive")
        index, info = index_prompts(args.prompts, sum(levels) * args.waves, args.input_len)
    except (OSError, ValueError) as error:
        p.error(str(error))
    args.out.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "url"}
    config.update(info, temperature=0, ignore_eos=True)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    offset = 0
    for level in levels:
        count = level * args.waves
        print(f"IFB concurrency={level} num_prompts={count}", flush=True)
        records = run_level(args, index[offset:offset + count], level, offset)
        evidence = f"c{level}.json"
        with (args.out / evidence).open("x", encoding="utf-8") as f:
            json.dump(records, f, allow_nan=False)
        row = summarize(args, records, level)
        row.update(info, evidence=str((args.out / evidence).resolve()),
                   prompt_first_row=records[0]["prompt_row"], prompt_last_row=records[-1]["prompt_row"])
        with (args.out / "rows.jsonl").open("a", encoding="utf-8") as f:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
        if row["completed"] != count:
            raise SystemExit(f"request failure at concurrency {level}; see {evidence}")
        offset += count


if __name__ == "__main__":
    main()
