"""Controlled, fixed-concurrency token-ID workloads for vLLM and SGLang IFB.

Both live collection and offline export replay the same request plan. Only
warmups are rank-directed. Ordinary traffic stays under the server scheduler.
"""
import json
import math
import random
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cache_http
import cache_metrics
import concurrency_search
from bench_stage import save
from bench_stream import check_metadata, percentiles
from fake_decode import native_row
from prefix_probe import request_hash, token_pool
from service_probe import annotate, valid_probe

CLIENT = "controlled-stream-v1"


def read(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing local cache evidence: {path.name}")
    return json.loads(path.read_text(encoding="utf8"))


def layout(info, report, kind, isl, osl, rate):
    cfg = report["effective"]
    fw = info["framework"]
    if (kind not in ("IFB", "Prefill") or fw not in ("sglang", "vllm")
            or (kind == "Prefill" and (fw != "vllm" or osl != 1))
            or (kind == "IFB" and osl < 2)
            or info["role"] != "IFB" or report["fake_decode"] is not False
            or "role" not in report or report["role"] not in (None, "", "null", "none")
            or (fw == "vllm" and (report.get("backend") or report["role"]))
            or (fw == "sglang" and ("disaggregation_mode" not in cfg
                                    or report["role"] != cfg["disaggregation_mode"]))
            or report["framework"] != fw or report["model"] != info["model"]
            or report["reported_context"] < isl + osl or not valid_probe(report.get("smoke"))):
        raise ValueError("controlled streaming requires a verified regular service")
    if type(rate) not in (float, int) or not 0 <= rate < 1:
        raise ValueError("invalid cache target")
    if rate and (cfg.get("disable_radix_cache") or cfg.get("enable_prefix_caching") is False):
        raise ValueError("prefix caching is disabled")
    dp = cfg.get("dp_size", 1)
    if type(dp) is not int or dp < 1:
        raise ValueError("invalid DP width")
    if fw == "sglang" and cfg.get("attn_dp_size") is not None:
        # In older SGLang builds DP attention was folded into dp_size.
        if type(cfg["attn_dp_size"]) is not int or cfg["attn_dp_size"] < 1:
            raise ValueError("invalid attention DP width")
        dp *= cfg["attn_dp_size"]
    if fw == "vllm" and info.get("replicas", 1) != dp:
        raise ValueError("DP width differs from the launch script, check --data-parallel-size")
    shared = round(isl*rate)
    if rate and not 0 < shared < isl:
        raise ValueError("target requires a nonempty prefix and fresh suffix")
    return dp, shared


def samples(pool, seed, length, shared, total):
    """Fresh random IDs throughout each tail, with distinct boundary tokens."""
    rng = random.Random(seed)
    prefix = rng.choices(pool, k=shared)
    if total > len(pool):
        raise ValueError("not enough unique suffix markers")
    for marker in rng.sample(pool, total):
        yield prefix + [marker] + rng.choices(pool, k=length-shared-1)


def counters(base, dp, previous=None, expected=0):
    # Logging can lag the last SSE response. Never include this wait in throughput.
    limit = time.monotonic() + 15
    while True:
        snap = cache_metrics.snapshot(cache_http.get_metrics(base, 15), dp)
        if previous is None:
            return snap
        change = sum(snap["queries"]) - sum(previous["queries"])
        if not 0 <= change < expected or time.monotonic() >= limit:
            return snap
        time.sleep(.2)


def measure(folder, base, plan, pool, timeout):
    fw, dp, warm = plan["framework"], plan["dp"], plan["warmups"]
    isl, osl, n = plan["input_len"], plan["output_len"], plan["requests"]
    prepared, digests = [], []
    for i, ids in enumerate(samples(pool, plan["seed"], isl, plan["shared"], warm+n)):
        digests.append(request_hash(ids))
        prepared.append(cache_http.prepare(base, fw, plan["model_id"], ids, 1 if i < warm else osl,
                                           rank=i % dp if i < warm and dp > 1 else None))
    deadline = time.monotonic() + timeout

    def remaining():
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise TimeoutError("cache trial timed out")
        return seconds
    folder.mkdir()
    save(folder / "case.json", plan)
    snapshots = [counters(base, dp)] if fw == "vllm" else []
    warmups = []
    for i in range(warm):
        rank = i % dp
        meta = cache_http.send(prepared[i], remaining())
        warmups.append(dict(digest=digests[i], rank=rank, meta=meta))
        if fw == "vllm":
            snapshots.append(counters(base, dp, snapshots[-1], isl))
        save(folder / "warmup.json", dict(requests=warmups, snapshots=snapshots))
        verify_warmup(warmups[-1], snapshots, fw, dp, rank, isl)
    if not warm:
        save(folder / "warmup.json", dict(requests=[], snapshots=snapshots))

    def worker(i):
        start = time.monotonic() - origin
        meta = cache_http.send(prepared[i], remaining())
        return dict(start=start, end=time.monotonic()-origin, digest=digests[i], meta=meta)

    with ThreadPoolExecutor(max_workers=plan["concurrency"]) as executor:
        origin = time.monotonic()
        rows = list(executor.map(worker, range(warm, warm+n), timeout=remaining()))
    save(folder / "result.json", rows)
    if fw == "vllm":
        save(folder / "after.json", counters(base, dp, snapshots[-1], n*isl))


def verify_warmup(event, snapshots, fw, dp, rank, isl):
    meta = event["meta"]
    if event["rank"] != rank or meta["prompt_tokens"] != isl or meta["completion_tokens"] != 1:
        raise ValueError("warmup shape or rank mismatch")
    if fw == "vllm":
        cache_metrics.delta(snapshots[-2], snapshots[-1], dp, isl, 1, rank)
    elif dp > 1 and meta.get("dp_rank") != rank:
        raise ValueError("unverified SGLang DP warmup rank")


def verify_case(folder, info, report, kind, isl, osl, c, rate, *, live=None):
    dp, shared = layout(info, report, kind, isl, osl, rate)
    fw, n, warm = info["framework"], 5*c, 2*dp if shared else 0
    smoke = read(folder.parent / "smoke.json")
    if (smoke.get("prompt_tokens") != min(128, isl)
            or smoke.get("completion_tokens") != min(8, osl)
            or not 0 < smoke["ttft_s"] <= smoke["latency_s"] < math.inf):
        raise ValueError("missing or invalid cache trial smoke")
    params = read(folder.parent / "inputs.json")
    pool = read(folder.parent / "pool.json")
    if (not isinstance(pool, list) or not pool or any(type(v) is not int or v < 0 for v in pool)
            or len(set(pool)) != len(pool) or request_hash(pool) != params["pool_hash"]):
        raise ValueError("invalid token pool")
    seed = f"{params['round']}:{kind}:{c}"
    plan = dict(client=CLIENT, kind=kind, framework=fw, model=info["model"],
                model_id=report.get("request_model", info["model"]), dp=dp, seed=seed,
                input_len=isl, output_len=osl, shared=shared, target_cache_hit=rate,
                warmups=warm, requests=n, concurrency=c)
    if live:
        measure(folder, live[0], plan, pool, live[1])
    if read(folder / "case.json") != plan:
        raise ValueError("cache case differs from plan")
    before = read(folder / "warmup.json")
    snapshots, warmups = before["snapshots"], before["requests"]
    if len(warmups) != warm or len(snapshots) != (warm+1 if fw == "vllm" else 0):
        raise ValueError("incomplete warmup or counter evidence")
    rebuilt = samples(pool, seed, isl, shared, warm+n)
    for i, event in enumerate(warmups):
        if event["digest"] != request_hash(next(rebuilt)):
            raise ValueError("warmup prompt mismatch")
        verify_warmup(event, snapshots[:i+2], fw, dp, i % dp, isl)

    rows = read(folder / "result.json")
    if not isinstance(rows, list) or len(rows) != n:
        raise ValueError("wrong formal sample count")
    events, intervals, ttft, tpot = [], [], [], []
    for entry, ids in zip(rows, rebuilt):
        meta = entry["meta"]
        start, end = entry["start"], entry["end"]
        first, last = meta["ttft_s"], meta["latency_s"]
        if (entry["digest"] != request_hash(ids)
                or any(type(x) not in (int, float) or not math.isfinite(x)
                       for x in (start, end, first, last))
                or not (0 <= start < end and 0 < first <= last <= end-start+1e-6)
                or (osl > 1 and first >= last)
                or meta.get("prompt_tokens") != isl or meta.get("completion_tokens") != osl):
            raise ValueError("invalid prompt, timing or token count")
        if meta.get("dp_rank") is not None and not 0 <= meta["dp_rank"] < dp:
            raise ValueError("invalid response DP rank")
        check_metadata(meta, osl)
        intervals.extend([(start, 1), (end, -1)])
        ttft.append(first*1000)
        if osl > 1:
            tpot.append((last-first)*1000/(osl-1))
        events.append(meta)
    ids = [e["id"] for e in events if e.get("id") is not None]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate formal response IDs")
    active = 0
    for _, change in sorted(intervals):
        active += change
        if active > c:
            raise ValueError("exceeded planned concurrency")
    duration = max(e["end"] for e in rows)
    result = dict(completed=n, total_input_tokens=n*isl, total_output_tokens=n*osl,
                  input_lens=[isl]*n, output_lens=[osl]*n, duration=duration,
                  concurrency=sum(e["end"]-e["start"] for e in rows)/duration,
                  **percentiles(ttft, "ttft_ms"))
    if tpot:
        result.update(percentiles(tpot, "tpot_ms"))
    if fw == "vllm":
        result["total_cached_tokens"] = cache_metrics.delta(
            snapshots[-1], read(folder / "after.json"), dp, isl, n)
    elif any(e.get("cached_tokens") is None for e in events):
        raise ValueError("missing SGLang cached_tokens")
    row = native_row(result, n, isl, osl, c, kind, events=events)
    row.update(output_tps=n*osl/duration, total_tps=n*(isl+osl)/duration)
    row.update(method="first-token" if kind == "Prefill" else "IFB", model=info["model"],
               framework=fw, dataset=CLIENT, cache_policy="controlled-prefix", temperature=0,
               seed=seed, target_cache_hit=rate, prefix_warmups=warm, smoke=False,
               evidence=str(folder / "result.json"))
    row["note"] += (f" 共享前缀目标 {rate:.2%}，实测 {row['cache_hit']:.4%}，"
                    f"预热 {warm} 条另计。")
    return annotate(row, info, report)


def run_grid(folder, info, report, base, kind, isl, osl, policy, rate, timeout, note, checkpoint):
    layout(info, report, kind, isl, osl, rate)
    model = Path(info["model"])
    if not (model / "tokenizer.json").is_file() and (model / "tokenizer-compat/tokenizer.json").is_file():
        model = model / "tokenizer-compat"
    pool = token_pool(model)
    save(folder / "pool.json", pool)
    save(folder / "inputs.json", dict(round=secrets.token_hex(16), pool_hash=request_hash(pool)))
    smoke = cache_http.generate(base, info["framework"], report.get("request_model", info["model"]),
                                secrets.SystemRandom().choices(pool, k=min(128, isl)), min(8, osl), timeout)
    save(folder / "smoke.json", smoke)

    def run(c):
        case = folder / f"c{c}"
        row = verify_case(case, info, report, kind, isl, osl, c, rate, live=(base, timeout))
        if note:
            row["note"] += "。" + note
        save(case / "rows.jsonl", row)
        print(f"{kind} C={c} target={rate:.2%} hit={row['cache_hit']:.5%} "
              f"new_input={row['input_new']:.3f} tok/s", flush=True)
        return row

    def progress(trace):
        save(folder / "search.json", trace)
        if checkpoint:
            checkpoint(trace)
    return concurrency_search.search(kind, policy, run, progress)
