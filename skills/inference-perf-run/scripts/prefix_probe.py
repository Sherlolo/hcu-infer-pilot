"""Native SGLang /generate requests and replay checks for prefix-cache experiments."""
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import hashlib
import json
import math
import random
import secrets
import threading
import time
from pathlib import Path

from bench_stage import save
from service_probe import http


def token_pool(model):
    # No executable model code or tokenizer download. Exclude added/special IDs.
    from tokenizers import Tokenizer
    path = Path(model) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    excluded = set(tokenizer.get_added_tokens_decoder())
    pool = sorted(set(tokenizer.get_vocab(with_added_tokens=False).values()) - excluded)
    if len(pool) < 256:
        raise ValueError("need a local tokenizer.json with at least 256 plain token IDs")
    return pool


def prefix_len(isl, pct):
    return isl * pct // 100


def request_ids(pool, run_id, pct, lane, index, isl):
    """Each (scenario, lane) gets a separate prefix; index -1 is warmup."""
    length = prefix_len(isl, pct)
    group = f"{run_id}:{pct}:{lane}"
    prefix = random.Random(group).choices(pool, k=length)
    marker = random.Random(group + ":markers").sample(pool, 6)[index + 1]
    # Exact common length, including at very high overlaps. Never warm a full
    # measured request. Prefix-only hits depend on *actual* page/cache policy.
    n = 0 if index == -1 else isl - length - 1
    return prefix + [marker] + random.Random(f"{group}:{index}").choices(pool, k=n)


def request_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def decode_reply(meta, length, rank):
    if not isinstance(meta, dict):
        raise ValueError("missing native /generate response metadata")
    for name, expected in (("prompt_tokens", length), ("completion_tokens", 1)):
        if type(meta.get(name)) is not int or meta[name] != expected:
            raise ValueError(f"unexpected response {name}, expected {expected}")
    n = meta.get("cached_tokens")
    if type(n) is not int or not 0 <= n <= length:
        raise ValueError("missing or invalid cached_tokens, cannot report a measured hit rate")
    if meta.get("dp_rank") is not None and (type(meta["dp_rank"]) is not int or meta["dp_rank"] != rank):
        raise ValueError("service returned a different DP rank")
    reason = meta.get("finish_reason")
    if isinstance(reason, dict) and reason.get("type") in ("abort", "error"):
        raise ValueError("aborted Prefill request")
    return n


def send(url, ids, rank, timeout, fake_host):
    body = dict(input_ids=ids, stream=False,
                routed_dp_rank=rank, sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True))
    if fake_host is not None:
        if not isinstance(fake_host, str) or not fake_host.strip():
            raise ValueError("invalid simulated peer host")
        body.update(bootstrap_host=fake_host, bootstrap_room=0)
    start = time.perf_counter()
    result = http(url, "/generate", body, timeout=timeout)
    elapsed = time.perf_counter() - start
    meta = result.get("meta_info")
    decode_reply(meta, len(ids), rank)
    evidence = {k: meta[k] for k in ("id", "prompt_tokens", "completion_tokens", "cached_tokens",
                                    "cached_tokens_details", "dp_rank", "finish_reason") if k in meta}
    evidence["fake_peer"] = fake_host is not None
    return evidence, elapsed


def measure_batch(folder, url, prepared, timeout, fake_host, *, formal=False):
    """One active request per lane. Token construction, warmups and disk I/O are excluded."""
    if not formal:
        folder.mkdir()
    cancelled = threading.Event()
    logs = []
    start = time.perf_counter()

    def worker(items):
        for (lane, index, rank, ids, digest) in items:
            if cancelled.is_set():
                return
            remain = timeout - (time.perf_counter() - start)
            if remain <= 0:
                raise TimeoutError("prefix diagnostic exceeded the batch timeout")
            before = time.perf_counter() - start
            try:
                meta, latency = send(url, ids, rank, remain, fake_host)
            except BaseException:
                cancelled.set()
                raise
            logs.append(dict(lane=lane, index=index, rank=rank, input_sha256=digest,
                             start_s=before, latency_s=latency, meta=meta))
    workers = ThreadPoolExecutor(max_workers=len(prepared))
    try:
        futures = [workers.submit(worker, lane) for lane in prepared]
        done, pending = wait(futures, timeout=timeout, return_when=FIRST_EXCEPTION)
        duration = time.perf_counter() - start
        for f in done:
            f.result()
        if pending or duration > timeout:
            raise TimeoutError("prefix diagnostic exceeded the batch timeout")
    except BaseException:
        cancelled.set()
        save(folder / "partial.json", list(logs))
        raise
    finally:
        # Propagate a failure to the owning process immediately so it can stop
        # the local service and release any in-flight HTTP requests.
        workers.shutdown(wait=False, cancel_futures=True)
    with (folder / ("result.jsonl" if formal else "responses.jsonl")).open("x", encoding="utf8") as out:
        for r in sorted(logs, key=lambda v: (v["lane"], v["index"])):
            out.write(json.dumps(r, allow_nan=False) + "\n")
    save(folder / "timing.json", dict(duration_s=duration))
    if duration > timeout:
        raise TimeoutError("prefix diagnostic exceeded the batch timeout")


def verify_batch(folder, prepared, observed=None, require_rank=False, *, formal=False, fake_peer=True):
    if type(fake_peer) is not bool:
        raise ValueError("expected a boolean simulated peer setting")
    source = folder / ("result.jsonl" if formal else "responses.jsonl")
    if folder.is_symlink() or source.is_symlink() or (folder / "timing.json").is_symlink():
        raise ValueError("expected local prefix experiment evidence")
    rows = [json.loads(line) for line in source.read_text(encoding="utf8").splitlines()]
    duration = json.loads((folder / "timing.json").read_text())["duration_s"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid timing evidence")
    expected = [item for lane in prepared for item in lane]
    if len(rows) != len(expected):
        raise ValueError("missing per-request evidence")
    previous = {}
    if observed is None:
        observed = set()
    for r, (lane, index, rank, ids, digest) in zip(rows, expected):
        if r["meta"].get("fake_peer") is not fake_peer:
            raise ValueError("missing or inconsistent simulated peer evidence")
        if (r["lane"], r["index"], r["rank"], r["input_sha256"]) != (lane, index, rank, digest):
            raise ValueError("request identity, routing or token hash mismatch")
        begin, elapsed = r["start_s"], r["latency_s"]
        if not (previous.get(lane, 0) <= begin and 0 < elapsed and begin + elapsed <= duration + 1e-6):
            raise ValueError("inconsistent per-request timing evidence")
        previous[lane] = begin + elapsed
        decode_reply(r["meta"], len(ids), rank)
        if require_rank and r["meta"].get("dp_rank") is None:
            raise ValueError("cannot verify the selected DP rank")
        rid = r["meta"].get("id")
        if not rid or rid in observed:
            raise ValueError("missing or duplicate response ID")
        observed.add(rid)
    return rows, duration


def compare(root, url, model, effective, targets, concurrency, isl, timeout, *, replay=False):
    if not replay:
        from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
    pool = token_pool(model)
    # In the new parallel API dp_size counts replicas and attn_dp_size counts
    # attention ranks within each replica. Older versions expose only dp_size.
    ranks = (effective.get("attn_dp_size") or 1) * (effective.get("dp_size") or 1)
    if type(ranks) is not int or ranks < 1:
        raise ValueError("invalid DP width")
    params = dict(dp_ranks=ranks, targets=targets, input_len=isl, concurrency=concurrency,
                  waves=5, token_pool_sha256=request_hash(pool))
    if replay:
        values = json.loads((root / "inputs.json").read_text())
        run_id = values.pop("run_id")
        if values != params:
            raise ValueError("prefix experiment parameters or tokenizer changed")
    else:
        run_id = secrets.token_hex(16)
        save(root / "inputs.json", dict(run_id=run_id, **params))
    results, observed = [], set()
    def batch(folder, items):
        if not replay:
            measure_batch(folder, url, items, timeout, FAKE_BOOTSTRAP_HOST)
        return verify_batch(folder, items, observed, ranks > 1)
    smoke = []
    for rank in range(min(concurrency, ranks)):
        ids = request_ids(pool, run_id + ":smoke", 0, rank, 0, 128)
        smoke.append([(rank, 0, rank, ids, request_hash(ids))])
    batch(root / "smoke", smoke)
    for pct in targets:
        folder = root / f"prefix-{pct}"
        if not replay:
            folder.mkdir()
        length = prefix_len(isl, pct)
        print(f"Dedicated P: {pct}% shared prefix ({length} tokens), C={concurrency}", flush=True)

        def prepare(indices):
            lanes = []
            for lane in range(concurrency):
                items = []
                for i in indices:
                    ids = request_ids(pool, run_id, pct, lane, i, isl)
                    items.append((lane, i, lane % ranks, ids, request_hash(ids)))
                lanes.append(items)
            return lanes

        if length:
            warm = prepare([-1])
            batch(folder / "warmup", warm)
            del warm
        prepared = prepare(range(5))
        measured = folder / "measured"
        rows, duration = batch(measured, prepared)
        del prepared
        counts = [r["meta"]["cached_tokens"] for r in rows]
        record = dict(target_pct=pct, prefix_tokens=length, input_len=isl,
                      concurrency=concurrency, requests=5 * concurrency, completed=len(rows),
                      warmups=concurrency if length else 0, cached_tokens=sum(counts),
                      input_tokens=isl * len(rows), duration_s=duration,
                      avg_concurrency=sum(r["latency_s"] for r in rows) / duration,
                      mean_ttft_ms=sum(r["latency_s"] for r in rows) * 1000 / len(rows),
                      min_hit=min(counts) / isl, max_hit=max(counts) / isl,
                      evidence=(measured / "responses.jsonl").relative_to(root).as_posix())
        if replay:
            if json.loads((folder / "summary.json").read_text()) != record:
                raise ValueError("prefix summary disagrees with request evidence")
        else:
            save(folder / "summary.json", record)
        results.append(record)
        print(f"Observed {sum(counts) / record['input_tokens']:.3%}, "
              f"new input {(record['input_tokens'] - sum(counts)) / duration:.2f} tok/s", flush=True)
    return results
