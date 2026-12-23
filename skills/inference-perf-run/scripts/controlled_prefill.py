"""Measure cache reuse with native requests on a P server or a regular endpoint."""
from fractions import Fraction
import json
import math
import random
import secrets
from pathlib import Path

import concurrency_search
from bench_stage import save
from prefix_probe import measure_batch, request_hash, token_pool, verify_batch
from service_probe import annotate, http, valid_probe


def page_lengths(isl, page, count, rate):
    """Round cumulative page counts, distributing whole pages across the batch."""
    if (any(type(n) is not int or n < 1 for n in (isl, page, count))
            or type(rate) not in (int, float) or not 0 <= rate < 1):
        raise ValueError("invalid prefix cache target or shape")
    pages = Fraction(str(rate)) * isl / page
    cumulative = [round(i * pages) for i in range(count + 1)]
    lengths = [(b - a) * page for a, b in zip(cumulative, cumulative[1:])]
    if max(lengths) >= isl or (rate and not any(lengths)):
        raise ValueError("target is not representable using whole KV pages and a fresh suffix")
    return lengths


def layout(report):
    cfg = report["effective"]
    ranks = (cfg.get("dp_size") or 1) * (cfg.get("attn_dp_size") or 1)
    page = cfg.get("page_size")
    if type(page) is not int or page <= 0 or type(ranks) is not int or ranks < 1:
        raise ValueError("missing measured page size or DP width")
    return page, ranks


def make_batch(pool, seed, isl, c, ranks, lengths, phase):
    """Warm one prefix on each selected rank. No measured suffix is ever reused."""
    n = min(c, ranks)
    longest = max(lengths)
    prefixes = [random.Random(f"{seed}:r{r}").choices(pool, k=longest) for r in range(n)]
    markers = random.Random(seed + ":markers").sample(pool, 5*c + n + 2)
    batches = []
    for lane in range(n if phase != "formal" else c):
        rank = lane % n
        items = []
        for index in range(5 if phase == "formal" else 1):
            i = lane * 5 + index
            if phase == "smoke":
                ids = random.Random(f"{seed}:smoke:{lane}").choices(pool, k=128)
            elif phase == "warmup":
                ids = prefixes[rank] + [markers[5*c + lane]]
            else:
                matched = lengths[i]
                marker = markers[i]
                if matched < longest and marker == prefixes[rank][matched]:
                    marker = markers[-1]
                tail = random.Random(f"{seed}:suffix:{i}").choices(pool, k=isl - matched - 1)
                ids = prefixes[rank][:matched] + [marker] + tail
            items.append((lane, index, rank, ids, request_hash(ids)))
        batches.append(items)
    return batches


def endpoint_batch(pool, seed, isl, c, ranks, lengths, phase):
    """Keep distinct cached endpoints even on sliding-window models.

    Each rank warms its own aligned prefix per nonzero length. The first
    uncached ID differs for warmup, probe and every formal request.
    """
    n = min(c, ranks)
    endpoints = sorted(set(lengths) - {0})
    prefixes = {(rank, size): random.Random(f"{seed}:rank{rank}:size{size}").choices(pool, k=size)
                for rank in range(n) for size in endpoints}
    markers = random.Random(seed + ":ids").sample(pool, 5*c + 2)
    result = []
    for lane in range(c if phase == "formal" else n):
        rank = lane % n
        items = []
        sizes = lengths[5*lane:5*lane+5] if phase == "formal" else endpoints
        for index, size in enumerate(sizes):
            if phase == "formal":
                i = lane*5 + index
                suffix = [markers[i]] + random.Random(f"{seed}:tail{i}").choices(pool, k=isl-size-1)
            else:
                suffix = [markers[-1 if phase == "warmup" else -2]]
            ids = prefixes.get((rank, size), []) + suffix
            items.append((lane, index, rank, ids, request_hash(ids)))
        result.append(items)
    return result


def datafile(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing local prefix evidence: {path.name}")
    return json.loads(path.read_text(encoding="utf8"))


def service_method(info, report, pd_backend):
    """Require the configured server role. Never change roles after a failed cache probe."""
    if "prefill_cache_adapter" in report:
        raise ValueError("modified-plugin results are excluded from native Prefill")
    if info.get("framework") != "sglang" or report.get("fake_decode") is not False:
        raise ValueError("expected native SGLang Prefill")
    cfg = report["effective"]
    if info["role"] == "IFB":
        if (pd_backend is not None or report.get("requires_fake_prefill")
                or "role" not in report or report["role"] not in ("null", "none", "", None)
                or "disaggregation_mode" not in cfg or cfg["disaggregation_mode"] != report["role"]
                or not valid_probe(report.get("smoke"))):
            raise ValueError("first-token requires a verified regular service and a generation check")
        return "first-token"
    if (info["role"] != "Prefill" or report.get("role") != "prefill"
            or cfg.get("disaggregation_mode") != "prefill" or not info.get("backend")
            or info["backend"] == "fake"):
        raise ValueError("a matching dedicated Prefill server is required")
    # SGLang resolves mooncake_tcp to mooncake during server startup.
    backends = {info["backend"]}
    if info["backend"] == "mooncake_tcp":
        backends.add("mooncake")
    if report.get("backend") not in backends or cfg.get("disaggregation_transfer_backend") != report["backend"]:
        raise ValueError("Prefill transfer backend mismatch")
    if pd_backend is not None:
        if (pd_backend != "mooncake" or info["backend"] != pd_backend
                or report.get("requires_fake_prefill") is not True):
            raise ValueError("expected a Mooncake Prefill server with a simulated peer")
    elif report.get("requires_fake_prefill"):
        raise ValueError("missing explicit Mooncake option")
    return "dedicated"


def verify_case(folder, info, report, isl, c, rate, *, pool=None, live=None, pd_backend=None):
    """Rebuild requests from the archived token IDs, then recompute all metrics offline."""
    page, ranks = layout(report)
    method = service_method(info, report, pd_backend)
    dedicated = method == "dedicated"
    label = "独立 P（模拟对端）" if dedicated else "在线首 token（普通服务）"
    if report.get("model") != info["model"] or report.get("framework") != "sglang":
        raise ValueError("unexpected model or benchmark framework")
    if report.get("reported_context", 0) < isl + 1:
        raise ValueError("insufficient Prefill context")
    if report["effective"].get("disable_radix_cache") is True and rate:
        raise ValueError("the server has disabled prefix caching")
    params = datafile(folder.parent / "inputs.json")
    if pool is None:
        pool = datafile(folder.parent / "pool.json")
    if (not isinstance(pool, list) or not pool or any(type(v) is not int or v < 0 for v in pool)
            or len(set(pool)) != len(pool)
            or request_hash(pool) != params["token_pool_sha256"]):
        raise ValueError("bad prefix token pool")
    if params["input_len"] != isl or params["rate"] != rate or params["ranks"] != ranks:
        raise ValueError("prefix workload differs from the planned configuration")
    count = 5*c
    lengths = page_lengths(isl, page, count, rate)
    # v1 is replay-only for older, unmodified P runs. A new suite must have
    # separate probe evidence for every nonzero prefix length on each rank.
    legacy = (live is None and dedicated and params.get("client") is None
              and datafile(folder / "case.json").get("client") == "controlled-prefill-v1")
    client = "controlled-prefill-v1" if legacy else "controlled-prefill-v3"
    if not legacy and params.get("client") != client:
        raise ValueError("missing native Prefill workload version")
    warmups = min(c, ranks) if max(lengths) else 0
    build = make_batch if legacy else endpoint_batch
    if not legacy:
        warmups *= len(set(lengths) - {0})
    seed = params["round"] + ":c" + str(c)
    case = dict(kind="Prefill", method=method, client=client,
                target_cache_hit=rate, model=info["model"], backend=info["backend"],
                concurrency=c, input_len=isl, output_len=1, requests=count,
                page_size=page, planned_prefix_tokens=lengths, warmups=warmups, seed=seed)
    if pd_backend is not None:
        case["sglang_pd_backend"] = pd_backend
    if not legacy:
        case.update(probes=warmups, fake_peer=dedicated)
    if live:
        folder.mkdir()
        save(folder / "case.json", case)
    if datafile(folder / "case.json") != case:
        raise ValueError("unexpected controlled Prefill case parameters")
    seen = set()
    def perform(phase, path, prepared):
        if live:
            measure_batch(path, live[0], prepared, live[1], live[2], formal=phase=="formal")
        return verify_batch(path, prepared, seen, ranks>1, formal=phase=="formal", fake_peer=dedicated)
    smoke_c = params["smoke_c"]
    if type(smoke_c) is not int or not min(c, ranks) <= smoke_c <= ranks:
        raise ValueError("missing smoke evidence for one or more DP ranks")
    smoke = make_batch(pool, params["round"], 128, smoke_c, ranks, [0], "smoke")
    verify_batch(folder.parent / "smoke", smoke, seen, ranks>1, fake_peer=dedicated)
    if warmups:
        warm = build(pool, seed, isl, c, ranks, lengths, "warmup")
        perform("warmup", folder / "warmup", warm)
        del warm
        if not legacy:
            probe = build(pool, seed, isl, c, ranks, lengths, "probe")
            replies, _ = perform("probe", folder / "probe", probe)
            expected = [len(item[3])-1 for lane in probe for item in lane]
            hits = [r["meta"]["cached_tokens"] for r in replies]
            if hits != expected:
                hint = ("This P server may skip KV insertion for requests using a simulated peer."
                        if dedicated else "Check prefix caching, eviction and DP routing.")
                raise ValueError(f"C={c}: native cache probe mismatch, required {expected}, got {hits}. "
                                 f"{hint} No formal request issued for this case.")
            del probe
    measured = build(pool, seed, isl, c, ranks, lengths, "formal")
    rows, duration = perform("formal", folder, measured)
    counts = [r["meta"]["cached_tokens"] for r in rows]
    cached, total = sum(counts), count * isl
    if counts != lengths:
        raise ValueError(f"C={c}: measured prefix counts differ from page plan. "
                         f"target={rate:.6%}, observed={cached/total:.6%}. Inspect result.jsonl")
    ms = sorted(r["latency_s"] * 1000 for r in rows)
    def percentile(f):
        idx = (len(ms)-1)*f
        lo, hi = math.floor(idx), math.ceil(idx)
        return ms[lo] + (ms[hi]-ms[lo])*(idx-lo)
    record = dict(type="Prefill", method=method, model=info["model"], framework="sglang",
                  sending="保持固定并发", concurrency=c, requests=count, completed=len(rows), failed=0,
                  avg_concurrency=sum(ms)/1000/duration, input_len=isl, output_len=1,
                  success=1.0, eligible=True, smoke=False, duration_s=duration,
                  total_input_tokens=total, total_output_tokens=len(rows), cached_tokens=cached,
                  cache_hit=cached/total, target_cache_hit=rate, cache_policy="controlled-prefix",
                  prefix_warmups=warmups, dataset="controlled-prefix", temperature=0,
                  rps=len(rows)/duration, input_all=total/duration, input_new=(total-cached)/duration,
                  output_tps=len(rows)/duration, total_tps=(total+len(rows))/duration,
                  mean_ttft=sum(ms)/len(ms), median_ttft=percentile(.5), p95_ttft=percentile(.95),
                  p99_ttft=percentile(.99), evidence=str(folder / "result.jsonl"),
                  note=f"{label}，前缀命中目标 {rate:.2%}，实测 {cached/total:.4%}，每页 {page} token。"
                       f"预热 {warmups} 条另计。非流式单 token 往返耗时。")
    if not legacy:
        record["prefix_probes"] = warmups
        record["note"] += f" 原生请求，探针 {warmups} 条另计。"
    return annotate(record, info, report)


def run_grid(folder, info, report, base, isl, policy, rate, timeout, note, checkpoint, pd_backend=None):
    dedicated = service_method(info, report, pd_backend) == "dedicated"
    fake_host = None
    if dedicated:
        from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
        fake_host = FAKE_BOOTSTRAP_HOST
    folder = Path(folder).resolve()
    raw = http(base, "/server_info")
    cfg = raw.get("server_args", raw)
    if isinstance(cfg, str):
        cfg = json.loads(cfg)
    for k in ("page_size", "disable_radix_cache", "enable_cache_report"):
        if k in cfg:
            report["effective"][k] = cfg[k]
    save(folder / "effective.json", report)
    page, ranks = layout(report)
    if report["effective"].get("disable_radix_cache") is True and rate:
        raise ValueError("prefix caching disabled, cannot run a non-zero target")
    if policy.get("mode") != "fixed":
        raise ValueError("controlled Prefill requires fixed concurrency")
    for c in policy["levels"]:
        page_lengths(isl, page, 5*c, rate)
    pool = token_pool(info["model"])
    seed = secrets.token_hex(16)
    smoke_c = min(max(policy["levels"]), ranks)
    save(folder / "pool.json", pool)
    save(folder / "inputs.json", dict(round=seed, rate=rate, input_len=isl, client="controlled-prefill-v3",
                                      token_pool_sha256=request_hash(pool), ranks=ranks, smoke_c=smoke_c))
    smoke = make_batch(pool, seed, 128, smoke_c, ranks, [0], "smoke")
    measure_batch(folder / "smoke", base, smoke, timeout, fake_host)
    verify_batch(folder / "smoke", smoke, require_rank=ranks>1, fake_peer=dedicated)
    def measure(c):
        case = folder / f"c{c}"
        print(f"Prefill fixed C={c} requests={5*c} target={rate:.4%}", flush=True)
        row = verify_case(case, info, report, isl, c, rate, pool=pool, pd_backend=pd_backend,
                          live=(base, timeout, fake_host))
        if note:
            row["note"] += note
        save(case / "rows.jsonl", row)
        print(f"Prefill C={c} hit={row['cache_hit']:.5%} new_input={row['input_new']:.3f} tok/s", flush=True)
        return row
    def progress(trace):
        save(folder / "search.json", trace)
        if checkpoint:
            checkpoint(trace)
    return concurrency_search.search("Prefill", policy, measure, progress)
