"""Validate effective native server roles and turn a single benchmark into one row."""
import json
import math
import os
from collections import Counter
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def _number(value, field, *, positive=False, integer=False):
    types = (int,) if integer else (int, float)
    if (type(value) not in types or not math.isfinite(value) or value < 0
            or (positive and value == 0)):
        raise ValueError(f"invalid {field}: {value!r}")
    return value


def _object(value, name):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError(f"missing or invalid {name}")
    return value


def verified_limit(cfg, model, entries):
    """SGLang leaves context_length null when inferred from model_config."""
    alias = cfg.get("served_model_name")
    names = {model, cfg.get("model_path")}
    names.update(alias if isinstance(alias, list) else [alias])
    limits = [item["max_model_len"] for item in entries if item.get("id") and
              item["id"] in names and item.get("max_model_len") is not None]
    return min(_number(n,"max_model_len",integer=True,positive=True) for n in limits) if limits else None


def verify_config(config, framework, model, kind, isl, osl, prefill_mode="first-token", fallback_limit=None,
                  sglang_pd_backend=None):
    """Only inspect effective config fields, never arbitrary nested example/draft configs."""
    config = _object(config, "server_info")
    if framework == "sglang":
        cfg = _object(config.get("server_args", config), "server_args")
        primary = cfg.get("model_path")
        alias = cfg.get("served_model_name")
        limit = cfg.get("context_length")
        if limit is None:
            limit = fallback_limit
        role = cfg.get("disaggregation_mode")
        backend = cfg.get("disaggregation_transfer_backend")
        if "disaggregation_mode" not in cfg:
            raise ValueError("missing disaggregation_mode")
        regular = role in ("null", "none", None, "")
        fake = role == "decode" and backend == "fake"
        dedicated = role == "prefill" and bool(backend) and backend != "fake"
        max_input = config.get("max_req_input_len")
        if max_input is not None and _number(max_input, "max_req_input_len", integer=True) < isl:
            raise ValueError("server max_req_input_len below requested input")
        version = config.get("version")
    elif framework == "vllm":
        cfg = _object(config.get("vllm_config", config), "vllm_config")
        info = _object(cfg.get("model_config", cfg), "model_config")
        primary = info.get("model")
        alias = info.get("served_model_name")
        limit = info.get("max_model_len")
        kv = cfg.get("kv_transfer_config")
        kv = {} if kv is None else _object(kv, "kv_transfer_config")
        backend, role = kv.get("kv_connector"), kv.get("kv_role")
        regular = not backend and not role
        fake = backend == "DecodeBenchConnector" and role in ("kv_both", "kv_consumer", None)
        dedicated = bool(backend) and backend != "DecodeBenchConnector" and role == "kv_producer"
        version = config.get("vllm_version")
    else:
        raise ValueError("unknown framework")
    names = [primary] + (alias if isinstance(alias, list) else [alias])
    if not model or model.rstrip("/") not in {s.rstrip("/") for s in names if isinstance(s, str)}:
        raise ValueError("model does not match effective model path or served name")
    if _number(limit, "context length", positive=True, integer=True) < isl + osl:
        raise ValueError(f"context capacity {limit} below requested {isl + osl}")
    modes = {("Prefill", "first-token"): regular, ("Prefill", "dedicated"): dedicated}
    guarded = sglang_pd_backend is not None
    if guarded and not (framework == "sglang" and backend == sglang_pd_backend == "mooncake"
                        and ((kind == "Decode" and role == "decode")
                             or (kind == "Prefill" and prefill_mode == "dedicated" and dedicated))):
        raise ValueError("expected the requested dedicated SGLang role with transfer backend mooncake")
    # A Mooncake service alone is never evidence that a simulated peer was used.
    valid = {"IFB": regular, "Decode": fake or guarded, "Prefill": modes.get((kind, prefill_mode))}
    if not valid.get(kind):
        raise ValueError(f"wrong server role for {kind}: {role!r}, {backend!r}")
    service = dict(framework=framework, model=model, model_path=primary, role=role,
                   backend=backend, fake_decode=fake, reported_context=limit, version=version)
    if guarded:
        service["requires_fake_prefill"] = True
    return service


def check_service(framework, url, length, *, model, kind="Decode", input_len, prefill_mode="first-token",
                  sglang_pd_backend=None):
    paths = ("/server_info", "/get_server_info") if framework == "sglang" else (
        "/server_info?config_format=json",)
    headers = {}
    token = os.environ.get("BENCH_API_KEY")
    if token:
        headers["Authorization"] = "Bearer " + token
    for path in paths:
        try:
            with urlopen(Request(url.rstrip("/") + path, headers=headers), timeout=15) as response:
                config = json.load(response)
        except HTTPError as exc:
            if exc.code == 404 and path != paths[-1]:
                continue
            raise
        fallback = None
        if framework == "sglang":
            cfg = _object(config.get("server_args", config), "server_args")
            if cfg.get("context_length") is None:
                with urlopen(Request(url.rstrip("/") + "/v1/models", headers=headers), timeout=15) as response:
                    fallback = verified_limit(cfg, model, json.load(response)["data"])
        return verify_config(config, framework, model, kind, input_len, length - input_len, prefill_mode, fallback,
                             sglang_pd_backend)


def _same(actual, expected, field):
    if not math.isclose(_number(actual, field), expected, rel_tol=1e-4, abs_tol=1e-5):
        raise ValueError(f"{field}: got {actual}, expected {expected}")


def _validate_counts(result, count, isl, osl, concurrency):
    for key, expected in (("completed", count), ("total_input_tokens", count * isl),
                          ("max_concurrency", concurrency), ("num_prompts", count),
                          ("random_input_len", isl), ("random_output_len", osl),
                          ("failed", 0), ("failed_requests", 0)):
        if key in ("completed", "total_input_tokens") or key in result:
            if _number(result.get(key), key, integer=True) != expected:
                raise ValueError(f"{key}: expected {expected}, got {result.get(key)!r}")
    outputs = [key for key in ("total_output_tokens", "total_generated_tokens") if key in result]
    if not outputs or any(_number(result[k], k, integer=True) != count * osl for k in outputs):
        raise ValueError("output token count differs from the requested case")
    for key, expected in (("input_lens", isl), ("output_lens", osl)):
        if key in result:
            values = result[key]
            if (not isinstance(values, list) or len(values) != count
                    or any(type(n) is not int or n != expected for n in values)):
                raise ValueError(f"incorrect per-request {key}")
    if result.get("errors") and (not isinstance(result["errors"], list) or any(result["errors"])):
        raise ValueError("client reported request errors")


def _add_cache(row, result, events):
    total = row["total_input_tokens"]
    reported = []
    cache = result.get("cache_report") or {}
    if cache.get("total_prompt_tokens") is not None:
        _same(cache["total_prompt_tokens"], total, "cache prompt count")
    for source in (cache, result):
        if source.get("total_cached_tokens") is not None:
            reported.append(_number(source["total_cached_tokens"], "total_cached_tokens", integer=True))
    count, limit = row["completed"], row["input_len"]
    client = result.get("cached_tokens")
    captured = [e.get("cached_tokens") for e in events]
    required = Counter()
    for values in (client, captured):
        if not isinstance(values, list) or not values:
            continue
        known = [n for n in values if n is not None]
        if len(values) != count or any(_number(n, "cached_tokens", integer=True) > limit for n in known):
            raise ValueError("invalid per-request cached tokens")
        # Without aligned IDs, only multiplicities are comparable. The same
        # observation in both sources need only occur once in the population.
        required |= Counter(known)
        if len(known) == count:
            reported.append(sum(known))

    ids = result.get("request_ids")
    event_ids = [e.get("id") for e in events]
    if (isinstance(client, list) and client and isinstance(ids, list) and len(ids) == count
            and all(type(i) in (str, int) and i != "" for i in ids + event_ids)
            and len(set(ids)) == count and set(ids) == set(event_ids)):
        # Final responses can arrive out of order. Match only a shared,
        # unambiguous ID set, including when either set of counts has gaps.
        by_id = dict(zip(ids, client))
        for rid, n in zip(event_ids, captured):
            if n is not None:
                if by_id[rid] is not None and by_id[rid] != n:
                    raise ValueError("conflicting cached tokens for the same request")
                by_id[rid] = n
        required = Counter(n for n in by_id.values() if n is not None)

    missing = count - sum(required.values())
    measured = sum(n * multiplicity for n, multiplicity in required.items())
    if missing < 0 or len(set(reported)) > 1 or (
            reported and not measured <= reported[0] <= measured + missing * limit):
        raise ValueError("conflicting or impossible cache counts")
    if not reported:
        return
    row.update(total_cached_tokens=reported[0], input_new=(total - reported[0]) / row["duration_s"])
    if row["type"] != "Decode":
        row["cache_hit"] = reported[0] / total


def _add_spec(row, result, events):
    # vLLM reports per-run deltas. Its mean acceptance length includes
    # the bonus token per draft round, even when generation ends mid-round.
    keys = ("spec_decode_accepted_tokens", "spec_decode_draft_tokens", "spec_decode_num_drafts")
    fields = ("spec_num_correct_drafts", "spec_num_proposed_drafts", "spec_verify_ct")
    if all(result.get(k) is not None for k in keys):
        correct, proposed, verify = (_number(result[k], k, integer=True) for k in keys)
        if correct > proposed or correct > row["total_output_tokens"] or verify > proposed:
            raise ValueError("inconsistent vLLM draft counters")
        if not proposed or not verify:
            return
        length = 1 + correct / verify
    elif events and all(e.get(k) is not None for e in events for k in fields):
        correct, proposed, verify = (
            sum(_number(e[k], k, integer=True) for e in events) for k in fields)
        if any(e[fields[0]] > e[fields[1]] for e in events):
            raise ValueError("accepted drafts exceed proposed drafts")
        if not proposed or not verify:
            return
        length = row["total_output_tokens"] / verify
    else:
        return
    row.update(spec_num_correct_drafts=correct, spec_num_proposed_drafts=proposed,
               spec_verify_ct=verify, acceptance=f"{correct / proposed:.2%} / {length:.3f}")


def native_row(result, count, isl, osl, concurrency, kind, *, events=(), method=None,
               require_details=True, smoke=False):
    """Validate raw metrics before setting eligibility. Guard totals and individual lengths."""
    for name, value in (("requests", count), ("input_len", isl), ("output_len", osl),
                        ("concurrency", concurrency)):
        _number(value, name, positive=True, integer=True)
    if (kind not in ("Prefill", "Decode", "IFB") or (kind == "Prefill") != (osl == 1)
            or count < concurrency):
        raise ValueError("invalid stage, output length or concurrency")
    _validate_counts(result, count, isl, osl, concurrency)
    if require_details and any(not result.get(k) for k in ("input_lens", "output_lens")):
        raise ValueError("missing per-request input/output lengths; require detailed client output")
    if events:
        if len(events) != count:
            raise ValueError("final response count differs from completed requests")
        for event in events:
            for k, expected in (("prompt_tokens", isl), ("completion_tokens", osl)):
                if event.get(k) is not None and _number(event[k], k, integer=True) != expected:
                    raise ValueError(f"incorrect response {k}")
    duration = _number(result.get("duration", result.get("duration_s")), "duration", positive=True)
    inp, out = count * isl, count * osl
    for key, expected in (("output_throughput", out), ("input_throughput", inp),
                          ("request_throughput", count), ("total_throughput", inp + out),
                          ("total_token_throughput", inp + out)):
        if key in result:
            _same(result[key], expected / duration, key)
    row = dict(type=kind, sending="保持固定并发", requests=count, completed=count,
               concurrency=concurrency, input_len=isl, output_len=osl,
               total_input_tokens=inp, total_output_tokens=out,
               duration_s=duration, rps=count / duration, success=1,
               eligible=not smoke and count == 5 * concurrency)
    notes = []
    average = result.get("concurrency")
    latency = result.get("mean_e2e_latency_ms", result.get("mean_e2el_ms"))
    if latency is not None:
        computed = _number(latency, "mean e2e", positive=True) * count / (duration * 1000)
        if average is not None:
            _same(average, computed, "average concurrency")
        average = computed
    if average is not None:
        if _number(average, "average concurrency", positive=True) > concurrency + 1e-5:
            raise ValueError("average concurrency exceeds requested maximum")
        row["avg_concurrency"] = average
    if kind == "Prefill":
        notes.append("独立 Prefill 服务，输出 1 token" if method == "dedicated"
                     else "在线首 token 测试，输出 1 token，含排队和调度")
    if kind == "Decode":
        notes.append("Fake Prefill 单 D，未执行真实 Prefill")
    # All stages use the same logical token totals. Cache hits are a
    # subset of the input, including simulated KV in a Decode run.
    row.update(input_all=inp / duration, output_tps=out / duration, total_tps=(inp + out) / duration)
    _add_cache(row, result, events)
    if "input_new" not in row:
        notes.append("无实测缓存计数，未折算新增输入吞吐")
        if kind == "Prefill":
            row["eligible"] = False
    if kind != "Prefill":
        _add_spec(row, result, events)
        peak = result.get("max_output_tokens_per_s", result.get("peak_output_tokens_per_s"))
        if peak is not None and _number(peak, "peak output tokens/s") > 0:
            row["peak_tps"] = peak
            notes.append("峰值为原生客户端每秒输出 token 数最大值")
    for metric in ("ttft", "tpot"):
        if (kind == "Prefill" and metric == "tpot") or (kind == "Decode" and metric == "ttft"):
            continue
        for stat in ("mean", "median", "p95", "p99"):
            name = stat + "_" + metric
            value = result.get(name + "_ms")
            if value is not None or stat == "mean":
                row[name] = _number(value, name, positive=(stat == "mean"))
    if smoke:
        notes.append("冒烟，排除出汇总")
    elif count != 5 * concurrency:
        notes.append("请求数与默认 5 倍并发不一致，排除出汇总")
    row["note"] = "。".join(notes)
    return row


def decode_row(result, count, isl, osl, concurrency):
    """Compatibility entry for a pre-existing native Decode result."""
    return native_row(result, count, isl, osl, concurrency, "Decode", require_details=False)
