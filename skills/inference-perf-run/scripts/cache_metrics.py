"""vLLM input counter snapshots for controlled prefix trials, including DP."""
import math
import re

SAMPLE = re.compile(
    r'^vllm:(prompt_tokens(?:_cached)?|(?:gpu_)?prefix_cache_(?:queries|hits))'
    r'(_total)?(?:\{([^}]*)\})?\s+([0-9.eE+-]+)(?:\s|$)'
)


def snapshot(text, dp):
    """Keep only required counters. Never store unrelated server labels or secrets."""
    counters = {}
    for line in text.splitlines():
        match = SAMPLE.match(line)
        if not match:
            continue
        name, suffix, labels, value = match.groups()
        engine = re.search(r'(?:^|,)\s*engine="([^"]*)"', labels or "")
        if (not engine and dp > 1) or (engine and not engine[1].isdigit()):
            raise ValueError("missing or invalid vLLM engine label")
        rank = int(engine[1]) if engine else 0
        v = float(value)
        if not 0 <= rank < dp or not math.isfinite(v) or v < 0 or not v.is_integer():
            raise ValueError("invalid engine or token counter")
        per_rank = counters.setdefault(name + (suffix or ""), {})
        per_rank[rank] = per_rank.get(rank, 0) + int(v)

    def select(*names):
        for name in names:
            for key in (name + "_total", name):
                values = counters.get(key)
                if values and len(values) == dp:
                    return key, [values[i] for i in range(dp)]
        raise ValueError("missing per-engine vLLM counters: " + ", ".join(names))

    keys, queries = select("prompt_tokens", "prefix_cache_queries", "gpu_prefix_cache_queries")
    hits_key, hits = select("prompt_tokens_cached", "prefix_cache_hits", "gpu_prefix_cache_hits")
    return dict(queries=queries, hits=hits, sources=[keys, hits_key])


def delta(before, after, dp, length, count, rank=None):
    """Reject missing engines, counter resets, partial requests and unrelated traffic."""
    sources = before["sources"]
    allowed = (("prompt_tokens", "prefix_cache_queries", "gpu_prefix_cache_queries"),
               ("prompt_tokens_cached", "prefix_cache_hits", "gpu_prefix_cache_hits"))
    if len(sources) != 2 or any(
            key not in names and key not in [name + "_total" for name in names]
            for key, names in zip(sources, allowed)):
        raise ValueError("invalid counter source")
    if sources != after["sources"]:
        raise ValueError("counter source changed during measurement")

    def difference(key):
        a, b = before[key], after[key]
        if (len(a) != dp or len(b) != dp or any(type(v) is not int or v < 0 for v in a+b)
                or any(x > y for x, y in zip(a, b))):
            raise ValueError("invalid or reset DP counters")
        return [y-x for x, y in zip(a, b)]

    inputs = difference("queries")
    hits = difference("hits")
    if (sum(inputs) != count*length or any(q % length or h > q for q, h in zip(inputs, hits))):
        raise ValueError(f"unexpected input/cache deltas {inputs}, {hits}; check competing traffic")
    if rank is not None and inputs[rank] != length:
        raise ValueError(f"warmup did not reach DP rank {rank}: {inputs}")
    return sum(hits)
