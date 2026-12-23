"""Optional vLLM Decode counters. Save only the series used for offline replay."""
import json
import os
import re
from collections import Counter
from urllib.request import Request, urlopen


COUNTERS = {
    "prompt_tokens": "total_input_tokens",
    "generation_tokens": "total_output_tokens",
    "prompt_tokens_cached": "total_cached_tokens",
    "spec_decode_num_drafts": "spec_decode_num_drafts",
    "spec_decode_num_draft_tokens": "spec_decode_draft_tokens",
    "spec_decode_num_accepted_tokens": "spec_decode_accepted_tokens",
}
SERIES = re.compile(r"^vllm:(\w+)_total(\{[^}]*\})?\s+([0-9.eE+-]+)\s*$")
ENGINE = re.compile(r'(?:\{|,)\s*engine="([^"]+)"')


def snapshot(url):
    headers = {}
    if os.getenv("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    series = {}
    try:
        with urlopen(Request(url + "/metrics", headers=headers), timeout=10) as response:
            for line in response:
                match = SERIES.match(line.decode("utf-8"))
                if not match or match[1] not in COUNTERS:
                    continue
                name, labels, value = match.groups()
                counts = series.setdefault(name, {})
                number = float(value)
                if not number.is_integer() or number < 0 or (labels or "") in counts:
                    raise ValueError("invalid or duplicate vLLM counter " + name)
                counts[labels or ""] = int(number)
    except OSError:
        # Some services expose no metrics endpoint. Native counts still apply.
        return {}
    return series


def reconcile(path, result, expected_input, expected_output):
    """Compare counts for the same interval, never adding the same tokens twice."""
    if path.is_symlink():
        raise ValueError("Decode counters must be local to this case")
    if not path.exists():
        return
    snapshots = json.loads(path.read_text(encoding="utf-8"))
    deltas = {}
    for name, field in COUNTERS.items():
        before, after = (snapshots[key].get(name) for key in ("before", "after"))
        if not before or not after:
            continue
        if (before.keys() != after.keys()
                or any(type(v) is not int or v < 0 for snap in (before, after) for v in snap.values())
                or any(after[k] < before[k] for k in before)):
            raise ValueError("unexpected vLLM series change or reset for " + name)
        by_engine = Counter()
        for labels in before:
            engine = ENGINE.search(labels)
            by_engine[engine[1] if engine else None] += after[labels] - before[labels]
        deltas[field] = by_engine
    # Require both token totals to guard against unrelated traffic or warmups.
    if "total_input_tokens" not in deltas or "total_output_tokens" not in deltas:
        return
    inputs = deltas.pop("total_input_tokens")
    outputs = deltas.pop("total_output_tokens")
    if (sum(inputs.values()), sum(outputs.values())) != (expected_input, expected_output):
        raise ValueError("Decode metrics do not match formal token counts. Check other requests or warmups.")
    active = {engine for engine in inputs if inputs[engine]}
    if active != {engine for engine in outputs if outputs[engine]}:
        raise ValueError("input and output counters cover different Decode engines")
    for field, by_engine in deltas.items():
        if not active.issubset(by_engine) or any(by_engine[k] for k in by_engine.keys() - active):
            raise ValueError("incomplete Decode engine coverage for " + field)
        count = sum(by_engine.values())
        if result.get(field) is not None and result[field] != count:
            raise ValueError("Decode metrics disagree with native " + field)
        result[field] = count
