"""Run only the planned fixed levels. Replay older adaptive evidence offline."""
import math

DEFAULT_LEVELS = (1, 2, 4, 8, 12, 16, 20, 24, 28, 32)
THRESHOLDS = (20, 30, 50)
# Constants from the archived adaptive policy, used only by replay().
GAIN = 0.02
MIN_PROBES = 4


def policy(levels=None, maximum=None):
    if maximum is not None and (type(maximum) is not int or maximum < 1):
        raise ValueError("--max-concurrency must be a positive integer")
    if levels is None:
        levels = [c for c in DEFAULT_LEVELS if maximum is None or c <= maximum]
    elif (maximum is not None or not isinstance(levels, list) or not levels
          or any(type(c) is not int or c < 1 for c in levels)
          or levels != sorted(set(levels))):
        raise ValueError("fixed levels must be strictly increasing and cannot specify a limit")
    return dict(mode="fixed", levels=levels.copy())


def _legacy_policy(maximum):
    if maximum is not None and (type(maximum) is not int or maximum < 1):
        raise ValueError("invalid archived concurrency limit")
    return dict(mode="adaptive", version=1, max_concurrency=maximum, gain=GAIN,
                min_probes=MIN_PROBES, thresholds_ms=list(THRESHOLDS))


def validate_policy(spec):
    if isinstance(spec, dict):
        if spec.get("mode") == "fixed" and spec == policy(spec.get("levels")):
            return
        if spec.get("mode") == "adaptive" and spec == _legacy_policy(spec.get("max_concurrency")):
            return
    raise ValueError("unsupported or altered concurrency policy")


def scores(kind, rows):
    """Find the exact winners, independent of probe order or plateau tolerance."""
    metric = "input_new" if kind == "Prefill" else "output_tps"
    def best(limit):
        valid = (c for c in rows if limit is None or rows[c]["mean_tpot"] < limit)
        return max(valid, key=lambda c: (rows[c][metric], -c), default=None)
    if kind == "Decode":
        return {str(t): best(t) for t in THRESHOLDS}
    return {metric: best(None)}


def _improving(kind, previous, current):
    metric = "input_new" if kind == "Prefill" else "output_tps"
    old, new = scores(kind, previous), scores(kind, current)
    # Include the unconstrained throughput even for D. It can still be rising
    # when an earlier threshold already stopped admitting higher concurrency.
    old["raw"] = max(previous, key=lambda c: previous[c][metric])
    new["raw"] = max(current, key=lambda c: current[c][metric])
    return any(c is not None and (old[k] is None or
               current[c][metric] > previous[old[k]][metric] * (1 + GAIN))
               for k, c in new.items())


def _stopping_reason(kind, rows, expansion, maximum):
    if maximum is not None and expansion[-1] == maximum:
        return "user_limit"
    if len(expansion) < MIN_PROBES:
        return None
    if kind == "Decode":
        a, b = (rows[c]["mean_tpot"] for c in expansion[-2:])
        if a >= THRESHOLDS[-1] and b >= THRESHOLDS[-1]:
            # A genuine recovery warrants another probe even above 50 ms.
            return "over_50_twice" if b >= a * (1 - GAIN) else None
        if b >= THRESHOLDS[-1]:
            return None
    old = {c: rows[c] for c in expansion[:-2]}
    recent = {c: rows[c] for c in expansion}
    if not _improving(kind, old, recent):
        return "plateau"
    return None


def _refine(kind, rows):
    ordered = sorted(rows)
    if ordered[-1] >= 4 and 3 not in rows:
        return 3, "low_range"
    # Probe every observed transition, including nonmonotone re-entry.
    if kind == "Decode":
        for t in THRESHOLDS:
            for left, right in zip(ordered, ordered[1:]):
                if right - left > 1 and (rows[left]["mean_tpot"] < t) != (rows[right]["mean_tpot"] < t):
                    return (left + right) // 2, f"boundary_{t}"
    centers = list(scores(kind, rows).values())
    if None in centers:
        centers.append(min(ordered, key=lambda c: rows[c]["mean_tpot"]))
    for center in centers:
        if center is None:
            continue
        i = ordered.index(center)
        for j in (i - 1, i + 1):
            if 0 <= j < len(ordered) and abs(ordered[j] - center) > 1:
                return (center + ordered[j]) // 2, "near_best"
    return None


def search(kind, spec, measure, checkpoint=None):
    """New measurements always follow the exact grid approved in the preview."""
    if not isinstance(spec, dict) or spec.get("mode") != "fixed":
        raise ValueError("only fixed concurrency is supported for live runs")
    return _evaluate(kind, spec, measure, checkpoint)


def _evaluate(kind, spec, measure, checkpoint=None):
    validate_policy(spec)
    if kind not in ("IFB", "Prefill", "Decode"):
        raise ValueError("unknown stage")
    trace = dict(mode=spec["mode"], order=[], actions=[], reason=None)
    rows = {}

    def probe(c, action):
        if c in rows:
            raise ValueError("duplicate probe")
        trace["order"].append(c)
        trace["actions"].append(action)
        if checkpoint:
            checkpoint(trace)
        row = measure(c)
        keys = ["input_new"] if kind == "Prefill" else ["output_tps"]
        if kind == "Decode":
            keys.append("mean_tpot")
        if (row.get("type") != kind or row.get("concurrency") != c
                or row.get("eligible") is not True or row.get("success") != 1
                or row.get("completed") != 5*c or row.get("requests") != 5*c
                or row.get("smoke") or any(type(row.get(k)) not in (float, int)
                    or not math.isfinite(row[k]) or row[k] <= 0 for k in keys)):
            raise ValueError(f"invalid {kind} observation at C={c}")
        rows[c] = row

    if spec["mode"] == "fixed":
        for c in tuple(spec["levels"]):
            probe(c, "fixed")
        reason = "fixed_grid"
    else:
        # Only replay() may reach this branch with archived on-disk observations.
        maximum = spec["max_concurrency"]
        expansion = []
        c = 1
        while True:
            probe(c, "expand")
            expansion.append(c)
            reason = _stopping_reason(kind, rows, expansion, maximum)
            # When the leading point is also the newest observation, confirm
            # that one more expansion cannot materially lift the incumbent.
            if reason=="plateau" and c in scores(kind,rows).values():
                if len(expansion)==MIN_PROBES or not _stopping_reason(kind,rows,expansion[:-1],maximum):
                    reason=None
            if reason:
                break
            c = min(2*c, maximum) if maximum else 2*c
        while True:
            step = _refine(kind, rows)
            if not step:
                break
            probe(*step)
    trace.update(reason=reason, winners=scores(kind, rows),
                 highest=max(rows), contiguous=len(rows) == max(rows))
    if checkpoint:
        checkpoint(trace)
    return trace


def note(trace):
    if len(trace["order"]) == 1:
        c=trace["order"][0]
        return ("固定档" if trace["mode"]=="fixed" else "自动寻优，受用户上限限制") + f"，仅 C={c}，单档不足以判断峰值。"
    text = {"fixed_grid": "固定档，仅在指定档位选优",
            "user_limit": "自动寻优，已到用户设定上限",
            "plateau": "自动寻优，最近两次升档的最高吞吐累计提升不超过 2%",
            "over_50_twice": "自动寻优，连续两次升档的平均 TPOT 均 ≥50 ms"}[trace["reason"]]
    coverage = "连续" if trace["contiguous"] else "抽样"
    return f"{text}。共 {len(trace['order'])} 档，最高 C={trace['highest']}（{coverage}），仅代表实测范围。"


def replay(kind, spec, stage, rows):
    available = {r["concurrency"]: r for r in rows}
    def fetch(c):
        if c not in available:
            raise ValueError(f"missing required {kind} C={c}")
        return available[c]
    result = _evaluate(kind, spec, fetch)
    expected = sorted(result["order"])
    if (len(rows) != len(expected) or stage.get("validated") is not True or stage.get("search") != result
            or stage.get("concurrency") != expected
            or stage.get("cases") != [f"{kind}/c{c}" for c in expected]):
        raise ValueError(f"{kind}: inconsistent search order, stopping reason, or winner")
    return result
