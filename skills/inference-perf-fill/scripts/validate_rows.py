"""Validate a single result set before either Feishu planning or Excel export."""

import math


STAGES = ("Prefill", "Decode", "IFB")
FIXED = ("保持固定并发", "固定并发", "fixed_concurrency")


def positive_int(value):
    return type(value) is int and value > 0


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def present(value):
    return value is not None and value != ""


def node_label(value):
    if value is True or str(value).strip().lower() in ("是","yes","true","1"):
        return "是"
    if value is False or str(value).strip().lower() in ("否","no","false","0"):
        return "否"
    if value is None or str(value).strip().lower() in ("","unknown","待确认","待核"):
        return "待确认"
    if value == "不适用":
        return value
    raise ValueError("supernode 必须为是、否、待确认或不适用")


def case_settings(config):
    values = {}
    for key, default in (("input_len", 131072), ("output_len", 1024),
                         ("prefill_output_len", 1), ("waves", 5)):
        values[key] = config.get(key, default)
        if not positive_int(values[key]):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("p_cards", "d_cards"):
        if present(config.get(key)) and not positive_int(config[key]):
            raise ValueError(f"{key} must be a positive integer")
    overrides = config.get("requests_by_concurrency", {})
    if not isinstance(overrides, dict):
        raise ValueError("requests_by_concurrency must map C to request count")
    counts = {}
    for key, count in overrides.items():
        if (not str(key).isdecimal() or int(key) < 1 or not positive_int(count)
                or count < int(key) or int(key) in counts):
            raise ValueError(f"invalid custom request count at C={key}")
        counts[int(key)] = count
    values["counts"] = counts
    return values


def inspect_row(row, settings):
    """Return all exclusions without inventing missing evidence or changing the raw row."""
    kind = row["type"]
    if kind not in STAGES:
        raise ValueError(f"unknown type: {kind}")
    issues = []
    for key in ("cache_hit", "success"):
        value = row.get(key)
        if present(value) and (not number(value) or not 0 <= value <= 1):
            raise ValueError(key + " must be a fraction")
    if row.get("eligible") is not True or row.get("success") != 1:
        issues.append("未确认全部成功且可汇总")
    if (row.get("smoke") or row.get("warmup") or row.get("is_warmup")
            or row.get("phase") in ("smoke", "warmup", "冒烟", "预热")):
        issues.append("冒烟或预热")
    if row.get("sending") not in FIXED or present(row.get("target_rps")):
        issues.append("未确认固定并发")
    if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
        issues.append("缺原始证据")
    c = row.get("concurrency")
    requests = row.get("requests")
    completed = row.get("completed")
    if not positive_int(c):
        issues.append("缺有效并发上限")
    else:
        expected = settings["counts"].get(c, settings["waves"] * c)
        if not positive_int(requests) or requests != expected:
            issues.append(f"C={c} 应发 {expected} 条")
        avg = row.get("avg_concurrency")
        if present(avg) and (not number(avg) or not 0 < avg <= c + 1e-5):
            issues.append("平均并发不在有效范围")
    if (not positive_int(completed) or completed != requests
            or row.get("failed", 0) not in (None, 0)):
        issues.append("完成数与发起数不符或有失败")
    isl = settings["input_len"]
    osl = settings["prefill_output_len"] if kind == "Prefill" else settings["output_len"]
    if (not positive_int(row.get("input_len")) or row["input_len"] != isl
            or not positive_int(row.get("output_len")) or row["output_len"] != osl):
        issues.append(f"{kind} 应为 {isl}/{osl} token")
    if kind == "Decode" and osl < 2:
        issues.append("单 D 输出不足两个 token")
    required = ["duration_s"]
    if kind != "Decode":
        required.append("mean_ttft")
    if kind == "Prefill":
        required.append("input_new")
    if kind != "Prefill":
        required.append("output_tps")
        if osl > 1:
            required.append("mean_tpot")
    for key in required:
        if not number(row.get(key)) or row[key] <= 0:
            issues.append(f"缺有效 {key}")
    if not positive_int(completed):
        return issues
    inp, out = isl * completed, osl * completed
    for key, expected in (("total_input_tokens", inp), ("total_output_tokens", out),
                          ("total_generated_tokens", out)):
        if present(row.get(key)) and (not positive_int(row[key]) or row[key] != expected):
            issues.append(f"{key} 与完成数及长度不符")
    cached = row.get("total_cached_tokens")
    if not present(cached):
        cached = row.get("cached_tokens")
    if present(cached) and kind != "Decode":
        if type(cached) is not int or not 0 <= cached <= inp:
            issues.append("缓存计数越界")
        elif present(row.get("cache_hit")) and not math.isclose(
                row["cache_hit"], cached / inp, abs_tol=0.0001):
            issues.append("缓存命中率与计数不符")
    # Use the recorded counters, not the requested token lengths, for rate checks.
    duration = row.get("duration_s")
    if number(duration) and duration > 0:
        def compare(key, tokens):
            rate = row.get(key)
            if present(rate) and (not number(rate) or rate < 0 or not math.isclose(
                    rate, tokens / duration, rel_tol=0.001, abs_tol=0.005)):
                issues.append(f"{key} 与同轮计数及耗时不符")

        compare("rps", completed)
        if kind != "Decode" and row.get("total_input_tokens") == inp:
            compare("input_all", inp)
            if type(cached) is int and 0 <= cached <= inp:
                compare("input_new", inp - cached)
        if kind != "Prefill" and row.get("total_output_tokens") == out:
            compare("output_tps", out)
        if (kind == "IFB" and row.get("total_input_tokens") == inp
                and row.get("total_output_tokens") == out):
            compare("total_tps", inp + out)
    return issues


def family(framework):
    text = str(framework).strip().lower()
    for name in ("sglang", "vllm"):
        if text.startswith(name):
            return name
    return text


def check_scenarios(rows, config):
    """Compare explicit identities, never infer benchmark settings from headline metrics."""
    if "prefill_cache_adapter" in config or any("prefill_cache_adapter" in row for row in rows):
        raise ValueError("修改过插件的历史数据不能纳入原生测试结果")

    def unique(records, key, expected=None, normalize=lambda v: v):
        values = [expected] + [r.get(key) for r in records]
        observed = [normalize(v) for v in values if present(v)]
        if any(v != observed[0] for v in observed):
            raise ValueError(f"不同场景的 {key} 不一致，请分文件导出")

    # The display model may contain quantization and TP while the CLI uses a local path.
    unique(rows, "model", config.get("benchmark_model"))
    unique(rows, "framework", config.get("framework"), family)
    unique(rows, "framework")
    unique(rows, "supernode", config.get("supernode"), node_label)
    for key in ("hardware", "date", "card_model", "card_memory", "p_cards", "d_cards",
                "sla", "scenario_id", "framework_version"):
        unique(rows, key, config.get(key))
    for stage in STAGES:
        group = [row for row in rows if row["type"] == stage]
        for key in ("parallel", "draft", "method", "cache_policy", "shared_prefix",
                    "temperature", "warmups", "simulated_accept_length", "dataset"):
            unique(group, key, config.get(key))
        unique(group, "target_cache_hit", config.get("target_cache_hit"))
        # Some clients derive a separate seed for each concurrency level.
        for c in {row["concurrency"] for row in group}:
            unique([row for row in group if row["concurrency"] == c], "seed")


def validated(rows, config):
    settings = case_settings(config)
    checked = []
    for row in rows:
        issues = inspect_row(row, settings)
        checked.append((row, issues))
    check_scenarios([row for row, issues in checked if not issues], config)
    return checked
