"""Describe attention and expert parallelism from recorded runtime facts."""
import json
from pathlib import Path


def _size(value):
    return value if type(value) is int and value > 0 else None


def model_evidence(info, cfg):
    """Online only. Read a trusted launch path, never a path chosen by an HTTP response."""
    model = info.get("model")
    served = cfg.get("model_path") or cfg.get("model")
    if (not isinstance(model, str) or not isinstance(served, str)
            or model.rstrip("/") != served.rstrip("/") or not Path(model).is_absolute()):
        return {}
    try:
        data = json.loads((Path(model) / "config.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    text = data.get("text_config") or data
    if not isinstance(text, dict):
        return {}
    selected = {}
    if isinstance(text.get("model_type"), str):
        selected["model_type"] = text["model_type"]
    for field in ("n_routed_experts", "num_experts", "num_local_experts"):
        value = text.get(field)
        if type(value) is int and value >= 0:
            selected["num_experts"] = value
            break
    return selected


def _partition(width, *parts):
    """Refuse to round a contradictory topology into a plausible TP."""
    if width is None or None in parts:
        return None
    for part in parts:
        if width % part:
            return None
        width //= part
    return width


def _expert_kind(cfg):
    family = str(cfg.get("model_type") or "").lower()
    counts = [cfg.get(k) for k in ("num_experts", "n_routed_experts", "num_local_experts")]
    # EP=1 does not imply a dense model. An absent expert field alone proves nothing.
    if (any(_size(n) for n in counts) or "moe" in family or cfg.get("is_moe") is True):
        return "moe"
    if (family in {"qwen3_5_text", "qwen3_5", "qwen3", "qwen2", "llama"}
            or cfg.get("is_moe") is False or any(type(n) is int and n == 0 for n in counts)):
        return "dense"
    return None


def format_parallel(info, report, *, legacy=False):
    """Pure formatter for both live annotation and offline replay of effective.json."""
    cfg = report.get("effective") or {}
    vllm = (report.get("framework") or info.get("framework")) == "vllm"
    tp = _size(cfg.get("tp_size", info.get("tp")))
    pp = _size(cfg.get("pp_size", info.get("pp", 1)))
    dp = _size(cfg.get("dp_size", 1))
    cp = _size(cfg.get("attn_cp_size", 1))
    # Older SGLang consumed --dp-size inside attention when DP attention
    # was enabled. Newer versions report that group and replicas separately.
    if cfg.get("attn_dp_size") is not None:
        attn_dp, replicas = _size(cfg["attn_dp_size"]), dp
    elif not vllm and cfg.get("enable_dp_attention") is True:
        attn_dp, replicas = _size(cfg.get("dp_size")), 1
    else:
        attn_dp, replicas = 1, dp
    attn_tp = _partition(tp, cp, attn_dp)
    attention = f"tp{attn_tp or '?'}"
    if attn_dp != 1 or legacy:
        attention = f"dp{attn_dp or '?'}/" + attention
    if cp != 1:
        attention += f"/cp{cp or '?'}"
    if not attn_tp:
        attention += "（待核）"

    # SGLang's MoE and attention both partition the same TP world independently.
    # The attention TP computed above must not be reused as the expert TP.
    ep = _size(cfg.get("moe_ep_size") if cfg.get("moe_ep_size") is not None else cfg.get("ep_size"))
    moe_dp = _size(cfg.get("moe_dp_size", 1))
    kind = _expert_kind(cfg)
    sharded = (ep or 1) > 1 or (moe_dp or 1) > 1
    if kind == "dense":
        experts = "MoE 待核" if sharded else ("dense" if legacy else "")
    elif kind == "moe" or sharded:
        if vllm:
            # vLLM EP may span DP. Do not apply the SGLang factorization.
            experts = f"ep{ep}" if ep else "MoE 待核"
        else:
            moe_tp = _partition(tp, ep, moe_dp)
            experts = f"ep{ep or '?'}"
            if moe_tp != 1:
                experts += f"/tp{moe_tp or '?'}"
            if moe_dp != 1:
                experts += f"/dp{moe_dp or '?'}"
            if not moe_tp:
                experts += "（待核）"
    else:
        experts = "MoE 待核"
    extra = []
    if pp != 1:
        extra.append(f"pp{pp or '?'}")
    if replicas != 1:
        extra.append(f"副本{replicas or '?'}")
    strategy = f"{attention} + {experts}" if experts else attention
    return strategy + ("（" + "，".join(extra) + "）" if extra else "")
