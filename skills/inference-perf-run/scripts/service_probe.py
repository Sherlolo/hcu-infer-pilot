"""Use effective service settings and a real short request before a sweep."""
import json
import os
import re
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from fake_decode import _object, verify_config, verified_limit
from service_script import simulation_label, validate_pd_backend
from parallel_strategy import format_parallel, model_evidence


def http(base, path, body=None, timeout=15):
    headers = {"Content-Type": "application/json"}
    if os.getenv("BENCH_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["BENCH_API_KEY"]
    data = None if body is None else json.dumps(body).encode()
    try:
        with urlopen(Request(base + path, data, headers), timeout=timeout) as response:
            data = response.read()
            return json.loads(data) if data and path != "/health" else {}
    except HTTPError as error:
        if error.code == 404 and path == "/server_info":
            return http(base, "/get_server_info")
        raise


def wait_ready(base, timeout, process=None):
    deadline = time.monotonic() + timeout
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"service exited {process.returncode}, check server.log")
        try:
            http(base, "/health", timeout=8)
            return
        except (OSError, ValueError) as e:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"service not ready: {e}") from e
            time.sleep(4)


def valid_probe(smoke):
    """Minimal text-generation canary. A nonempty HTTP response is insufficient."""
    if not isinstance(smoke,dict) or smoke.get("finish_reason") not in ("stop","length"):
        return False
    text=smoke.get("text")
    if not isinstance(text,str) or type(smoke.get("tokens")) is not int or smoke["tokens"]<1:
        return False
    text=text.strip().lstrip("*.\"'“‘【 \n\t")
    return bool(re.match(r"(?i)^(?:(?:the capital of france is|it is)\s+)?Paris\b|^(?:法国的?首都是)?巴黎",text))


def generation_check(url,model):
    body=dict(model=model,prompt="The capital of France is",max_tokens=16,temperature=0)
    fallback=dict(model=model,temperature=0,max_tokens=96,
                  messages=[dict(role="user",content="What is the capital of France? Answer with only the city name.")])
    for endpoint,data in (("/v1/completions",body),("/v1/chat/completions",fallback)):
        try:
            r=http(url,endpoint,data,timeout=300)
        except HTTPError as exc:
            if endpoint=="/v1/completions" and exc.code in (400,404,405,422):
                continue
            raise ValueError(f"short real generation failed, HTTP {exc.code}") from exc
        choice=r["choices"][0]
        text=choice.get("text") if endpoint=="/v1/completions" else (choice.get("message") or {}).get("content")
        smoke=dict(endpoint=endpoint,text=(text or "")[:150],finish_reason=choice.get("finish_reason"),
                   tokens=r.get("usage",{}).get("completion_tokens"))
        if valid_probe(smoke):
            return smoke
    raise ValueError("short real generation failed: expected Paris or 巴黎, check model and tokenizer before benchmarking")


def preflight(info, url, stage, isl, osl, method, sglang_pd_backend=None):
    validate_pd_backend(info,stage,sglang_pd_backend)
    sg = info["framework"] == "sglang"
    response = http(url, "/server_info" if sg else "/server_info?config_format=json")
    entries = http(url, "/v1/models")["data"]
    models = [x["id"] for x in entries]
    response = _object(response, "server_info")
    key = "server_args" if sg else "vllm_config"
    cfg = _object(response.get(key, response), key)
    # vLLM can encode individual config sections as JSON strings. Read only
    # the effective sections, never nested draft models or example settings.
    primary = cfg if sg else _object(cfg.get("model_config", cfg), "model_config")
    limit = verified_limit(primary, info["model"], entries)
    result = verify_config(response, info["framework"], info["model"], stage, isl, osl, method, limit,
                           sglang_pd_backend)
    alias = primary.get("served_model_name")
    expected = [info["model"]] + (alias if isinstance(alias, list) else [alias])
    selected = next((v for v in expected if v and v in models), None)
    if not selected:
        raise ValueError("model ID differs from server_info")
    if limit is not None and limit < isl + osl:
        raise ValueError("model API reports insufficient context")
    parallel = {} if sg else _object(cfg.get("parallel_config", {}), "parallel_config")
    tp = cfg.get("tp_size") if sg else parallel.get("tensor_parallel_size")
    if tp is not None and tp != info["tp"]:
        raise ValueError(f"TP mismatch: script {info['tp']}, server {tp}")
    keys = ("tp_size", "dp_size", "pp_size", "ep_size", "node_rank", "nnodes",
            "attn_dp_size","attn_cp_size","moe_dp_size","moe_ep_size","enable_dp_attention",
            "model_type","num_experts","n_routed_experts","num_local_experts","is_moe",
            "speculative_dspark_block_size",
            "speculative_algorithm", "speculative_num_steps", "speculative_eagle_topk",
            "speculative_num_draft_tokens", "quantization", "kv_cache_dtype",
            "max_total_num_tokens", "max_running_requests", "max_req_input_len",
            "attention_backend", "disaggregation_mode", "disaggregation_transfer_backend",
            "enable_gdn_ssm_replay", "context_length", "mem_fraction_static",
            "cuda_graph_backend_prefill", "cuda_graph_backend_decode")
    settings = {key:cfg.get(key) for key in keys if key in cfg}
    if not sg:
        if "speculative_config" in cfg:
            spec=cfg["speculative_config"]
            if isinstance(spec,str):
                spec=json.loads(spec)
            if spec is None:
                settings["speculative_algorithm"]=None
            else:
                if not isinstance(spec,dict):
                    raise ValueError("invalid speculative_config")
                settings["speculative_algorithm"]=spec.get("method") or "已启用（算法待确认）"
                settings["speculative_num_draft_tokens"]=spec.get("num_speculative_tokens")
                for key in ("rejection_sample_method", "synthetic_acceptance_length", "synthetic_acceptance_rates"):
                    if spec.get(key) is not None:
                        settings[key] = spec[key]
        for source, target in (("tensor_parallel_size", "tp_size"), ("pipeline_parallel_size", "pp_size"),
                               ("data_parallel_size", "dp_size"), ("expert_parallel_size", "ep_size")):
            if source in parallel:
                settings[target] = parallel[source]
    for name, value in model_evidence(info, primary).items():
        if settings.get(name) is None:
            settings[name] = value
    if sg:
        states = response.get("internal_states") or []
        for key in ("max_total_num_tokens","max_total_tokens","max_req_input_len","max_req_len"):
            candidates=[x.get(key) for x in (cfg,response,*states) if isinstance(x,dict)]
            positive=[v for v in candidates if type(v) is int and v>0]
            if positive:
                limit=min(positive)
                settings[key] = limit
                if limit < isl + (0 if key=="max_req_input_len" else osl):
                    raise ValueError(f"insufficient capacity: {key}={limit}")
    if not sg and cfg.get("cache_config") is not None:
        cache = _object(cfg["cache_config"], "cache_config")
        if "enable_prefix_caching" in cache:
            settings["enable_prefix_caching"] = cache["enable_prefix_caching"]
    if sg and "disable_radix_cache" in cfg:
        settings["disable_radix_cache"] = cfg["disable_radix_cache"]
    details = dict(result, model_ids=models, effective=settings)
    simulation = simulation_label(info, settings)
    if simulation:
        details["acceptance_simulation"] = simulation
    if stage == "IFB" or (stage == "Prefill" and method == "first-token"):
        details["smoke"]=generation_check(url,selected)
        details["request_model"] = selected
    return details


def draft_label(info, cfg, row):
    """Missing telemetry is different from an explicitly disabled algorithm."""
    runtime="speculative_algorithm" in cfg
    source=cfg if runtime else info
    algo=source.get("speculative_algorithm")
    if str(algo).strip().lower() in ("", "none", "off", "false", "disabled"):
        if row.get("spec_num_proposed_drafts") or row.get("spec_verify_ct"):
            return "已启用（算法待确认）"
        return "未启用" if runtime else "待确认"
    text=str(algo).strip()
    keys=("speculative_num_steps","speculative_eagle_topk","speculative_num_draft_tokens")
    if info.get("framework")=="vllm":
        if source.get(keys[-1]) is not None:
            text+=f"（草稿 {source[keys[-1]]}）"
    elif any(source.get(k) is not None for k in keys):
        text+=" "+"/".join(str(source[k]) if source.get(k) is not None else "—" for k in keys)
    if str(algo).upper()=="DSPARK" and source.get("speculative_dspark_block_size"):
        text+=f" (block {source['speculative_dspark_block_size']})"
    return text if runtime else text+"（脚本，生效待确认）"


def annotate(row, info, report):
    cfg = report["effective"]
    row["parallel"] = format_parallel(info, report)
    row["draft"]=draft_label(info,cfg,row)
    notes = [report.get("acceptance_simulation"), row.get("note"), f"卡 {info['devices']}" if info["devices"] else None,
             cfg.get("moe_activation_override"),cfg.get("moe_runtime")]
    for key,label in (("kv_cache_dtype","KV 参数"),("kv_allocation_dtype","KV 实际分配"),
                      ("quantization","量化"),("cuda_graph_backend_decode","Decode Graph")):
        if cfg.get(key):
            notes.append(f"{label} {cfg[key]}")
    row["note"]="。".join(str(x).strip("。") for x in notes if x)
    return row
