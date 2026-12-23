"""Offline verification for schema 2. Never run a recorded command or contact a service."""

import contextlib
import io
import json
from pathlib import Path, PureWindowsPath
import sys

from validate_rows import family


def native_tools():
    # Only load the installed sibling package. No paths from the result bundle
    # are imported, and native_bench.build_command always runs in dry-run mode.
    scripts = Path(__file__).resolve().parents[2] / "inference-perf-run" / "scripts"
    if not (scripts / "native_bench.py").is_file():
        raise ValueError("schema_version=2 需要同一工具包中的 inference-perf-run/scripts")
    sys.path.insert(0, str(scripts))
    try:
        import native_bench
        import bench_stage
        import service_script
    except ImportError as exc:
        raise ValueError("缺少随包原生结果解析模块") from exc
    finally:
        sys.path.pop(0)
    for module in (native_bench, bench_stage, service_script):
        if Path(module.__file__).resolve().parent != scripts:
            raise ValueError("原生结果解析模块与当前工具包不一致")
    return native_bench, bench_stage, service_script


def read_object(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"缺少 {path.name}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 必须为 JSON 对象")
    return value


def require_matches(actual, expected, source):
    for key, value in expected.items():
        if (key not in actual or type(actual[key]) is not type(value)
                or actual[key] != value):
            raise ValueError(f"{source} 的 {key} 与本轮配置或原始结果不符")


def check_service(case, report, args):
    service = case.get("service")
    if not isinstance(service, dict) or not isinstance(report.get("effective"), dict):
        raise ValueError("缺少有效服务配置")
    guarded = args.sglang_pd_backend is not None
    if guarded:
        if (args.framework != "sglang" or args.sglang_pd_backend != "mooncake"
                or args.kind not in ("Prefill","Decode")
                or (args.kind == "Prefill" and args.prefill_mode != "dedicated")):
            raise ValueError("Mooncake 仅支持独立的 SGLang 单 P 或单 D")
        require_matches(case, dict(sglang_pd_backend="mooncake"), "case.json")
        for obj, source in ((service, "case.json service"), (report, "effective.json")):
            require_matches(obj, dict(requires_fake_prefill=True, role=args.kind.lower(), backend="mooncake"), source)
        require_matches(report["effective"], dict(disaggregation_mode=args.kind.lower(),
                        disaggregation_transfer_backend="mooncake"), "effective.json effective")
    elif case.get("sglang_pd_backend") or service.get("requires_fake_prefill") or report.get("requires_fake_prefill"):
        raise ValueError("未显式选择 Mooncake 模拟对端测试")
    require_matches(service, dict(framework=args.framework, model=args.model,
                                  fake_decode=args.kind == "Decode" and not guarded), "case.json service")
    keys = ("framework", "model", "model_path", "role", "backend", "reported_context", "fake_decode")
    require_matches(report, {key: service[key] for key in keys}, "effective.json")
    if report.get("version") != service.get("version"):
        raise ValueError("effective.json 与 case.json 框架版本不一致")
    if type(service["reported_context"]) is not int or service["reported_context"] < args.input_len + args.output_len:
        raise ValueError("服务上下文容量不足")
    role, backend = service["role"], service["backend"]
    dedicated = args.kind == "Prefill" and args.prefill_mode == "dedicated"
    if args.framework == "sglang":
        regular = role in ("null", "none", None, "")
        single_p = role == "prefill" and bool(backend) and backend != "fake"
        single_d = role == "decode" and backend == ("mooncake" if guarded else "fake")
    else:
        regular = not role and not backend
        single_p = role == "kv_producer" and bool(backend) and backend != "DecodeBenchConnector"
        single_d = role in ("kv_both", "kv_consumer", None) and backend == "DecodeBenchConnector"
    if not (single_d if args.kind == "Decode" else single_p if dedicated else regular):
        raise ValueError("服务角色或传输后端与测试阶段不符")
    return service


def check_command(native, args, command, evidence):
    """Match the full client command, allowing only host paths and client flag variants."""
    if args.execute:
        raise ValueError("不允许执行基准命令")
    expected = native.build_command(args)
    recorded = list(command)
    if not recorded[0] or PureWindowsPath(recorded[1]).name != "bench_capture.py":
        raise ValueError("case.json argv 缺少原生采集入口")
    recorded[:2] = expected[:2]
    sg = args.framework == "sglang"
    dest = "--output-file" if sg else "--result-dir"
    if recorded.count(dest) != 1 or recorded.index(dest) + 1 >= len(recorded):
        raise ValueError(f"case.json argv 缺少唯一的 {dest}")
    index = recorded.index(dest) + 1
    path = PureWindowsPath(recorded[index])
    raw = path if sg else path / "result.json"
    original = PureWindowsPath(evidence)
    if (raw.name != ("result.jsonl" if sg else "result.json") or raw.name != original.name
            or raw.parent.name != args.out.name
            or (original.anchor and raw.as_posix() != original.as_posix())):
        raise ValueError("case.json argv 结果路径与该档原始文件不符")
    recorded[index] = expected[expected.index(dest) + 1]
    # Only supported vLLM clients can suppress readiness probes during Decode.
    if not sg and args.kind == "Decode" and recorded[-2:] == ["--ready-check-timeout-sec", "0"]:
        recorded = recorded[:-2]
    if not sg and not args.tokenizer and recorded[-2:] == ["--tokenizer", native.compat_tokenizer(args.model)]:
        recorded = recorded[:-2]
    if sg:
        # Different SGLang versions may default to either cache behavior.
        if args.allow_flush_cache and "--flush-cache" not in recorded:
            expected.remove("--flush-cache")
        if not args.allow_flush_cache and "--disable-flush-cache" in recorded:
            recorded.remove("--disable-flush-cache")
    if (not sg and args.kind != "Decode" and recorded[-2:] == ["--ready-check-timeout-sec", "0"]):
        recorded = recorded[:-2]
    if recorded != expected:
        raise ValueError("case.json argv 与计划的原生压测参数不符")


def verify_fields(row, computed, skip):
    """Replay the original evidence and supply only previously absent derived fields."""
    # Schema 2 originally omitted P output, D input and both totals.
    # A vLLM client may already have recorded draft counts in result.json.
    kind = row["type"]
    derived = set()
    if kind == "Prefill":
        derived.update(("output_tps", "total_tps"))
    if kind == "Decode":
        derived.update(("input_all", "input_new", "total_cached_tokens", "total_tps"))
    if computed.get("framework") == "vllm":
        derived.update(("spec_num_correct_drafts", "spec_num_proposed_drafts", "spec_verify_ct", "acceptance"))
    expected = {k: v for k, v in computed.items() if k not in skip}
    actual = {k: v for k, v in row.items() if k not in skip}
    for key in derived & expected.keys():
        actual.setdefault(key, expected[key])
    require_matches(actual, expected, "rows.jsonl")
    if actual.keys() != expected.keys():
        raise ValueError("rows.jsonl 含无法从原始结果复算的附加字段")
    row.update(expected)


def verify_native(folder, row, config, settings):
    native, stage_tools, scripts = native_tools()
    case = read_object(folder / "case.json")
    report = read_object(folder.parent / "effective.json")
    kind, c = row["type"], row["concurrency"]
    framework, model = family(config.get("framework")), config.get("benchmark_model")
    commands = config.get("launch_command")
    script = commands.get(kind) if isinstance(commands, dict) else commands
    if not isinstance(script, str) or not isinstance(model, str):
        raise ValueError("清单缺少启动命令或 benchmark_model")
    info = scripts.parse_script(script)
    require_matches(info, dict(model=model, framework=framework), "服务启动命令")
    for stage, key in (("Prefill","p_cards"),("Decode","d_cards")):
        if kind == stage or (kind == "IFB" and (not isinstance(commands,dict) or stage not in commands)):
            scripts.validate_card_count(info, config.get(key))
    backend = config.get("sglang_pd_backend")
    dedicated = kind == "Decode" or (kind == "Prefill" and info["role"] == "Prefill")
    if backend is not None and dedicated:
        scripts.validate_pd_backend(info, kind, backend)
    rate = config.get("prefill_cache_hit_rate")
    stream_rate = config.get("ifb_cache_hit_rate") if kind == "IFB" else (
        rate if kind == "Prefill" and framework == "vllm" else None)
    if stream_rate is not None:
        if (PureWindowsPath(row["evidence"]).name != "result.json" or dedicated
                or "prefill_cache_adapter" in config or "prefill_cache_adapter" in row):
            raise ValueError("invalid controlled stream evidence or service role")
        for axis in ("tp", "pp"):
            if report["effective"].get(axis + "_size", info[axis]) != info[axis]:
                raise ValueError("controlled service topology mismatch")
        scripts_dir = Path(stage_tools.__file__).resolve().parent
        sys.path.insert(0, str(scripts_dir))
        try:
            import cache_grid
        finally:
            sys.path.pop(0)
        if Path(cache_grid.__file__).resolve().parent != scripts_dir:
            raise ValueError("controlled stream module does not belong to this installation")
        osl = settings["prefill_output_len"] if kind == "Prefill" else settings["output_len"]
        computed = cache_grid.verify_case(folder, info, report, kind, settings["input_len"], osl, c, stream_rate)
        actual = {k:v for k,v in row.items() if k not in ("note", "evidence")}
        expected = {k:v for k,v in computed.items() if k not in ("note", "evidence")}
        require_matches(actual, expected, "rows.jsonl")
        if actual.keys() != expected.keys():
            raise ValueError("unexpected controlled stream fields")
        return
    if kind == "Prefill" and rate is not None:
        if "prefill_cache_adapter" in config or "prefill_cache_adapter" in row:
            raise ValueError("使用过修改版插件的历史结果不能作为原生 Prefill 成绩")
        if (framework != "sglang" or info["role"] not in ("IFB","Prefill")
                or row.get("method") != ("dedicated" if dedicated else "first-token")
                or settings["prefill_output_len"] != 1
                or PureWindowsPath(row["evidence"]).name != "result.jsonl"):
            raise ValueError("指定前缀命中率需要与 SGLang 服务角色对应的逐请求证据")
        for axis in ("tp", "pp"):
            observed = report["effective"].get(axis + "_size")
            if observed is not None and observed != info[axis]:
                raise ValueError(f"启动命令与服务实测 {axis.upper()} 不符")
        scripts_dir = Path(stage_tools.__file__).resolve().parent
        sys.path.insert(0, str(scripts_dir))
        try:
            import controlled_prefill
        finally:
            sys.path.pop(0)
        if Path(controlled_prefill.__file__).resolve().parent != scripts_dir:
            raise ValueError("前缀验证模块与当前工具包不一致")
        computed = controlled_prefill.verify_case(folder, info, report, settings["input_len"], c, rate,
                                                   pd_backend=backend)
        verify_fields(row, computed, {"note", "evidence"})
        return
    argv = case.get("argv")
    if not isinstance(argv, list) or len(argv) < 3 or any(not isinstance(v, str) for v in argv):
        raise ValueError("case.json 缺少有效 argv")
    osl = settings["prefill_output_len"] if kind == "Prefill" else settings["output_len"]
    args_in = ["--framework", framework, "--kind", kind, "--model", model,
               "--url", stage_tools.url_for(info), "--concurrency", str(c),
               "--out", str(folder), "--input-len", str(settings["input_len"]),
               "--output-len", str(osl)]
    if kind == "Prefill" and info["role"] == "Prefill":
        args_in.append("--prefill-mode=dedicated")
    elif info["role"] != ("IFB" if kind == "Prefill" else kind):
        raise ValueError("启动命令角色与测试阶段不一致")
    if kind != "Decode" and type(case.get("seed")) is int:
        args_in.extend(["--seed", str(case["seed"])])
    if argv[2] == "sglang.bench_serving":
        args_in.append("--legacy-sglang")
    if case.get("allow_flush_cache") is True:
        args_in.append("--allow-flush-cache")
    if backend is not None and dedicated:
        args_in.extend(["--sglang-pd-backend", backend])
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            args = native.parse_args(args_in)
    except SystemExit as exc:
        raise ValueError("清单中含无效原生压测配置") from exc
    require_matches(case, dict(kind=kind, method=args.method, smoke=False, warmups=0,
                               seed=args.seed, requests=args.requests, concurrency=c,
                               input_len=args.input_len, output_len=args.output_len,
                               allow_flush_cache=args.allow_flush_cache), "case.json")
    check_command(native, args, argv, row["evidence"])
    service = check_service(case, report, args)
    draft=stage_tools.draft_label(info,report["effective"],row)
    if draft!="待确认" or config.get("search_policy") is not None:
        if not row.get("draft"):
            row["draft"]=draft
        require_matches(row,{"draft":draft},"rows.jsonl")
    if config.get("search_policy") is not None:
        parallel=stage_tools.format_parallel(info,report)
        # Older archives used the long spelling. Only accept an exact match
        # to the topology we can independently reconstruct from effective.json.
        if row.get("parallel") == stage_tools.format_parallel(info,report,legacy=True):
            row["parallel"] = parallel
        require_matches(row,{"parallel":parallel},"rows.jsonl")
    for axis in ("tp","pp"):
        observed = report["effective"].get(axis+"_size")
        if observed is not None and observed != info[axis]:
            raise ValueError(f"启动命令与服务实测 {axis.upper()} 不符")
    if (kind=="IFB" or (kind=="Prefill" and args.prefill_mode=="first-token")) and not stage_tools.valid_probe(report.get("smoke")):
        raise ValueError("普通服务缺少有效的已知答案短生成检查")
    if (folder / "result.spec").is_symlink():
        raise ValueError("result.spec 必须为本轮本地文件")
    computed = native.read_result(args, service)
    # The suite adds deployment annotations after native collection. Their
    # presentation does not affect eligibility or the recomputed measurements.
    annotations = {"parallel", "draft", "note", "evidence"}
    verify_fields(row, computed, annotations)
