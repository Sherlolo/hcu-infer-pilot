"""Static inspection of a restricted, single foreground service launch script.

Never executes or sources input. This parser is not a sandbox for untrusted code:
the caller must only run scripts from an authorized, trusted source.
"""
import json
import math
import re
from pathlib import PurePosixPath
from typing import NamedTuple


class Word(NamedTuple):
    value: str
    start: int
    end: int


_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_VAR = re.compile(r"\$(?:([A-Za-z_][A-Za-z_0-9]*)|\{([A-Za-z_][A-Za-z_0-9]*)\})")
_ASSIGN = re.compile(r"([A-Za-z_][A-Za-z_0-9]*)=")
_DEVICE_KEYS = ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")


def _error(reason):
    raise ValueError(reason + ". Provide a simple foreground script for this stage.")


def _commands(text, variables):
    """Tokenize simple Bash words, preserving source offsets for surgical edits."""
    i = 0
    words = []
    while i < len(text):
        c = text[i]
        if c in " \t":
            i += 1
            continue
        if c in "\r\n;":
            if words:
                yield words
                words = []
            elif c == ";":
                _error("Unexpected shell separator")
            i += 1
            continue
        if c == "#":
            i = text.find("\n", i)
            if i < 0:
                break
            continue
        if text.startswith(("\\\n", "\\\r\n"), i):
            i = text.index("\n", i) + 1
            continue
        start, value, quote = i, [], None
        while i < len(text):
            c = text[i]
            if not quote and c in " \t\n\r;":
                break
            if c in ("'", '"') and (not quote or quote == c):
                quote = None if quote else c
                i += 1
                continue
            if quote != "'":
                if c == "\\":
                    if i + 1 >= len(text):
                        _error("Trailing escape")
                    if text.startswith(("\\\n", "\\\r\n"), i):
                        i = text.index("\n", i) + 1
                        continue
                    i += 1
                    c = text[i]
                    if quote and c not in ('"', "\\", "$", "`"):
                        value.append("\\")
                elif c == "$":
                    match = _VAR.match(text, i)
                    if not match:
                        _error("Unsupported parameter expansion or command substitution")
                    name = match[1] or match[2]
                    if name not in variables:
                        _error("Unresolved shell variable " + name)
                    replacement = variables[name]
                    if not quote and (not replacement or re.search(r"[\s*?\[]", replacement)):
                        _error("Quote variable " + name + " to avoid field splitting or globbing")
                    value.append(replacement)
                    i = match.end()
                    continue
                elif c == "`" or (not quote and c in "&|()<>*?[]{}~"):
                    _error("Unsupported shell operator, substitution, redirection or glob")
            if c in "\r\n" and not quote:
                _error("Use backslash continuations rather than multiline literals")
            value.append(c)
            i += 1
        if quote:
            _error("Unterminated quote")
        words.append(Word("".join(value), start, i))
    if words:
        yield words


def _launch(text):
    variables, exported = {}, set()
    command = None
    for words in _commands(text, variables):
        if command is not None:
            _error("Multiple commands or statements after the service")
        if words[0].value == "set":
            settings = " ".join(w.value for w in words[1:])
            if not re.fullmatch(r"-(?:[eux]+|[eux]*o pipefail)", settings):
                _error("Only set -e, -u, -x and -o pipefail are supported")
            continue
        if words[0].value == "ulimit":
            if (len(words) != 3 or not re.fullmatch(r"-[SH]?[csnl]", words[1].value)
                    or not re.fullmatch(r"[0-9]+", words[2].value)):
                _error("Expected ulimit with one of -c, -s, -n, -l and a numeric value")
            continue
        exporting = words[0].value == "export"
        if exporting:
            words = words[1:]
            if not words:
                _error("Empty export")
        assignments = {}
        while words:
            word = words[0]
            match = _ASSIGN.match(text, word.start)
            if match:
                assignments[match[1]] = word.value.partition("=")[2]
            elif exporting and _NAME.fullmatch(word.value) and word.value in variables:
                assignments[word.value] = variables[word.value]
            else:
                break
            words = words[1:]
        if exporting and words:
            _error("Unresolved or unsupported export")
        if not words:
            variables.update(assignments)
            if exporting:
                exported.update(assignments)
            continue
        if words[0].value == "exec":
            words = words[1:]
        if words and words[0].value in ("env", "/usr/bin/env"):
            words = words[1:]
            while words and _ASSIGN.match(words[0].value):
                name, _, value = words[0].value.partition("=")
                assignments[name] = value
                words = words[1:]
        if not words:
            _error("Missing service command")
        env = {k: variables[k] for k in exported}
        env.update(assignments)
        command = words, env
    if command is None:
        _error("No foreground service found")
    return command


def _entry(words):
    exe = PurePosixPath(words[0].value).name
    args = words[1:]
    if exe in ("sglang", "vllm"):
        framework = exe
    elif re.fullmatch(r"python(?:3(?:\.\d+)?)?", exe):
        while args and args[0].value in ("-u", "-B"):
            args = args[1:]
        if len(args) < 2 or args[0].value != "-m":
            _error("Expected python -m and a supported launch module")
        module = args[1].value
        args = args[2:]
        if module in ("sglang.launch_server", "hcu_sglang.launch_server"):
            return "sglang", args
        if module in ("vllm.entrypoints.openai.api_server", "vllm.entrypoints.api_server"):
            return "vllm", args
        if module not in ("sglang.cli.main", "vllm.entrypoints.cli.main"):
            _error("Unknown Python service entry point")
        framework = module.split(".")[0]
    else:
        _error("Expected sglang serve, vllm serve or python -m")
    if not args or args[0].value != "serve":
        _error("Expected the serve subcommand")
    return framework, args[1:]


_FLAGS = {
    "--host": "host", "--port": "port", "--model": "model", "--model-path": "model",
    "--tp": "tp", "-tp": "tp", "--tp-size": "tp", "--tensor-parallel-size": "tp",
    "--data-parallel-size": "dp", "-dp": "dp", "--dp-size": "dp", "--dp": "dp",
    "--pp": "pp", "-pp": "pp", "--pp-size": "pp", "--pipeline-parallel-size": "pp",
    "--base-gpu-id": "base_gpu_id", "--gpu-id-step": "gpu_id_step",
    "--kv-cache-dtype": "kv_cache_dtype", "--quantization": "quantization", "-q": "quantization",
    "--speculative-algorithm":"speculative_algorithm",
    "--speculative-num-steps":"speculative_num_steps",
    "--speculative-eagle-topk":"speculative_eagle_topk",
    "--speculative-num-draft-tokens":"speculative_num_draft_tokens",
    "--speculative-dspark-block-size":"speculative_dspark_block_size",
    "--disaggregation-mode": "mode", "--disaggregation-transfer-backend": "backend",
    "--disaggregation-bootstrap-port": "bootstrap_port", "--kv-transfer-config": "kv",
    "--speculative-config": "spec",
    "--speculative-config.rejection-sample-method": "rejection_sample_method",
    "--speculative-config.synthetic-acceptance-length": "synthetic_acceptance_length",
    "--speculative-config.num-speculative-tokens": "num_speculative_tokens",
    "--nnodes": "nnodes", "--node-rank": "node_rank",
}
_REPLAY = "--enable-gdn-ssm-replay"


def _options(args):
    values, spans = {}, {}
    i = 0
    if args and not args[0].value.startswith("-"):
        values["model"] = args[0].value
        i = 1
    while i < len(args):
        word = args[i]
        key, sep, value = word.value.partition("=")
        key = key.replace("_", "-")
        if key in ("--", "--config", "--config-file", "--config-path"):
            _error("An option terminator or external configuration obscures the service arguments")
        if key == _REPLAY:
            name = "replay"
            if not sep and i + 1 < len(args) and args[i + 1].value.lower() in ("true", "false", "0", "1"):
                i += 1
            value = True
        elif key in _FLAGS:
            name = _FLAGS[key]
            if not sep:
                i += 1
                if i >= len(args) or args[i].value.startswith("-"):
                    _error("Missing value for " + key)
                value = args[i].value
            if not value.strip():
                _error("Empty value for " + key)
        else:
            if key.startswith("--disaggregation-"):
                _error("Unsupported disaggregation option " + key)
            i += 1
            continue
        if name in values:
            _error("Duplicate or ambiguous service option " + name)
        values[name] = value
        spans[name] = (word.start, args[i].end)
        i += 1
    return values, spans


def _positive(value, name, maximum=None):
    if not re.fullmatch("[0-9]+", str(value)) or int(value) < 1 or (maximum and int(value) > maximum):
        _error("Invalid " + name)
    return int(value)


def _role(framework, options):
    if framework == "sglang":
        if "kv" in options:
            _error("vLLM connector supplied to SGLang")
        mode = options.get("mode", "null").lower()
        roles = {"null": "IFB", "none": "IFB", "prefill": "Prefill", "decode": "Decode"}
        if mode not in roles:
            _error("Unknown disaggregation mode")
        return roles[mode], options.get("backend", "")
    if any(k in options for k in ("mode", "bootstrap_port", "backend")):
        _error("SGLang disaggregation flags supplied to vLLM")
    if "kv" not in options:
        return "IFB", ""
    try:
        cfg = json.loads(options["kv"])
    except ValueError:
        _error("Expected a quoted JSON object for --kv-transfer-config")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("kv_connector"), str) or not cfg["kv_connector"]:
        _error("Invalid kv_connector")
    backend, role = cfg["kv_connector"], cfg.get("kv_role")
    if backend == "DecodeBenchConnector" and role in (None, "kv_consumer", "kv_both"):
        return "Decode", backend
    if backend != "DecodeBenchConnector" and role in ("kv_producer", "kv_consumer"):
        return ("Prefill" if role == "kv_producer" else "Decode"), backend
    _error("Ambiguous or inconsistent vLLM connector role")


def _vllm_spec(opts):
    try:
        spec = json.loads(opts.get("spec", "{}"))
    except ValueError:
        _error("Expected a quoted JSON object for --speculative-config")
    if not isinstance(spec, dict):
        _error("Invalid --speculative-config")
    for key in ("rejection_sample_method", "synthetic_acceptance_length", "num_speculative_tokens"):
        if key in opts:
            if key in spec:
                _error("Ambiguous speculative option " + key)
            spec[key] = opts[key]
    if spec.get("rejection_sample_method") != "synthetic":
        return {}
    selected = {"rejection_sample_method": "synthetic"}
    if spec.get("num_speculative_tokens") is not None:
        selected["num_speculative_tokens"] = _positive(spec["num_speculative_tokens"], "draft count")
    if spec.get("synthetic_acceptance_length") is not None:
        value = spec["synthetic_acceptance_length"]
        if type(value) not in (str, int, float):
            _error("Invalid synthetic acceptance length")
        length = float(value)
        if not math.isfinite(length) or length < 1:
            _error("Invalid synthetic acceptance length")
        selected["synthetic_acceptance_length"] = length
    if spec.get("synthetic_acceptance_rates") is not None:
        selected["synthetic_acceptance_rates"] = spec["synthetic_acceptance_rates"]
    return selected


def simulation_label(info, effective):
    """Keep the configured target separate from measured draft counters."""
    if info["framework"] != "vllm":
        return info.get("acceptance_simulation")
    requested = info.get("rejection_sample_method")
    method = effective.get("rejection_sample_method") or requested
    disabled = "speculative_algorithm" in effective and effective["speculative_algorithm"] is None
    if requested == "synthetic" and (method != requested or disabled):
        raise ValueError("vLLM server does not use the requested synthetic sampler")
    if method != "synthetic":
        return None

    def matching(key, runtime_key):
        declared, observed = info.get(key), effective.get(runtime_key)
        if declared is not None and observed is not None and declared != observed:
            raise ValueError("vLLM server disagrees with requested " + key)
        return declared if observed is None else observed

    length = matching("synthetic_acceptance_length", "synthetic_acceptance_length")
    tokens = matching("num_speculative_tokens", "speculative_num_draft_tokens")
    # vLLM can serialize the length as null and retain only unconditional,
    # per-position survival probabilities. Their sum excludes the bonus token.
    rates = effective.get("synthetic_acceptance_rates", info.get("synthetic_acceptance_rates"))
    if rates is not None:
        if (not isinstance(rates, list) or not rates
                or any(type(r) not in (int, float) or not 0 <= r <= 1 for r in rates)
                or any(a < b for a, b in zip(rates, rates[1:]))):
            raise ValueError("Invalid synthetic acceptance probabilities")
        if tokens is None:
            tokens = len(rates)
        resolved = 1 + math.fsum(rates)
        if len(rates) != tokens or (length is not None and not math.isclose(resolved, length, rel_tol=1e-6)):
            raise ValueError("Inconsistent synthetic acceptance length, rates or draft count")
        length = resolved
    if length is None or tokens is None:
        return "模拟接受率（vLLM synthetic）"
    if (type(tokens) is not int or tokens < 1 or type(length) not in (float, int)
            or not math.isfinite(length) or not 1 <= length <= tokens + 1):
        raise ValueError("Invalid synthetic acceptance length or draft count")
    return f"模拟接受率（目标 {(length - 1) / tokens:.2%}，长度 {length:g}，草稿 {tokens}）"


def _inspect(text):
    if not isinstance(text, str) or not text.strip() or "\x00" in text:
        _error("Empty or invalid script")
    words, env = _launch(text)
    framework, args = _entry(words)
    opts, spans = _options(args)
    if not opts.get("model", "").strip():
        _error("No explicit model path or name")
    if opts.get("nnodes", "1") != "1" or opts.get("node_rank", "0") != "0":
        _error("Multi-node launches require explicit management")
    masks = {env[k] for k in _DEVICE_KEYS if k in env}
    if len(masks) > 1 or "" in masks:
        _error("Conflicting or empty device masks")
    if opts.get("base_gpu_id","0") != "0" or opts.get("gpu_id_step","1") != "1":
        _error("Specify physical cards via one visible-device mask instead of a GPU offset or stride")
    role, backend = _role(framework, opts)
    sg = framework == "sglang"
    port = _positive(opts.get("port", 30000 if sg else 8000), "service port", 65535)
    bootstrap = None
    if "bootstrap_port" in opts:
        bootstrap = _positive(opts["bootstrap_port"], "bootstrap port", 65535)
        if bootstrap == port:
            _error("Service and bootstrap port must differ")
    info = dict(framework=framework, model=opts["model"], host=opts.get("host", "127.0.0.1" if sg else "0.0.0.0"),
                pp=_positive(opts.get("pp", 1), "PP size"),
                port=port, tp=_positive(opts.get("tp", 1), "TP size"), devices=next(iter(masks), ""),
                role=role, backend=backend, bootstrap_port=bootstrap, kv_cache_dtype=opts.get("kv_cache_dtype", ""),
                quantization=opts.get("quantization", ""))
    if "dp" in opts:
        # Legacy SGLang DP attention divides the TP group instead of adding replicas.
        attention_dp = sg and any(a.value.split("=")[0].replace("_", "-") == "--enable-dp-attention"
                                  for a in args)
        if not attention_dp:
            info["replicas"] = _positive(opts["dp"], "dp")
    info.update({k:v for k,v in opts.items() if k.startswith("speculative_")})
    if not sg:
        info.update(_vllm_spec(opts))
        if info.get("rejection_sample_method") == "synthetic":
            info["acceptance_simulation"] = simulation_label(info, {})
    # Only an exported or command-local setting reaches the service. Never
    # infer simulation from the observed acceptance rate or a DSpark flag.
    if sg and "SGLANG_SIMULATE_ACC_LEN" in env:
        try:
            length = float(env["SGLANG_SIMULATE_ACC_LEN"])
        except ValueError:
            length = 0
        if length > 0:
            label = "模拟接受率"
            if (length == 5 and env.get("SGLANG_SIMULATE_ACC_METHOD") == "match-expected"
                    and opts.get("speculative_dspark_block_size") == "5"
                    and opts.get("speculative_algorithm", "DSPARK").upper() == "DSPARK"):
                label += "（目标猜 5 中 4）"
            info["acceptance_simulation"] = label
    return info, spans, words[-1].end


def device_numbers(mask):
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", mask):
        _error("Expected a comma-separated list of numeric device IDs")
    ids = list(map(int, mask.split(",")))
    if len(set(ids)) != len(ids):
        _error("Duplicate physical device ID")
    return ids


def validate_card_count(info, count):
    """Single-node TP and PP require distinct cards. A mask can expose extra idle cards."""
    if type(count) is not int or count < info["tp"] * info.get("pp", 1) * info.get("replicas", 1):
        _error("Physical card count below TP x PP x replicas")
    if info["devices"] and count > len(device_numbers(info["devices"])):
        _error("Physical card count exceeds visible devices")


def parse_script(text: str) -> dict:
    """Return statically declared launch settings, without inspecting the runtime."""
    return _inspect(text)[0]


def validate_pd_backend(info, kind, backend):
    if backend is None:
        return
    if backend != "mooncake" or kind not in ("Prefill", "Decode") or info["framework"] != "sglang":
        _error("--sglang-pd-backend mooncake requires dedicated SGLang Prefill or Decode")
    if info["role"] != kind or info["backend"] != backend:
        _error("service script must match --sglang-pd-backend mooncake and the requested role")


def derive_script(text: str, kind: str, sglang_pd_backend=None) -> str:
    """Preserve source except for stage flags and incompatible GDN replay."""
    info, spans, end = _inspect(text)
    if kind == info["role"]:
        validate_pd_backend(info, kind, sglang_pd_backend)
        return text
    if kind not in ("Prefill", "Decode") or info["role"] != "IFB" or info["framework"] != "sglang":
        _error("Only SGLang IFB can be converted automatically to Prefill or Decode")
    if sglang_pd_backend not in (None, "mooncake"):
        _error("unsupported --sglang-pd-backend")
    remove = {"mode", "backend", "bootstrap_port", "replay"}
    if kind == "Prefill":
        port = info["port"]
        bootstrap = port + 121 if port <= 65535 - 121 else port - 121
        flags = (f" --disaggregation-mode prefill --disaggregation-transfer-backend {sglang_pd_backend or 'mooncake_tcp'}"
                 f" --disaggregation-bootstrap-port {bootstrap}")
    else:
        flags = f" --disaggregation-mode decode --disaggregation-transfer-backend {sglang_pd_backend or 'fake'}"
    result = text[:end] + flags + text[end:]
    for start, stop in sorted((spans[k] for k in remove if k in spans), reverse=True):
        result = result[:start] + result[stop:]
    updated = parse_script(result)
    validate_pd_backend(updated, kind, sglang_pd_backend)
    if updated["role"] != kind or any(updated[k] != v for k, v in info.items()
                                      if k not in ("role", "backend", "bootstrap_port")):
        _error("Stage conversion changed unrelated launch settings")
    return result
