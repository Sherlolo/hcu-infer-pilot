"""Stream controlled token-ID workloads without saving prompts, generated text or headers."""
import json
import os
from time import monotonic
from urllib.request import Request, urlopen

from bench_stream import check_metadata


def _request(base, path, body=None):
    data = None if body is None else json.dumps(body, separators=(",", ":")).encode()
    req = Request(base.rstrip("/") + path, data, {"Content-Type": "application/json"})
    if os.getenv("BENCH_API_KEY"):
        req.add_unredirected_header("Authorization", "Bearer " + os.environ["BENCH_API_KEY"])
    return req


def get_metrics(base, timeout):
    with urlopen(_request(base, "/metrics"), timeout=timeout) as response:
        return response.read().decode("utf-8")


def _events(response, start, timeout):
    for line in response:
        elapsed = monotonic() - start
        if elapsed > timeout:
            raise TimeoutError("generation exceeded request timeout")
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return
        if not data:
            continue
        event = json.loads(data)
        if not isinstance(event, dict) or event.get("error"):
            raise ValueError("invalid or failed generation event")
        yield elapsed, event
    raise ValueError("incomplete SSE stream, missing [DONE]")


def _completion(event):
    choices = event.get("choices")
    usage = event.get("usage") or {}
    if not isinstance(choices, list) or len(choices) > 1 or not isinstance(usage, dict):
        raise ValueError("expected one completion stream")
    choice = choices[0] if choices else {}
    details = usage.get("prompt_tokens_details") or {}
    if not isinstance(choice, dict) or not isinstance(details, dict) or choice.get("index", 0) != 0:
        raise ValueError("invalid completion chunk")
    fields = dict(usage, id=event.get("id"), cached_tokens=details.get("cached_tokens"))
    if "dp_rank" in event:
        fields["dp_rank"] = event["dp_rank"]
    return fields, choice


def _parse(response, framework, input_len, output_len, rank, start, timeout):
    result = dict(cached_tokens=None, dp_rank=None)
    previous = 0
    finished = False
    for elapsed, event in _events(response, start, timeout):
        if framework == "vllm":
            fields, choice = _completion(event)
        else:
            fields = event.get("meta_info")
            if not isinstance(fields, dict) or fields.get("error"):
                raise ValueError("invalid or failed SGLang stream")
            choice = event

        for reason in (choice.get("finish_reason"), fields.get("finish_reason")):
            if reason is None:
                continue
            status = reason.get("type") if isinstance(reason, dict) else reason
            if status not in ("length", "stop", "max_tokens", "eos", "eos_token"):
                raise ValueError("unsuccessful generation finish")
            finished = True
        if "prompt_tokens" in fields:
            prompt = fields["prompt_tokens"]
            if type(prompt) is not int or prompt != input_len:
                raise ValueError("actual prompt token count differs from requested length")
            result["prompt_tokens"] = prompt
        output = fields.get("completion_tokens", previous)
        if type(output) is not int or not previous <= output <= output_len:
            raise ValueError("invalid or decreasing completion token count")

        # Cumulative usage exposes invisible tokens. A role hint and the final
        # usage-only event (choices=[]) are not generated-token arrivals.
        if framework == "sglang":
            arrived = output > previous
        else:
            arrived = (choice.get("text") or choice.get("token_ids")
                       or (choice.get("text") == "" and
                           (output > previous or (output_len == 1 and finished))))
        if arrived:
            result.setdefault("ttft_s", elapsed)
            result["latency_s"] = elapsed
        previous = output

        for name in ("id", "dp_rank", "cached_tokens", "spec_verify_ct",
                     "spec_num_correct_drafts", "spec_num_proposed_drafts"):
            value = fields.get(name)
            if value is None:
                continue
            if name == "id" and (type(value) not in (str, int) or value == ""):
                raise ValueError("invalid stream id")
            if name in ("id", "dp_rank") and result.get(name) not in (None, value):
                raise ValueError("stream identity changed")
            result[name] = value

    if not finished or "ttft_s" not in result or previous != output_len or "prompt_tokens" not in result:
        raise ValueError("incomplete generation or token counts")
    result["completion_tokens"] = previous
    cached = result["cached_tokens"]
    if cached is not None and (type(cached) is not int or not 0 <= cached <= input_len):
        raise ValueError("invalid cached_tokens")
    actual = result["dp_rank"]
    if actual is not None and (type(actual) is not int or actual < 0 or (rank is not None and actual != rank)):
        raise ValueError("unexpected DP rank")
    check_metadata(result, output_len)
    return result


def prepare(base, framework, model, ids, output_len, *, rank=None):
    """Construct and serialize requests before the timed batch."""
    if framework == "vllm":
        body = dict(model=model, prompt=ids, max_tokens=output_len, temperature=0,
                    ignore_eos=True, add_special_tokens=False, stream=True,
                    stream_options=dict(include_usage=True, continuous_usage_stats=True))
        req = _request(base, "/v1/completions", body)
        if rank is not None:
            req.add_header("X-data-parallel-rank", str(rank))
    elif framework == "sglang":
        body = dict(input_ids=ids, stream=True,
                    sampling_params=dict(temperature=0, max_new_tokens=output_len, ignore_eos=True))
        if rank is not None:
            body["routed_dp_rank"] = rank
        req = _request(base, "/generate", body)
    else:
        raise ValueError("unknown controlled benchmark framework")
    return req, framework, len(ids), output_len, rank


def send(prepared, timeout):
    """Time the first and last generated tokens, excluding any final accounting chunk."""
    req, framework, input_len, output_len, rank = prepared
    start = monotonic()
    with urlopen(req, timeout=timeout) as response:
        return _parse(response, framework, input_len, output_len, rank, start, timeout)


def generate(base, framework, model, ids, output_len, timeout, *, rank=None):
    return send(prepare(base, framework, model, ids, output_len, rank=rank), timeout)
