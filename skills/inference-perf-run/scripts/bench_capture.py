"""Run the installed native client with a local final-response metadata collector."""
import json
import runpy
import sys
from contextlib import contextmanager, nullcontext
from importlib.metadata import distribution
from pathlib import Path
from urllib.parse import urlsplit

FIELDS = ("id", "prompt_tokens", "completion_tokens", "cached_tokens",
          "spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")


def capture_event(event, target):
    if not isinstance(event, dict):
        return
    meta = event.get("meta_info")
    if not isinstance(meta, dict) or not meta.get("finish_reason"):
        return
    # No prompts, model text, headers or full server objects are stored here.
    target.write(json.dumps({key: meta[key] for key in FIELDS if key in meta}) + "\n")


def capture_usage(event, target):
    """OpenAI completions usage appears on the final chunk when enabled."""
    if not isinstance(event, dict) or not event.get("id") or "choices" not in event:
        return
    usage = event.get("usage")
    if not isinstance(usage, dict) or "completion_tokens" not in usage:
        return
    details = usage.get("prompt_tokens_details") or {}
    record = dict(id=event["id"], prompt_tokens=usage.get("prompt_tokens"),
                  completion_tokens=usage["completion_tokens"], cached_tokens=details.get("cached_tokens"))
    target.write(json.dumps(record) + "\n")


@contextmanager
def guard_bootstrap(path, base, expected):
    """Fail closed before sending a real-peer request on a Mooncake service."""
    from aiohttp import ClientSession
    from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST

    if not isinstance(FAKE_BOOTSTRAP_HOST, str) or not FAKE_BOOTSTRAP_HOST or expected < 1:
        raise ValueError("invalid SGLang fake peer constant or request count")
    endpoint = base.rstrip("/") + "/generate"
    counts = dict(generate_requests=0, fake_prefill_requests=0)
    original = ClientSession.post

    def checked_post(session, url, *args, **kwargs):
        if urlsplit(str(url)).path.rstrip("/").endswith("/generate"):
            counts["generate_requests"] += 1
            body = kwargs.get("json")
            if (str(url) != endpoint or counts["generate_requests"] > expected
                    or not isinstance(body, dict) or body.get("bootstrap_host") != FAKE_BOOTSTRAP_HOST
                    or type(body.get("bootstrap_room")) is not int or body["bootstrap_room"] != 0):
                raise ValueError("unverified SGLang fake peer request blocked")
            counts["fake_prefill_requests"] += 1
            kwargs["allow_redirects"] = False
        return original(session, url, *args, **kwargs)

    ClientSession.post = checked_post
    try:
        yield
    finally:
        ClientSession.post = original
        with path.open("x", encoding="utf-8") as stream:
            json.dump(counts, stream)
    if any(value != expected for value in counts.values()):
        raise ValueError("not all planned SGLang requests used a verified fake peer")


def main():
    import orjson
    module = sys.argv.pop(1)
    guarded = sys.argv[1:2] == ["--verify-fake-bootstrap"]
    if guarded:
        sys.argv.pop(1)
        if module == "vllm" or sys.argv.count("--fake-prefill") != 1:
            raise ValueError("fake bootstrap verification requires SGLang --fake-prefill")
    if module == "vllm":
        path = Path(sys.argv[sys.argv.index("--result-dir") + 1]) / "result.spec"
        record = capture_usage
    elif module in ("sglang.benchmark.serving", "sglang.bench_serving"):
        path = Path(sys.argv[sys.argv.index("--output-file") + 1]).with_suffix(".spec")
        record = capture_event
    else:
        raise ValueError("expected a native benchmark client")
    originals = {orjson: orjson.loads, json: json.loads}
    guard = nullcontext()
    if guarded:
        guard = guard_bootstrap(path.with_suffix(".bootstrap.json"), sys.argv[sys.argv.index("--base-url") + 1],
                                int(sys.argv[sys.argv.index("--num-prompts") + 1]))
    with guard, path.open("x", encoding="utf-8") as target:
        def wrap(original):
            def read_event(data, *args, **kwargs):
                event = original(data, *args, **kwargs)
                record(event, target)
                return event
            return read_event

        try:
            for codec, original in originals.items():
                codec.loads = wrap(original)
            if module == "vllm":
                sys.argv[0] = "vllm"
                entry = next(ep for ep in distribution("vllm").entry_points
                             if ep.group == "console_scripts" and ep.name == "vllm")
                raise SystemExit(entry.load()())
            else:
                runpy.run_module(module, run_name="__main__", alter_sys=True)
        finally:
            for codec, original in originals.items():
                codec.loads = original


if __name__ == "__main__":
    main()
