#!/usr/bin/env python3
"""Explicit prefix reuse experiment on a separately launched SGLang dedicated P."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys

import run_suite as suite
from bench_stage import allocation_info, save, url_for
from prefix_probe import compare
from service_probe import http, preflight, wait_ready


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("script", type=Path)
    p.add_argument("--prefix-reuse-pct", required=True, help="explicit target percentages, e.g. 0,50,90")
    p.add_argument("--compare-concurrency", type=int, required=True, help="same fixed concurrency in all groups")
    p.add_argument("--base-excel", type=Path, help="optional original workbook for the same model")
    p.add_argument("--out", type=Path)
    p.add_argument("--input-len", type=int, default=131072)
    p.add_argument("--ready-timeout", type=int, default=1200)
    p.add_argument("--case-timeout", type=int, default=7200)
    p.add_argument("--card-count", type=int)
    p.add_argument("--shared-device", type=suite.sharing_limit, action="append", default=[])
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--expect-plan")
    a = p.parse_args(argv)
    if not re.fullmatch(r"(?:\d{1,2},)*\d{1,2}", a.prefix_reuse_pct):
        p.error("provide a comma-separated list of integer targets from 0 through 99")
    a.targets = list(map(int, a.prefix_reuse_pct.split(",")))
    if len(set(a.targets)) != len(a.targets):
        p.error("duplicate prefix targets")
    if min(a.compare_concurrency, a.case_timeout, a.ready_timeout) < 1 or a.input_len < 100:
        p.error("invalid concurrency, timeout or input length")
    if a.base_excel:
        if a.base_excel.suffix.lower() != ".xlsx" or not a.base_excel.is_file():
            p.error("provide an existing .xlsx workbook")
        a.base_sha256 = hashlib.sha256(a.base_excel.read_bytes()).hexdigest()
    a.stages = "Prefill"
    a.prefill_mode = "dedicated"
    a.attach = False
    a.output_len = 2  # stage_plan validates the normal IFB length; P always generates one token.
    a.prefill_script = a.decode_script = None
    a.concurrency = [a.compare_concurrency]
    return a


def run(argv):
    a = options(argv)
    plan = suite.stage_plan(a)
    entry = plan["Prefill"]
    info = entry["info"]
    if info["framework"] != "sglang" or entry["method"] != "dedicated":
        raise ValueError("prefix diagnostics require dedicated SGLang Prefill")
    sharing = dict(a.shared_device)
    if sharing and (len(sharing) != len(a.shared_device)
                    or not set(sharing) <= set(suite.selected_devices(info))
                    or (not a.plan and not shutil.which("hy-smi"))):
        raise ValueError("shared devices must be verified, selected HCU IDs with hy-smi")
    digest = suite.plan_digest(a, plan, {"mode":"prefix-check-v1", "waves":5})
    model = Path(info["model"]).name
    if a.base_excel:
        from prefix_sheet import TITLE, load_workbook
        original = load_workbook(a.base_excel, read_only=True, data_only=True)
        try:
            label = original["性能总表"]["A1"].value if "性能总表" in original else None
            if (not isinstance(label, str) or label.splitlines()[0] != model
                    or TITLE in original or "测试明细" not in original):
                raise ValueError("expected original same-model workbook without a prefix comparison")
            model = label
        finally:
            original.close()
    manifest = dict(model=model, stage="Prefill", method="dedicated", plan_id=digest,
                    targets=a.targets, input_len=a.input_len, output_len=1,
                    concurrency=a.compare_concurrency, requests_per_group=5*a.compare_concurrency,
                    stages_included_in_baseline=[], shared_hcu_limits_mib=sharing,
                    launch_command=entry["script"], complete=False)
    if a.plan:
        manifest["run_command"] = shlex.join([sys.executable, "-B", str(Path(__file__).resolve()),
                                               *[s for s in argv if s != "--plan"], "--expect-plan", digest])
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    if a.expect_plan != digest:
        raise ValueError("prefix diagnostic plan mismatch, stopped before launch")
    from prefix_sheet import export_prefix_sheet
    root = (a.out or Path("prefix-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    manifest["hardware_probe"] = suite.record_hardware(plan, {})
    save(root / "manifest.json", manifest)
    path = root / "Prefill.sh"
    path.write_text(entry["script"], encoding="utf8")
    log = root / "Prefill.server.log"
    base = url_for(info)
    proc = None
    try:
        suite.check_free(info, sharing)
        with log.open("xb") as f:
            proc = subprocess.Popen(["bash", str(path)], stdin=subprocess.DEVNULL,
                                    stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        (root / "Prefill.pid").write_text(str(proc.pid))
        wait_ready(base, a.ready_timeout, proc)
        report = preflight(info, base, "Prefill", a.input_len, 1, "dedicated")
        report["effective"].update(allocation_info(log, a.input_len + 1))
        raw = http(base, "/server_info")
        settings = raw.get("server_args", raw)
        for key in ("page_size", "disable_radix_cache", "enable_cache_report"):
            if key in settings:
                report["effective"][key] = settings[key]
        save(root / "effective.json", report)
        records = compare(root, base, info["model"], report["effective"], a.targets,
                          a.compare_concurrency, a.input_len, a.case_timeout)
    finally:
        suite.stop_owned(proc)
    if records != compare(root, None, info["model"], report["effective"], a.targets,
                          a.compare_concurrency, a.input_len, a.case_timeout, replay=True):
        raise ValueError("failed to replay prefix evidence")
    dest = root / (re.sub(r"[^\w.-]+", "_", model)[:110] + ".xlsx")
    if a.base_excel and hashlib.sha256(a.base_excel.read_bytes()).hexdigest() != a.base_sha256:
        raise ValueError("the reference workbook changed after the preview")
    export_prefix_sheet(a.base_excel, dest, model, records)
    result = dict(model=model, complete=True, raw_verified=True, records=records, excel=str(dest),
                  purpose="独立单 P 前缀复用对照，预热不计入，不参与吞吐寻优",
                  method="Non-streaming /generate with one output token, measured wall latency")
    save(root / "audit.json", result)
    manifest["complete"] = True
    save(root / "manifest.json", manifest)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    run(sys.argv[1:])
