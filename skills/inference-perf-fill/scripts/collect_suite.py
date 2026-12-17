"""Collect the cases named in one benchmark manifest and export an audited workbook."""

import argparse
import json
from pathlib import Path, PureWindowsPath
import tempfile

from export_excel import export
from validate_rows import STAGES, case_settings, inspect_row, positive_int
from verify_native import verify_native, native_tools


def local_path(root, relative):
    """Manifest paths are portable. Reject absolute paths, traversal and escaped links."""
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("missing case directory")
    name = PureWindowsPath(relative)
    if name.anchor or ".." in name.parts or not name.parts:
        raise ValueError(f"expected relative case directory: {relative}")
    path = root.joinpath(*name.parts).resolve()
    if path == root or root not in path.parents:
        raise ValueError(f"case is outside suite: {relative}")
    return path


def read_case(root, folder, stage, concurrency, settings, entry, *, native_config=None):
    path = folder / "rows.jsonl"
    if path.is_symlink() or not path.is_file():
        raise ValueError("缺少 rows.jsonl")
    lines = [s for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    if len(lines) != 1:
        raise ValueError("rows.jsonl 必须仅包含一条记录")
    row = json.loads(lines[0])
    if not isinstance(row, dict) or row.get("type") != stage:
        raise ValueError("测试阶段与清单不符")
    if not positive_int(row.get("concurrency")) or row["concurrency"] != concurrency:
        raise ValueError("并发上限与清单不符")
    evidence = row.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("缺原始结果路径")
    # A copied suite can retain an absolute path from another host. Only trust
    # the raw file in this case directory, never an arbitrary external location.
    entry["original_evidence"] = evidence
    raw = folder / PureWindowsPath(evidence).name
    if (raw.name.lower() in {"rows.jsonl", "case.json", "manifest.json", "config.json", "audit.json"}
            or raw.is_symlink() or not raw.is_file() or not raw.stat().st_size):
        raise ValueError(f"缺少该档原始结果或文件为空 {raw.name}")
    if native_config is not None:
        verify_native(folder, row, native_config, settings)
        entry["raw_verified"] = True
    row["evidence"] = entry["evidence"] = raw.relative_to(root).as_posix()
    entry["issues"] = inspect_row(row, settings)
    return row


def read_suite(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("config"), dict):
        raise ValueError("manifest.json requires config")
    config = manifest["config"].copy()
    schema = manifest.get("schema_version", 1)
    if type(schema) is not int or schema not in (1, 2):
        raise ValueError("unsupported manifest schema_version")
    settings = case_settings(config)
    stages = manifest.get("stages")
    if not isinstance(stages, dict) or not stages:
        raise ValueError("manifest.json requires nonempty stages")
    problems, records, rows, status = [], [], [], {}
    policy = config.get("search_policy")
    traces = {}
    if policy is not None:
        if schema != 2:
            raise ValueError("search requires native schema 2")
        _, stage_tools, _ = native_tools()
        search = stage_tools.concurrency_search
        search.validate_policy(policy)
        commands = config.get("launch_command")
        if not isinstance(commands, dict) or set(commands) != set(stages):
            raise ValueError("search stages do not match launch plan")
        if not isinstance(config.get("search_notes"), dict):
            raise ValueError("missing search notes")
    elif "search_notes" in config or any(isinstance(s,dict) and "search" in s for s in stages.values()):
        raise ValueError("missing concurrency policy")
    seen = set()
    if manifest.get("complete") is not True:
        problems.append("清单未确认全部完成")
    for stage, spec in stages.items():
        if stage not in STAGES or not isinstance(spec, dict):
            raise ValueError(f"unknown or invalid stage: {stage}")
        cases, levels = spec.get("cases", []), spec.get("concurrency")
        if (not isinstance(cases, list) or not isinstance(levels, list) or not levels
                or not all(positive_int(c) for c in levels) or len(set(levels)) != len(levels)
                or len(cases) > len(levels)):
            raise ValueError(f"{stage}: expected unique concurrency levels and matching cases")
        group = []
        valid = 0
        for index, c in enumerate(levels):
            relative = cases[index] if index < len(cases) else None
            entry = dict(stage=stage, concurrency=c, case=relative)
            if schema == 2:
                entry["raw_verified"] = False
            records.append(entry)
            try:
                folder = local_path(root, relative)
                if folder in seen:
                    raise ValueError("清单重复使用同一结果目录")
                seen.add(folder)
                row = read_case(root, folder, stage, c, settings, entry,
                                native_config=config if schema == 2 else None)
                group.append(row)
                if not entry["issues"]:
                    valid += 1
            except (ValueError, OSError, TypeError, KeyError, AttributeError, OverflowError) as exc:
                entry["issues"] = [str(exc)]
            if entry["issues"]:
                problems.append(f"{stage} C={c} " + "，".join(entry["issues"]))
        complete = valid == len(levels)
        if complete and policy is not None:
            try:
                trace = search.replay(stage, policy, spec, group)
                if config["search_notes"].get(stage) != search.note(trace):
                    raise ValueError("search note does not match the verified observations")
                traces[stage] = trace
            except (TypeError, KeyError, ValueError) as exc:
                problems.append(f"{stage} {exc}")
                complete = False
        status[stage] = dict(planned=len(levels), collected=len(group), valid=valid, complete=complete)
        # Preserve schema-2 raw draft verification, including archives written
        # before the simulated-acceptance label was added.
        if schema == 2 and group:
            commands = config.get("launch_command")
            script = commands[stage] if isinstance(commands,dict) else commands
            if "SGLANG_SIMULATE_ACC_LEN" in script:
                simulation = native_tools()[2].parse_script(script).get("acceptance_simulation")
                if simulation:
                    for row in group:
                        row["acceptance_simulation"] = simulation
        if not complete:
            for row in group:
                row["eligible"] = False
                row["note"] = " ｜ ".join(filter(None, [row.get("note"), f"{stage} 档位不完整，仅列明细"]))
        rows.extend(group)
    audit = dict(schema_version=schema, complete=not problems, manifest_complete=manifest.get("complete") is True,
                 stages=status, cases=records, problems=problems, collected=len(rows))
    if policy is not None:
        audit["search"] = traces
        config["search_notes"] = {s: search.note(t) for s,t in traces.items()}
    return rows, config, audit


def collect(root, output, *, partial=False):
    root, output = Path(root).resolve(), Path(output)
    if output.suffix.lower() != ".xlsx":
        raise ValueError("output must be an .xlsx file")
    targets = [root / name for name in ("rows.jsonl", "config.json", "audit.json")] + [output]
    for target in targets:
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"拒绝覆盖已有文件 {target}")
    rows, config, audit = read_suite(root)
    if not audit["complete"]:
        message = "。".join(audit["problems"])
        if not partial:
            raise ValueError(f"测试不完整。{message}。仅查看现有结果时可用 --partial")
        if not rows:
            raise ValueError(f"没有可追溯的实测明细。{message}")
        config["incomplete_reason"] = message[:1500] + "。详见 audit.json，仅完整阶段参与汇总。"
    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / "result.xlsx"
        plan = export(rows, config, staged)
        audit.update(summary_sources=plan["summary_sources"], ifb_source=plan["ifb_source"], excluded=plan["excluded"],
                     metadata_pending=plan["metadata_pending"])
        if "IFB" in audit.get("search",{}):
            selected=(audit["ifb_source"] or {}).get("concurrency")
            if selected!=audit["search"]["IFB"]["winners"]["output_tps"]:
                raise ValueError("IFB summary does not match search winner")
        for target, stage, key in ((3,"Prefill","input_new"),(6,"Decode","20"),
                                   (7,"Decode","30"),(8,"Decode","50")):
            if stage in audit.get("search",{}):
                c = audit["search"][stage]["winners"][key]
                if audit["summary_sources"].get(target,{}).get("concurrency") != c:
                    raise ValueError(f"summary row {target} does not match search winner")
        payloads = [
            "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode(),
            (json.dumps(config, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode(),
            (json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode(),
            staged.read_bytes(),
        ]
    output.parent.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for target, data in zip(targets, payloads):
            with target.open("xb") as stream:
                created.append(target)
                stream.write(data)
    except OSError:
        for target in created:
            target.unlink(missing_ok=True)
        raise
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="suite directory containing manifest.json")
    parser.add_argument("output", type=Path, help="new workbook path")
    parser.add_argument("--partial", action="store_true", help="mark an incomplete suite and summarize complete stages only")
    args = parser.parse_args()
    try:
        audit = collect(args.root, args.output, partial=args.partial)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(args.output), "complete": audit["complete"],
                      "metadata_pending":audit["metadata_pending"],"ifb_source":audit["ifb_source"],
                      "stages": audit["stages"], "audit": str(args.root / "audit.json")},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
