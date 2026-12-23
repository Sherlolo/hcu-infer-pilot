#!/usr/bin/env python3
"""One trusted launch script -> measured stages -> one verified model workbook."""
import argparse
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from bench_stage import levels, measure, prefill_options, save, url_for
import concurrency_search
from service_script import parse_script, derive_script, device_numbers, validate_card_count, validate_pd_backend

SCRIPTS=Path(__file__).resolve().parent
FILL=SCRIPTS.parents[1]/"inference-perf-fill"/"scripts"
sys.path.insert(0,str(FILL))
STAGES=("IFB","Prefill","Decode")


def nonempty_script(path):
    s=Path(path).read_text(encoding="utf-8-sig")
    if not s.strip():
        raise ValueError("empty service script")
    # Never copy credentials into the output workbook or generated command files.
    if re.search(r'(?i)(?:--(?:api[-_]key|admin[-_]api[-_]key|hf[-_]token|password|secret)(?:=|\s)|\b\w*(?:TOKEN|API_KEY|PASSWORD|SECRET|PRIVATE_KEY|CREDENTIALS?)=|https?://[^/\s]*:[^/\s]*@)',s):
        raise ValueError("remove secret assignments and flags from the script; keep authentication outside result files")
    return s


def stage_plan(a):
    base=nonempty_script(a.script)
    initial=parse_script(base)
    names=a.stages.split(",") if a.stages else [initial["role"]]
    if a.stages is None and initial["role"]=="IFB" and a.concurrency is None:
        names=["IFB","Prefill"]
        if a.decode_script or (initial["framework"]=="sglang" and not a.attach):
            names.append("Decode")
    controlled=getattr(a,"prefill_cache_hit_rate",None) is not None
    if controlled:
        if "Prefill" not in names:
            raise ValueError("--prefill-cache-hit-rate requires Prefill in --stages")
    if getattr(a, "ifb_cache_hit_rate", None) is not None and "IFB" not in names:
        raise ValueError("--ifb-cache-hit-rate requires IFB in --stages")
    if controlled and initial["framework"] == "vllm":
        if a.prefill_script or initial["role"] == "Prefill" or a.prefill_mode == "dedicated":
            raise ValueError("--prefill-cache-hit-rate on vLLM requires an ordinary first-token service")
    # An implicit default must still honor a supplied dedicated service. Never
    # silently switch an explicit online measurement to a disaggregated role.
    explicit_mode=any(arg.split("=",1)[0]=="--prefill-mode" for arg in getattr(a,"_cli",()))
    if "Prefill" in names and a.prefill_mode=="first-token" and (controlled or explicit_mode):
        if initial["role"]!="IFB" or a.prefill_script or getattr(a,"sglang_pd_backend",None):
            raise ValueError("--prefill-mode first-token requires an ordinary service script "
                             "without --prefill-script or --sglang-pd-backend")
    for supplied,kind in ((a.prefill_script,"Prefill"),(a.decode_script,"Decode")):
        if supplied and kind not in names:
            raise ValueError(f"include {kind} in --stages to use its script")
    if (not names or len(names)!=len(set(names)) or any(stage not in STAGES for stage in names)):
        raise ValueError("choose IFB,Prefill,Decode without duplicates")
    if a.input_len<1 or a.output_len<2 or min(a.ready_timeout,a.case_timeout)<1:
        raise ValueError("invalid length or timeout")
    backend=getattr(a,"sglang_pd_backend",None)
    result={}
    for stage in names:
        supplied={"Prefill":a.prefill_script,"Decode":a.decode_script}.get(stage)
        method="first-token"
        if stage=="Prefill" and (supplied or initial["role"]=="Prefill" or a.prefill_mode=="dedicated"):
            method="dedicated"
        role="IFB" if stage=="Prefill" and method=="first-token" else stage
        option=backend if role in ("Prefill","Decode") else None
        script=nonempty_script(supplied) if supplied else derive_script(base,role,option)
        info=parse_script(script)
        if info["model"]!=initial["model"] or info["framework"]!=initial["framework"] or info["role"]!=role:
            raise ValueError(f"inconsistent script for {stage}")
        validate_pd_backend(info,role,option)
        if stage=="Decode" and info["framework"]=="sglang" and option is None and info["backend"]!="fake":
            raise ValueError("isolated Decode requires an actual fake KV backend")
        if stage=="Decode" and info["framework"]=="vllm" and info["backend"]!="DecodeBenchConnector":
            raise ValueError("isolated vLLM Decode requires DecodeBenchConnector")
        if a.attach and script!=base:
            raise ValueError("--attach cannot switch, launch or stop services")
        required = info["tp"] * info.get("replicas", 1)
        if a.card_count is None:
            if info["devices"] and len(device_numbers(info["devices"])) != required:
                raise ValueError("ambiguous physical card count; specify --card-count")
            if info["pp"] != 1:
                raise ValueError("pipeline parallel launch requires --card-count")
        info["card_count"]=required if a.card_count is None else a.card_count
        validate_card_count(info,info["card_count"])
        result[stage]=dict(script=script,info=info,method=method)
    if backend is not None and all(entry["info"]["role"]=="IFB" for entry in result.values()):
        raise ValueError("--sglang-pd-backend requires dedicated SGLang Prefill or Decode")
    return result


def configured(a,plan):
    first=next(iter(plan.values()))["info"]
    model=first["model"]
    framework=first["framework"]
    try:
        ver=importlib.metadata.version(framework)
    except importlib.metadata.PackageNotFoundError:
        ver=""
    label=("SGLang" if framework=="sglang" else "vLLM")+" "+ver
    def cards(stage):
        return a.card_count or plan.get(stage,plan.get("IFB",{})).get("info",{}).get("card_count")
    weight_name=Path(model).name
    display=(a.name or "").strip() or weight_name
    if weight_name and weight_name not in display:
        display=f"{display}\n{weight_name}"
    config=dict(model=display,framework=label.strip(),benchmark_model=model,
                supernode=a.supernode,
                hardware=a.hardware or socket.gethostname(),card_model=a.card_model,card_memory=a.card_memory,
                p_cards=cards("Prefill"),d_cards=cards("Decode"),date=dt.date.today().isoformat(),
                input_len=a.input_len,output_len=a.output_len,prefill_output_len=1,waves=5,
                sla="单 D 按 Mean TPOT <20 / 30 / 50 ms 选行" if "Decode" in plan else "",
                launch_command={stage:entry["script"] for stage,entry in plan.items()})
    if getattr(a,"prefill_cache_hit_rate",None) is not None:
        config["prefill_cache_hit_rate"]=a.prefill_cache_hit_rate
    if getattr(a,"ifb_cache_hit_rate",None) is not None:
        config["ifb_cache_hit_rate"]=a.ifb_cache_hit_rate
    if getattr(a,"sglang_pd_backend",None) is not None:
        config["sglang_pd_backend"]=a.sglang_pd_backend
    return config


def in_use(info):
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1",info["port"]))==0


def selected_devices(info):
    devices=info.get("devices") or next((os.environ[k] for k in
            ("HIP_VISIBLE_DEVICES","ROCR_VISIBLE_DEVICES","CUDA_VISIBLE_DEVICES","GPU_DEVICE_ORDINAL")
            if os.environ.get(k)), "")
    count=info.get("card_count",info["tp"] * info.get("pp",1))
    validate_card_count(dict(info,devices=devices),count)
    return device_numbers(devices) if devices else list(range(count))


def record_hardware(plan, config):
    if not shutil.which("hy-smi"):
        return {}
    from hardware_info import probe
    devices=sorted({i for entry in plan.values() for i in selected_devices(entry["info"])})
    data=probe(devices)
    for key in ("card_model","card_memory"):
        if not config.get(key) and data.get(key):
            config[key]=data[key]
    if not config.get("card_memory") and data.get("cards"):
        measured={item.get("vram_total_mib") for item in data["cards"]}
        if len(measured)==1 and None not in measured:
            config["card_memory"]=f"{measured.pop()} MiB"
    if data.get("card_model") and config.get("hardware")==socket.gethostname():
        config["hardware"]=" ".join(filter(None, [socket.gethostname(),data["card_model"],data["card_memory"]]))
    return data


def sharing_limit(value):
    if not re.fullmatch(r"[0-9]+:[1-9][0-9]*",value):
        raise argparse.ArgumentTypeError("expected device:max_used_MiB")
    return tuple(map(int,value.split(":")))


def check_free(info,sharing=None):
    """Avoid a stale server or an incompletely released VRAM reservation."""
    if in_use(info):
        raise RuntimeError("port already occupied; verify service ownership before using --attach")
    if info.get("bootstrap_port") and in_use({"port":info["bootstrap_port"]}):
        raise RuntimeError("bootstrap port in use")
    if not shutil.which("hy-smi"):
        return
    ids=selected_devices(info)
    raw=subprocess.check_output(["hy-smi","--showmeminfo","vram"],text=True,timeout=20)
    used={int(n):int(v) for n,v in re.findall(r"HCU\[(\d+)\].*?Used Memory \(MiB\):\s*(\d+)",raw)}
    if any(i not in used or used[i]>(sharing or {}).get(i,64) for i in ids):
        raise RuntimeError(f"check selected cards {ids}: used MiB {used}; release only this run's reservations")
    print("Before launch",ids,{i:used[i] for i in ids},flush=True)


def group_active(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    if not Path("/proc/self/stat").exists():
        return True
    # Docker PID 1 may not reap zombies. Only live members hold ports or VRAM.
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            state, _, group, *_ = path.read_bytes().rsplit(b") ",1)[1].split()
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError, IndexError):
            return True
        if int(group) == pgid and state not in (b"Z",b"X"):
            return True
    return False


def stop_owned(proc):
    if proc is None:
        return
    # A managed SGLang launcher drains its workers on SIGTERM. Signalling the
    # scheduler simultaneously makes the supervisor report a spurious crash.
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=20)
        except (ProcessLookupError,subprocess.TimeoutExpired):
            pass
    if not group_active(proc.pid):
        return
    # A Bash wrapper may have exited without propagating the signal. Only
    # signal remaining members of the new session created by this invocation.
    try:
        os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    for _ in range(70):
        proc.poll()
        if not group_active(proc.pid):
            return
        time.sleep(1)
    if group_active(proc.pid):
        raise RuntimeError(f"service group {proc.pid} still running; do not launch another stage")


def arguments(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("script",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--stages",help="IFB,Prefill,Decode. Defaults to all derivable stages unless --concurrency is supplied.")
    prefill_options(p)
    p.add_argument("--prefill-script",type=Path)
    p.add_argument("--decode-script",type=Path)
    p.add_argument("--input-len",type=int,default=131072)
    p.add_argument("--output-len",type=int,default=1024)
    grid=p.add_mutually_exclusive_group()
    grid.add_argument("--concurrency",type=levels,help="explicit fixed list, default: "+",".join(map(str,concurrency_search.DEFAULT_LEVELS)))
    grid.add_argument("--max-concurrency",type=int,help="only keep default levels at or below this value")
    p.add_argument("--ready-timeout",type=int,default=1200)
    p.add_argument("--case-timeout",type=int,default=7200)
    p.add_argument("--name")
    p.add_argument("--hardware")
    p.add_argument("--card-count",type=int)
    p.add_argument("--card-model")
    p.add_argument("--card-memory")
    p.add_argument("--supernode",default=os.environ.get("PERF_SUPERNODE"),
                   help="confirmed supernode membership: yes/no or 是/否 (default PERF_SUPERNODE)")
    p.add_argument("--note",default="")
    p.add_argument("--attach",action="store_true",help="explicitly reuse a verified, authorized running instance")
    p.add_argument("--shared-device",type=sharing_limit,action="append",default=[],
                   help="only with explicit permission to share this HCU, device:max_used_MiB")
    p.add_argument("--legacy-sglang",action="store_true")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--plan",action="store_true",help="no launch, no requests, no file changes")
    mode.add_argument("--expect-plan",help="refuse to launch if the reviewed scripts or options changed")
    opts=p.parse_args(argv)
    if opts.prefill_mode is None:
        sg_target = (opts.prefill_cache_hit_rate is not None
                     and parse_script(nonempty_script(opts.script))["framework"] == "sglang")
        opts.prefill_mode="dedicated" if sg_target or opts.sglang_pd_backend else "first-token"
    if opts.supernode is not None:
        value=opts.supernode.strip().lower()
        if value not in ("yes","no","是","否"):
            p.error("--supernode / PERF_SUPERNODE must be yes, no, 是 or 否")
        opts.supernode="是" if value in ("yes","是") else "否"
    opts._cli=list(sys.argv[1:] if argv is None else argv)
    return opts


def plan_digest(a,plan,policy):
    """Consistency check, not an authentication mechanism. Exclude the clock and preview flags."""
    opts={k:v for k,v in vars(a).items() if k not in ("plan","expect_plan","_cli")}
    for option in ("prefill_cache_hit_rate","ifb_cache_hit_rate","sglang_pd_backend"):
        if opts.get(option) is None:
            opts.pop(option,None)
    payload=dict(options=opts,stages=list(plan.items()),policy=policy)
    encoded=json.dumps(payload,sort_keys=True,ensure_ascii=False,default=str).encode("utf8")
    return hashlib.sha256(encoded).hexdigest()[:24]

def cache_note(rows):
    """Summarize one stage using every case, including missing measurements."""
    known=[r["cache_fraction"] for r in rows if r.get("cache_fraction") is not None]
    if not known:
        return "缓存命中率未确认"
    low,high=min(known),max(known)
    if low==high:
        extent=f"{high*100:.6g}%"
    else:
        at_high="、".join(str(r["concurrency"]) for r in rows if r.get("cache_fraction")==high)
        extent=f"{low*100:.6g}% 至 {high*100:.6g}%（最高值在 C={at_high}）"
    missing=len(rows)-len(known)
    return "缓存命中率"+extent+(f"，另有 {missing} 档未确认" if missing else "")


def report_text(summary,search,rows,ifb=None):
    """Give agents a ready-to-forward summary, independent of detail truncation."""
    lines=["总表按已测档位选优，吞吐单位为 token/s。"]
    simulations = dict.fromkeys((r["stage"],r["acceptance_simulation"]) for r in rows if r.get("acceptance_simulation"))
    for stage, simulation in simulations:
        lines.append(f"- {stage} 使用{simulation}，结果不代表自然接受率。")
    if ifb:
        def shown(key):
            return f"{ifb[key]:.8g}" if ifb.get(key) is not None else "未报告"
        lines.append(f'- IFB 端到端，C={ifb["concurrency"]}，完成 {ifb["completed"]}/{ifb["requests"]}，'
                     f'平均 TTFT {shown("mean_ttft_ms")} ms，平均 TPOT {shown("mean_tpot_ms")} ms，'
                     f'新增输入 {shown("new_input_tokens_per_s")}，输出 {shown("output_tokens_per_s")}，'
                     f'请求速率 {shown("rps")} req/s，明细 {ifb["detail"]}。')
    for label,item in summary.items():
        prefill=label=="Prefill"
        title="P" if prefill else "模拟 D，平均 TPOT "+label[len("Decode"):].replace("ms"," ms")
        if item["status"]!="measured":
            status={"untested":"未测","no_passing_point":"已测档未达标"}[item["status"]]
            lines.append(f"- {title}，{status}。")
            continue
        if prefill:
            title={"first-token":"在线首 token","dedicated":"独立 P"}[item["method"]]
            latency=f'平均 TTFT {item["mean_ttft_ms"]:.8g} ms'
            metric=f'新增输入 {item["new_input_tokens_per_s"]:.8g}'
        else:
            latency=f'平均 TPOT {item["mean_tpot_ms"]:.8g} ms'
            metric=f'输出 {item["output_tokens_per_s"]:.8g}'
            if item.get("acceptance"):
                metric += f'，实测接受率 / 接受长度 {item["acceptance"]}'
        lines.append(f'- {title}，C={item["concurrency"]}，{latency}，{metric}，'
                     f'每卡 {item["tokens_per_s_per_card"]:.8g}，{item["parallel"]}，明细 {item["detail"]}。')
    for stage,trace in search.items():
        cases=[r for r in rows if r["stage"]==stage]
        note=cache_note(cases) if stage!="Decode" else "模拟单 D 不计输入缓存命中率"
        lines.append(f"- {stage} {concurrency_search.note(trace)}{note}。")
    return "\n".join(lines)


def delivery(root, excel, audit):
    """Expose only the verified measurements, with units, on the final stdout line."""
    if not audit.get("complete") or not all(c.get("raw_verified") for c in audit["cases"]):
        raise ValueError("incomplete audit, do not return a success result")
    from plan_cells import FIRST_DETAIL
    config=json.loads((root/"config.json").read_text(encoding="utf8"))
    rows=[]
    fields={"type":"stage", "method":"method", "concurrency":"concurrency",
            "requests":"requests", "completed":"completed", "input_len":"input_tokens",
            "output_len":"output_tokens", "cache_hit":"cache_fraction",
            "mean_ttft":"mean_ttft_ms", "mean_tpot":"mean_tpot_ms",
            "input_all":"input_tokens_per_s", "input_new":"new_input_tokens_per_s",
            "output_tps":"output_tokens_per_s", "total_tps":"total_tokens_per_s",
            "acceptance":"acceptance",
            "evidence":"evidence","parallel":"parallel","draft":"draft","rps":"rps",
            "acceptance_simulation":"acceptance_simulation"}
    for line in (root/"rows.jsonl").read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        rows.append({label:row[key] for key,label in fields.items() if key in row})
    summary={}
    for target,stage,threshold in (("3","Prefill",None),("6","Decode",20),("7","Decode",30),("8","Decode",50)):
        source=audit["summary_sources"].get(int(target))
        label="Prefill" if threshold is None else f"Decode<{threshold}ms"
        if source:
            selected=rows[int(source["detail"][1:])-FIRST_DETAIL]
            if selected["stage"] != stage or selected["evidence"] != source["evidence"]:
                raise ValueError("summary source mismatch")
            cards=config["p_cards" if threshold is None else "d_cards"]
            score=selected["new_input_tokens_per_s" if threshold is None else "output_tokens_per_s"]
            summary[label]=dict(status="measured",detail=source["detail"],cards=cards,
                                tokens_per_s_per_card=score/cards,**selected)
        else:
            summary[label]=dict(status="no_passing_point" if stage in audit["stages"] else "untested")
    ifb=None
    source=audit.get("ifb_source")
    if source:
        selected=rows[int(source["detail"][1:])-FIRST_DETAIL]
        if selected["stage"]!="IFB" or selected["evidence"]!=source["evidence"]:
            raise ValueError("IFB summary source mismatch")
        ifb=dict(detail=source["detail"],**selected)
    text=report_text(summary,audit["search"],rows,ifb)
    pending=audit.get("metadata_pending",[])
    if pending:
        text+="\n配置待确认，见总表或明细 "+"、".join(pending[:12])+(" 等" if len(pending)>12 else "")+"。"
    return dict(excel=str(excel),audit=str(root/"audit.json"),model=config["model"],
                metadata_pending=pending,
                stages=audit["stages"],search=audit["search"],summary=summary,ifb_summary=ifb,
                report_text=text,results=rows)


def run(a):
    plan=stage_plan(a)
    config=configured(a,plan)
    sharing=dict(a.shared_device)
    if sharing:
        used={i for stage in plan.values() for i in selected_devices(stage["info"])}
        if (len(a.shared_device)!=len(sharing) or not set(sharing)<=used or a.attach
            or (not a.plan and not shutil.which("hy-smi"))):
            raise ValueError("sharing requires explicit selected HCU IDs and hy-smi before managed launch")
        config["shared_hcu_limits_mib"]=sharing
        a.note="。".join(filter(None,[a.note,"共卡测试，HCU "+"、".join(map(str,sharing))+"，可能受到其他进程影响"]))
    if a.card_count is not None and a.card_count<1:
        raise ValueError("invalid card count")
    policy=concurrency_search.policy(a.concurrency,a.max_concurrency)
    digest=plan_digest(a,plan,policy)
    if a.expect_plan is not None and a.expect_plan!=digest:
        raise ValueError("plan mismatch: script or parameters changed; stopped before launch")
    config["search_policy"]=policy
    config["search_notes"]={}
    grid=policy["levels"]
    cases={s:{"cases":[f"{s}/c{c}" for c in grid],"concurrency":grid.copy()} for s in plan}
    manifest=dict(schema_version=2,config=config,stages=cases,complete=False,
                  plan_id=digest,matched_preview=a.expect_plan is not None)
    print("Fixed grid per stage (C,requests):",[(c,5*c) for c in grid],flush=True)
    if a.plan:
        manifest["run_command"]=shlex.join([sys.executable,"-B",str(Path(__file__).resolve()),
                    *(arg for arg in a._cli if arg!="--plan"),"--expect-plan",digest])
        requests_per_stage=5*sum(grid)
        manifest["preview"] = dict(initial_requests=[{"concurrency":c,"requests":5*c} for c in grid],
                                   adaptive=False, final_grid_known=True,
                                   requests_per_stage=requests_per_stage,
                                   total_requests=requests_per_stage*len(plan),
                                   objectives={"IFB":"output_tps", "Prefill":"input_new",
                                               "Decode":"max output_tps under each strict mean TPOT bound"})
        if "prefill_cache_hit_rate" in config:
            manifest["preview"]["prefill_method"]=plan["Prefill"]["method"]
        print(json.dumps(manifest,ensure_ascii=False,indent=2))
        return
    from collect_suite import collect
    if importlib.util.find_spec("orjson") is None:
        raise ImportError("Native benchmark client requires orjson in this environment")
    manifest["hardware_probe"]=record_hardware(plan,config)
    root=(a.out or Path("perf-"+dt.datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
    root.mkdir(parents=True,exist_ok=False,mode=0o700)
    dest=root/"manifest.json"
    save(dest,manifest)
    proc=last=log=None
    os.environ["PERF_CASE_TIMEOUT"]=str(a.case_timeout)
    try:
        for stage,entry in plan.items():
            script=entry["script"]
            info=entry["info"]
            path=root/(stage+".sh")
            path.write_text(script,encoding="utf8")
            if not a.attach and script!=last:
                if proc is not None:
                    stop_owned(proc)
                    proc=None
                    time.sleep(3)
                check_free(info,sharing)
                log=root/(stage+".server.log")
                with log.open("xb") as f:
                    proc=subprocess.Popen(["bash",str(path)],stdin=subprocess.DEVNULL,
                                          stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                (root/(stage+".pid")).write_text(str(proc.pid))
                last=script
            def checkpoint(trace):
                spec=cases[stage]
                spec["search"]=trace
                if trace["reason"]:
                    config["search_notes"][stage]=concurrency_search.note(trace)
                save(dest,manifest)
            report=measure(script,root/stage,stage,grid,a.input_len,a.output_len,
                           entry["method"],a.ready_timeout,proc,a.note,False,a.legacy_sglang,
                           server_log=log,checkpoint=checkpoint,
                           prefill_cache_hit_rate=config.get("prefill_cache_hit_rate") if stage=="Prefill" else None,
                           ifb_cache_hit_rate=config.get("ifb_cache_hit_rate") if stage=="IFB" else None,
                           sglang_pd_backend=config.get("sglang_pd_backend") if entry["info"]["role"]!="IFB" else None)
            cases[stage]["validated"]=True
            if report.get("version"):
                config["framework"]=config["framework"].split()[0]+" "+str(report["version"])
            save(dest,manifest)
    except BaseException as exc:
        manifest["failure"]=f"{stage}: {type(exc).__name__}"
        trace=cases[stage].get("search",{})
        attempted=trace.get("order",[])
        failure=dict(status="failed",complete=False,stage=stage,
                     concurrency=attempted[-1] if attempted and not trace.get("reason") else None,
                     error_type=type(exc).__name__,auto_retry=False,excel=None,folder=str(root))
        manifest["failure_info"]=failure
        save(dest,manifest)
        print("FAILED",json.dumps(failure,ensure_ascii=False),file=sys.stderr)
        raise
    finally:
        stop_owned(proc)
    manifest["complete"]=True
    save(dest,manifest)
    label=re.sub(r"[^\w.-]+","_",str((a.name or "").strip() or config["model"]))[:110] or "result"
    excel=root/(label+".xlsx")
    audit=collect(root,excel)
    print(json.dumps(delivery(root,excel,audit),ensure_ascii=False,allow_nan=False))
    return excel


if __name__=="__main__":
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    run(arguments())
