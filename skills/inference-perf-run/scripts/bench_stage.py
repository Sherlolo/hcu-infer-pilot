"""Measure one verified endpoint. Called by run_suite, also usable for diagnosis."""
import argparse
import json
import os
import re
import secrets
from pathlib import Path
from service_script import parse_script, validate_pd_backend
from service_probe import wait_ready, preflight, annotate, valid_probe, draft_label
from parallel_strategy import format_parallel
import native_bench
import concurrency_search


def save(path, data):
    path=Path(path)
    tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf8")
    tmp.replace(path)


def url_for(info):
    host=info['host']
    if host in ('0.0.0.0','::','localhost','[::]'):
        host='127.0.0.1'
    if ':' in host and not host.startswith('['):
        host='['+host+']'
    return f"http://{host}:{info['port']}"


def levels(value):
    result=[int(v) for v in value.split(",")]
    if min(result)<1 or result!=sorted(set(result)):
        raise ValueError("concurrency must be positive and strictly increasing")
    return result


def cache_hit_rate(value):
    rate=float(value)
    if 1 < rate < 100:
        rate /= 100
    if not 0 <= rate < 1:
        raise argparse.ArgumentTypeError("use a fraction in [0, 1) or a percentage in (1, 100)")
    return rate


def prefill_options(parser):
    parser.add_argument("--prefill-mode",choices=["first-token","dedicated"],
                        help="first-token uses a regular service for one output token. "
                             "SGLang controlled Prefill defaults to a dedicated P.")
    parser.add_argument("--sglang-pd-backend",choices=["mooncake"],
                        help="use Mooncake for dedicated SGLang P/D with a verified fake peer on every request")
    parser.add_argument("--prefill-cache-hit-rate",type=cache_hit_rate,
                        help="Prefill-only cache target (e.g. 0, 0.90 or 90)")
    parser.add_argument("--ifb-cache-hit-rate", type=cache_hit_rate,
                        help="IFB-only cache target (e.g. 0, 0.90 or 90)")


def allocation_info(path, required=0):
    if not path:
        return {}
    values=set()
    sizes=set()
    caps=[]
    converted=False
    deepep_int8=False
    with Path(path).open(encoding="utf-8",errors="replace") as log:
        for line in log:
            if "CT W4A8 -> W4A16 route: dropped input_activations" in line:
                converted=True
            if "HCU W4A8 reference DeepEP enabled: normal=INT8, low_latency=INT8" in line:
                deepep_int8=True
            m=re.search(r"KV Cache is allocated\.\s*dtype:\s*(?:torch\.)?(\w+)(?:,\s*#tokens:\s*(\d+))?",line)
            if m:
                values.add(m[1])
                if m[2]:
                    sizes.add(int(m[2]))
            # Some versions still report the operator's larger requested pool
            # in server_info. Capture the allocator's explicit clamp per rank.
            m=re.search(r"max_total_tokens=\d+ is larger than the profiled value (\d+)",line)
            if m:
                caps.append(int(m[1]))
    data={}
    if converted:
        data["moe_activation_override"]="通用适配器报告 W4A8 → W4A16 配置改写，不能单独确定运行精度"
    if deepep_int8:
        data["moe_runtime"]="HCU 插件报告已启用 W4A8 DeepEP，常规和低延迟均为 INT8 激活"
    if len(values)==1:
        data["kv_allocation_dtype"]=values.pop()
    if sizes:
        data["kv_pool_sizes"]=sorted(sizes)
    if caps:
        data["profiled_max_total_tokens"]=min(caps)
        if min(caps)<required:
            raise ValueError(f"actual profiled KV capacity {min(caps)} below requested {required} tokens")
    return data


def allocation_dtype(path):
    return allocation_info(path).get("kv_allocation_dtype")


def measure(script, folder, kind, concurrency, isl, osl, method=None,
            ready=1200, process=None, note="", flush=False, legacy=False,server_log=None,
            maximum=None, checkpoint=None, prefill_cache_hit_rate=None, sglang_pd_backend=None, ifb_cache_hit_rate=None):
    policy=concurrency_search.policy(concurrency,maximum)
    info=parse_script(script)
    if prefill_cache_hit_rate is not None and kind != "Prefill":
        raise ValueError("--prefill-cache-hit-rate requires Prefill")
    if ifb_cache_hit_rate is not None and kind != "IFB":
        raise ValueError("--ifb-cache-hit-rate requires IFB")
    target = ifb_cache_hit_rate if kind == "IFB" else prefill_cache_hit_rate
    controlled = target is not None
    sg_prefill = kind == "Prefill" and info["framework"] == "sglang"
    if method is None:
        method = "dedicated" if sg_prefill and (controlled or sglang_pd_backend) else "first-token"
    if controlled:
        if not sg_prefill and method != "first-token":
            raise ValueError("controlled vLLM Prefill and IFB require a regular service")
        if flush or not 0 <= target < 1:
            raise ValueError("controlled cache trials require a target in [0, 1) without flushing")
    base=url_for(info)
    if kind=="Prefill":
        osl=1
    expect="IFB" if kind=="Prefill" and method=="first-token" else kind
    if info["role"]!=expect:
        raise ValueError(f"expected {expect} service, got {info['role']}")
    validate_pd_backend(info,expect,sglang_pd_backend)
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    print(f"Waiting for {kind} at {base} ...",flush=True)
    wait_ready(base,ready,process)
    allocated=allocation_info(server_log, isl+osl)
    extra={"sglang_pd_backend":sglang_pd_backend} if sglang_pd_backend else {}
    report=preflight(info,base,kind,isl,osl,method,**extra)
    report["effective"].update(allocated)
    save(folder/"effective.json",report)
    print("Preflight OK",report,flush=True)
    if controlled:
        timeout=int(os.environ.get("PERF_CASE_TIMEOUT","7200"))
        if sg_prefill:
            from controlled_prefill import run_grid
            run_grid(folder,info,report,base,isl,policy,target,timeout,note,checkpoint,
                     pd_backend=sglang_pd_backend)
        else:
            import cache_grid
            cache_grid.run_grid(folder,info,report,base,kind,isl,osl,policy,target,timeout,note,checkpoint)
        return report

    def run(c,smoke=False):
        case=folder/("smoke" if smoke else f"c{c}")
        il=128 if smoke else isl
        ol=8 if smoke and osl!=1 else osl
        argv=["--framework",info["framework"],"--kind",kind,"--model",info["model"],"--url",base,
              "--concurrency",str(c),"--out",str(case.resolve()),"--input-len",str(il),"--output-len",str(ol),"--execute"]
        if smoke:
            argv+=["--smoke"]
        elif kind != "Decode":
            # Keep native clients for untargeted runs, without replaying an old prompt.
            argv+=["--seed", str(secrets.randbits(32))]
        if kind=="Prefill":
            argv+=["--prefill-mode",method]
        if sglang_pd_backend:
            argv+=["--sglang-pd-backend",sglang_pd_backend]
        if flush:
            argv+=["--allow-flush-cache"]
        if legacy:
            argv+=["--legacy-sglang"]
        if note:
            argv+=["--stage-evidence",note]
        native_bench.main(argv)
        path=case/"rows.jsonl"
        row=json.loads(path.read_text(encoding="utf8"))
        if row["completed"]!=(1 if smoke else 5*c) or row["success"]!=1 or row["eligible"]==smoke:
            raise ValueError("stage result not valid for planned workload")
        save(path,annotate(row,info,report))
        return row
    run(1,True)
    def progress(trace):
        save(folder/"search.json",trace)
        if checkpoint:
            checkpoint(trace)
        if trace["reason"]:
            print(kind,concurrency_search.note(trace),flush=True)
        else:
            c=trace["order"][-1]
            print(kind,trace["actions"][-1],f"C={c} requests={5*c}",flush=True)
    concurrency_search.search(kind,policy,run,progress)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("script",type=Path)
    p.add_argument("folder",type=Path)
    p.add_argument("--stage",choices=["IFB","Prefill","Decode"],required=True)
    grid=p.add_mutually_exclusive_group()
    grid.add_argument("--concurrency",type=levels,help="explicit fixed list, default: "+",".join(map(str,concurrency_search.DEFAULT_LEVELS)))
    grid.add_argument("--max-concurrency",type=int,help="only keep default levels at or below this value")
    p.add_argument("--input-len",type=int,default=131072)
    p.add_argument("--output-len",type=int,default=1024)
    prefill_options(p)
    p.add_argument("--note",default="")
    p.add_argument("--allow-flush-cache",action="store_true")
    a=p.parse_args()
    measure(a.script.read_text(encoding="utf-8-sig"),a.folder,a.stage,a.concurrency,a.input_len,a.output_len,
            a.prefill_mode,note=a.note,flush=a.allow_flush_cache,maximum=a.max_concurrency,
            prefill_cache_hit_rate=a.prefill_cache_hit_rate,sglang_pd_backend=a.sglang_pd_backend,
            ifb_cache_hit_rate=a.ifb_cache_hit_rate)


if __name__=="__main__":
    main()
