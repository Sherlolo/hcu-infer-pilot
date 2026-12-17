"""Convert one comparable scenario's JSONL observations into a sparse Feishu write plan."""
import argparse
import json
import math
import re
from pathlib import Path
from validate_rows import STAGES, validated, node_label

SCENE_ROW = 10
DATE_ROW = SCENE_ROW + 1
HEADER_ROW = DATE_ROW + 1
FIRST_DETAIL = HEADER_ROW + 1
LAST_TEMPLATE_DETAIL = FIRST_DETAIL + 19

FIELDS = {
    "B":"type","C":"parallel","D":"draft","E":"sending","F":"requests","G":"concurrency",
    "H":"avg_concurrency","I":"target_rps","K":"cache_hit","L":"acceptance","M":"rps",
    "N":"total_tps","O":"peak_tps","P":"input_all","Q":"input_new","R":"output_tps",
    "V":"mean_ttft","W":"median_ttft","X":"p95_ttft","Y":"p99_ttft","Z":"mean_tpot",
    "AA":"median_tpot","AB":"p95_tpot","AC":"p99_tpot","AD":"success","AE":"peer_config",
    "AF":"peer_rps","AG":"peer_total","AH":"peer_input_new","AI":"peer_output","AJ":"peer_ttft",
    "AK":"peer_tpot","AL":"note"}
CONFIG={"A1":"model","B2":"framework","B9":"hardware","E9":"sla","J9":"p_cards","L9":"d_cards"}


def label(value):
    return str(value).strip() if value is not None else ""


def workbook_metadata(rows, config):
    """Only load unambiguous values from the current result set, never from a host nickname."""
    def resolve(key):
        value=config.get(key)
        if label(value):
            return value
        return next((r[key] for r in rows if label(r.get(key))), None)
    model=label(config.get("benchmark_model")) or label(resolve("model"))
    name=label(config.get("model")) or model.replace("\\","/").rstrip("/").rsplit("/",1)[-1]
    return {"model":name or "模型待确认",
            "G":label(resolve("card_model")) or "待确认",
            "H":label(resolve("card_memory")) or "待确认",
            "I":node_label(resolve("supernode"))}


def deployment(row, config):
    draft=label(row.get("draft")) or label(config.get("draft"))
    if not draft:
        draft="已启用（算法待确认）" if row.get("spec_num_proposed_drafts",0) else "待确认"
    if draft.lower() in ("none","off","disabled","false"):
        draft="未启用"
    if row.get("acceptance_simulation"):
        draft=f"{row['acceptance_simulation']} · {draft}"
    return {"E":draft,"J":label(row.get("parallel")) or label(config.get("parallel")) or "待确认"}


def shifted(col, block):
    n=0
    for char in col:
        n=n*26+ord(char)-64
    n+=38*block
    result=""
    while n:
        n,rem=divmod(n-1,26)
        result=chr(65+rem)+result
    return result


def launch_text(rows, config, first):
    defaults = config.get("launch_commands") or config.get("launch_command")
    commands = {}
    for stage in STAGES:
        fallback = defaults.get(stage) if isinstance(defaults, dict) else defaults
        for number, row in enumerate(rows, first):
            if row["type"] != stage:
                continue
            command = row.get("launch_command") or fallback
            if not command:
                continue
            if not isinstance(command, str):
                raise ValueError("launch_command must be a string or map stage names to strings")
            commands.setdefault((stage, command), []).append(number)
    if not commands:
        return None
    if (len({cmd for stage, cmd in commands}) == 1
            and sum(map(len, commands.values())) == len(rows)):
        return next(iter(commands))[1]
    entries = []
    for (stage, command), numbers in commands.items():
        label = "、".join(map(str, numbers))
        entries.append(f"【{stage} · 明细第 {label} 行】\n{command}")
    return "\n\n".join(entries)


def scene_title(rows, config, meta):
    """Summarize a whole date block without passing off a single stage as the others."""
    date = label(config.get("date")) or "日期待确认"
    date = re.sub(r"\b(\d{4})[-/](\d{2})[-/](\d{2})\b", r"\1.\2.\3", date)
    groups = {}
    for row in rows:
        settings = deployment(row, config)
        stages = groups.setdefault((settings["J"], settings["E"]), [])
        if row["type"] not in stages:
            stages.append(row["type"])
    specs = []
    for (parallel, draft), stages in groups.items():
        prefix = "/".join(stages) + " " if len(groups) > 1 else ""
        specs.append(f"{prefix}{parallel}  {draft}")
    return "    ".join([date, *specs, meta["G"] + "  " + meta["H"]])


def plan(rows, config, block, first=FIRST_DETAIL, *, extend=False):
    if not rows or first<FIRST_DETAIL or (not extend and first+len(rows)-1>LAST_TEMPLATE_DETAIL) or block not in range(3):
        raise ValueError(f"use one existing date block with available detail rows {FIRST_DETAIL}..{LAST_TEMPLATE_DETAIL}; split larger runs")
    checked = validated(rows, config)
    valid=[r for r,issues in checked if not issues]
    meta=workbook_metadata(valid,config)
    writes={}; winners={}; excluded={}
    def put(address,value):
        if value is not None and value!="":
            if isinstance(value,float) and not math.isfinite(value):
                raise ValueError(f"non-finite at {address}")
            writes[address]=value
    for address,key in CONFIG.items():
        put(address,config.get(key))
    put("A1",meta["model"])
    put(shifted("B",block)+str(SCENE_ROW),scene_title(valid or rows, config, meta))
    put(shifted("A",block)+str(DATE_ROW),config.get("date"))
    commands=launch_text(rows,config,first)
    if config.get("incomplete_reason"):
        banner="【部分结果】"
        put("A1",banner+meta["model"])
        put(shifted("A",block)+str(DATE_ROW),banner+str(config.get("date") or ""))
        commands="\n\n".join(filter(None,[banner+str(config["incomplete_reason"]),commands]))
    put(shifted("A",block)+str(FIRST_DETAIL),commands)
    for idx,(row,issues) in enumerate(checked,first):
        kind=row["type"]
        if kind=="Prefill": skip={"output_tps","mean_tpot","median_tpot","p95_tpot","p99_tpot"}
        elif kind=="Decode": skip={"input_all","input_new","mean_ttft","median_ttft","p95_ttft","p99_ttft"}
        else: skip=set()
        for col,key in FIELDS.items():
            if key not in skip:put(shifted(col,block)+str(idx),row.get(key))
        settings=deployment(row,config)
        put(shifted("D",block)+str(idx),settings["E"])
        put(shifted("C",block)+str(idx),settings["J"])
        if row.get("input_len") is not None and row.get("output_len") is not None:
            put(shifted("J",block)+str(idx),f"{row['input_len']} / {row['output_len']}")
        if issues:
            excluded[idx] = issues
            continue
        for target,threshold in [(3,None),(6,20),(7,30),(8,50)]:
            if threshold is None:
                if kind!="Prefill":continue
                score=row.get("input_new")
            else:
                if kind!="Decode" or row.get("mean_tpot") is None or row["mean_tpot"]>=threshold:continue
                score=row.get("output_tps")
            if score is not None and (target not in winners or score>winners[target][0]):
                winners[target]=(score,idx,row)
    sources={}
    # IFB timing includes input processing and generation. Never put its figures
    # into the four standalone P/D slots used by spreadsheet consumers.
    ifb=max(((idx,row) for idx,(row,issues) in enumerate(checked,first)
             if not issues and row["type"]=="IFB"),
            key=lambda pair:(pair[1]["output_tps"],-pair[1]["concurrency"]),default=None)
    ifb_source=None
    if ifb:
        idx,row=ifb
        ifb_source=dict(detail=shifted("B",block)+str(idx),evidence=row["evidence"],
                        concurrency=row["concurrency"],method="IFB")
    # Hardware is shared. Draft and parallelism require observations of that stage.
    measured_stages={row["type"] for row in rows}
    for target in (3,6,7,8):
        stage="Prefill" if target==3 else "Decode"
        for col in "GHI":
            put(col+str(target),meta[col])
        if stage not in measured_stages:
            continue
        group=[r for r in valid if r["type"]==stage]
        for col in "EJ":
            values={deployment(r,config)[col] for r in group}
            if not values:
                value="未核验"
            else:
                value=next(iter(values)) if len(values)==1 else "待确认"
            put(col+str(target),value)
    for target,(score,idx,row) in winners.items():
        pref=target==3
        mappings={"C":writes.get(shifted("J",block)+str(idx)),"D":row.get("cache_hit" if pref else "completed"),
                  **deployment(row,config),
                  "K":row.get("mean_ttft" if pref else "mean_tpot"),"L":score,"M":row.get("rps")}
        cards=config.get("p_cards" if pref else "d_cards")
        if cards and cards>0:mappings["N"]=score/cards
        for col,value in mappings.items():put(col+str(target),value)
        sources[target]={"detail":shifted("B",block)+str(idx),"evidence":row.get("evidence"),
                         "concurrency":row["concurrency"],"method":row.get("method") or row["type"]}
    notes = config.get("search_notes") or {}
    if not isinstance(notes, dict) or any(not isinstance(v, str) for v in notes.values()):
        raise ValueError("search_notes must map stage names to text")
    seen = set()
    for idx,(row,issues) in enumerate(checked,first):
        stage = row["type"]
        parts = []
        if stage not in seen and notes.get(stage):
            parts.append(notes[stage])
        seen.add(stage)
        metadata = [str(row["note"])] if row.get("note") else []
        if row.get("evidence"):
            metadata.append(f"来源 {row['evidence']}")
        if issues:
            metadata.append("待核，不参加汇总 · " + "，".join(issues))
        selected = [str(target) for target, (_, pos, _) in winners.items() if pos == idx]
        if selected:
            metadata.append("入选总表第 " + "、".join(selected) + " 行")
        if metadata:
            parts.append(" ｜ ".join(metadata))
        put(shifted("AL",block)+str(idx), "\n".join(parts))
    fields=["A1"]+[f"{c}{r}" for r in (3,6,7,8) for c in "EGHIJ" if f"{c}{r}" in writes]
    fields.extend(f"{shifted(c,block)}{r}" for r in range(first,first+len(rows)) for c in "CD")
    pending=[addr for addr in fields if "待确认" in writes[addr] or "待核" in writes[addr]]
    return {"cells":writes,"summary_sources":sources,"ifb_source":ifb_source,
            "excluded":excluded,"metadata_pending":pending}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",type=Path);p.add_argument("config",type=Path)
    p.add_argument("--block",type=int,choices=[1,2,3],default=1)
    p.add_argument("--first",type=int,default=FIRST_DETAIL)
    args=p.parse_args()
    rows=[json.loads(s) for s in args.rows.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    config=json.loads(args.config.read_text(encoding="utf-8-sig"))
    print(json.dumps(plan(rows,config,args.block-1,args.first),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
