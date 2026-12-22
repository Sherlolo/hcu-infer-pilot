"""Create a standalone result workbook for one comparable scenario and test date."""
import argparse
from copy import copy
import json
import math
import re
import unicodedata
from io import BytesIO
from zipfile import ZipFile
from pathlib import Path
import sys
from importlib.util import find_spec

# Offline inference images commonly omit Excel libraries. Use the licensed
# pure-Python bundle without installing anything into the service environment.
if find_spec("openpyxl") is None or find_spec("et_xmlfile") is None:
    bundle = Path(__file__).resolve().parents[1] / "assets/excel-deps.zip"
    if not bundle.is_file():
        raise ImportError("Restore assets/excel-deps.zip or install openpyxl 3.1.5 and et_xmlfile 2.0.0")
    sys.path.insert(0, str(bundle))
from openpyxl import load_workbook
from openpyxl.styles import PatternFill
from openpyxl.formula.translate import Translator
from openpyxl.utils.cell import coordinate_from_string
from openpyxl.worksheet.hyperlink import Hyperlink
from plan_cells import (plan, workbook_metadata, FIRST_DETAIL, LAST_TEMPLATE_DETAIL,
                        HEADER_ROW, DATE_ROW, SCENE_ROW)


def write_value(sheet, address, value):
    if isinstance(value,str) and len(value)>32767:
        raise ValueError(f"{address} exceeds Excel's cell text limit")
    cell=sheet[address]
    cell.value=value
    if isinstance(value,str):
        cell.data_type="s"


def extend_detail(sheet, last):
    """Grow the first date block without disturbing the other two date blocks."""
    if last <= LAST_TEMPLATE_DETAIL:
        return
    sheet.unmerge_cells(f"A{FIRST_DETAIL}:A{LAST_TEMPLATE_DETAIL}")
    sheet.merge_cells(f"A{FIRST_DETAIL}:A{last}")
    for number in range(LAST_TEMPLATE_DETAIL + 1, last + 1):
        template = LAST_TEMPLATE_DETAIL - (LAST_TEMPLATE_DETAIL - number) % 2
        for col in range(2, 39):
            source = sheet.cell(template, col)
            target = sheet.cell(number, col)
            target._style = copy(source._style)
            if source.data_type == "f":
                target.value = Translator(source.value, origin=source.coordinate).translate_formula(target.coordinate)
        sheet.row_dimensions[number].height = sheet.row_dimensions[template].height
    for validation in sheet.data_validations.dataValidation:
        for col in ("B", "E"):
            if col + str(LAST_TEMPLATE_DETAIL) in validation:
                validation.add(f"{col}{LAST_TEMPLATE_DETAIL + 1}:{col}{last}")


def wrapped_height(text, width):
    # Excel does not auto-fit rows reliably for merged cells or CJK text.
    chars = max(1, int(width * 0.81))
    lines = 0
    for line in str(text or "").split("\n"):
        size = sum(2 if unicodedata.east_asian_width(ch) in "WFA" else 1 for ch in line)
        lines += max(1, math.ceil(size / chars))
    return min(408, lines * 16 + 6)


def wrap(cell, horizontal="center"):
    alignment = copy(cell.alignment)
    alignment.horizontal = horizontal
    alignment.vertical = "center"
    alignment.wrap_text = True
    cell.alignment = alignment


IFB_HEADERS=("输入 / 输出\n(token)", "缓存命中率", "MTP / DSPARK", "请求速率\n(req/s)",
             "卡型","显存 / 卡","超节点\n（是/否）","并行策略\nAttention + MoE",
             "平均 TTFT\n(ms)","新增输入吞吐\n(tok/s)","平均 TPOT\n(ms)","输出吞吐\n(tok/s)")


def ifb_layout(rows, config):
    # Preserve fixed P/D addresses and all detail row numbers for the Feishu importer.
    if all(r["type"]=="IFB" for r in rows):
        return (1,2,4,5)
    top=max(14,11+len(config.get("search_notes") or {}))
    return top,top+1,top+2,top+3


def format_ifb(summary,detail,proposal,rows,config):
    source=proposal.get("ifb_source")
    if not source:
        return
    top,header,data,foot=ifb_layout(rows,config)
    only=top==1
    n=coordinate_from_string(source["detail"])[1]
    row=rows[n-FIRST_DETAIL]
    count=sum(r["type"]=="IFB" and i not in proposal["excluded"] for i,r in enumerate(rows, FIRST_DETAIL))
    cells=proposal["cells"]
    values=(cells[f"J{n}"],row.get("cache_hit"),cells[f"D{n}"],row.get("rps"),
            cells["G3"],cells["H3"],cells["I3"],cells[f"C{n}"],
            row["mean_ttft"],row.get("input_new"),row.get("mean_tpot"),row["output_tps"])
    caption=f'并发 {row["concurrency"]}，完成 {row["completed"]}/{row["requests"]}，查看明细第 {n} 行'
    scope="仅测一档，不能判断峰值" if count==1 else f"取 {count} 个有效档位中输出吞吐最高的一档"
    note="未单独测试 P、D" if only else "IFB 不参与独立 P、D 选档"
    if only and not detail["E9"].value:
        write_value(detail,"D9","测试范围")
        write_value(detail,"E9","IFB 端到端，P 和 D 共用同一组卡")
        wrap(detail["E9"])
    for sheet in ((summary,detail) if only else (summary,)):
        if only:
            for area in list(sheet.merged_cells.ranges):
                if area.min_row==1 and area.min_col>=3 and area.max_col<=20:
                    sheet.unmerge_cells(str(area))
            for r in (3,6,7,8):
                sheet.row_dimensions[r].hidden=True
            # Remove the template's unused competitor headings in this view only.
            for r in (1,2,4,5):
                for col in "OPQRST":
                    sheet[f"{col}{r}"].value=None
                    sheet[f"{col}{r}"]._style=None
        for col in "KLMN":
            sheet.column_dimensions[col].width=max(18,sheet.column_dimensions[col].width)
        def put(addr,value,bg,fg,bold=False):
            cell=sheet[addr]
            font=copy(sheet["B1"].font)
            font.color="FF"+fg
            font.bold=bold
            font.sz=10
            cell.font=font
            cell.fill=PatternFill("solid",fgColor="FF"+bg)
            cell.number_format="General"
            write_value(sheet,addr,value)
            wrap(cell)
            return cell
        groups=(("C","F","IFB 端到端实测",caption,"244A74"),
                ("G","J","部署配置",scope,"365B83"),
                ("K","N","整轮时延与吞吐",note,"146A64"))
        for left,right,title,description,bg in groups:
            for r in (top,foot):
                sheet.merge_cells(f"{left}{r}:{right}{r}")
            put(f"{left}{top}",title,bg,"FFFFFF",True)
            cell=put(f"{left}{foot}",description,"EAF2F8","105495" if left=="C" else "294D6B",left=="C")
            if left=="C":
                cell.hyperlink=Hyperlink(ref=cell.coordinate,location=f"'测试明细'!B{n}",tooltip=caption)
                font=copy(cell.font)
                font.underline="single"
                cell.font=font
        formats={"D":"0.00%","F":"0.000000","K":"#,##0.000","L":"#,##0.000","M":"#,##0.000","N":"#,##0.000"}
        for col,title,value in zip("CDEFGHIJKLMN",IFB_HEADERS,values):
            perf=col in "KLMN"
            put(f"{col}{header}",title,"D4F1EB" if perf else "DBEAF9","173B55",True)
            cell=put(f"{col}{data}",value if value is not None else "未报告",
                     "EEFAF7" if perf else "F4F8FC","0C554E" if perf else "173B55",perf)
            cell.number_format=formats.get(col,"General")
        for r,h in ((top,27),(header,41),(data,max(44,wrapped_height(values[2],22),
                wrapped_height(values[7],23),wrapped_height(values[4],16))),(foot,31)):
            sheet.row_dimensions[r].height=h


def format_results(summary, detail, proposal, rows, config):
    """Show the chosen concurrency and actual source row alongside each threshold."""
    last = FIRST_DETAIL + len(rows) - 1
    # Allow long weight names to keep their quantization suffix on the same line.
    longest=max(map(len,str(summary["A1"].value).splitlines()),default=0)
    summary.column_dimensions["A"].width=max(summary.column_dimensions["A"].width,min(64,longest*1.26))
    widths = {"C": 23, "D": 20, "E": 22, "F": 31, "G": 16, "H": 16, "I": 18, "J": 23, "K": 16, "L": 20}
    for sheet in (summary, detail):
        sheet.sheet_view.zoomScale = 80
        for key, width in widths.items():
            sheet.column_dimensions[key].width = width
        for addr in ("A1", "B2", "I2", "I5"):
            wrap(sheet[addr])
        for r in (2, 5):
            sheet.row_dimensions[r].height = 42
            write_value(sheet, f"E{r}", "MTP / DSPARK")
            write_value(sheet, f"I{r}", "超节点\n（是/否）")
            write_value(sheet, f"F{r}", "测试方案 / 入选档位")
            wrap(sheet[f"F{r}"])
            write_value(sheet, f"J{r}", "并行策略\nAttention + MoE")
            wrap(sheet[f"J{r}"])
    scene = detail[f"B{SCENE_ROW}"]
    wrap(scene, "left")
    detail.row_dimensions[SCENE_ROW].height = max(23, wrapped_height(scene.value, 168))
    wrap(detail[f"A{DATE_ROW}"])
    write_value(detail, f"C{HEADER_ROW}", "并行策略\nAttention + MoE")
    wrap(detail[f"C{HEADER_ROW}"])
    detail.row_dimensions[HEADER_ROW].height = 44
    detail.freeze_panes = None
    detail.print_title_rows = f"{SCENE_ROW}:{HEADER_ROW}"
    detail.column_dimensions["AL"].width = 84
    detail.row_dimensions[9].height = max(45, wrapped_height(detail["B9"].value, 36))
    for n in range(FIRST_DETAIL, last + 1):
        wrap(detail[f"D{n}"])
        cell = detail[f"AL{n}"]
        wrap(cell, "left")
        detail.row_dimensions[n].height = max(36, wrapped_height(cell.value, 84),
                                             wrapped_height(detail[f"C{n}"].value, 23),
                                             wrapped_height(detail[f"D{n}"].value, 18))

    for target in (3, 6, 7, 8):
        kind = "Prefill" if target == 3 else "Decode"
        source = proposal["summary_sources"].get(target)
        label = detail[f"F{target}"].value
        indexes = [i for i, row in enumerate(rows, FIRST_DETAIL) if row["type"] == kind]
        if source:
            n = coordinate_from_string(source["detail"])[1]
            method = {"dedicated": "独立 P", "first-token": "在线首 token",
                      "fake-decode": "模拟 D"}.get(source["method"], "")
            status = f"C={source['concurrency']} · 明细第 {n} 行"
            if method:
                label += " · " + method
        elif not indexes:
            status = None
        elif all(i in proposal["excluded"] for i in indexes):
            status = "无可核验档位"
        else:
            status = "已测档未达标"
        text = f"{label}\n{status}" if status else label
        for sheet in (summary, detail):
            cell = sheet[f"F{target}"]
            for col in "EGHIJ":
                wrap(sheet[f"{col}{target}"])
            write_value(sheet, cell.coordinate, text)
            wrap(cell)
            if source:
                cell.hyperlink = Hyperlink(ref=cell.coordinate, location=f"'测试明细'!B{n}",
                                           tooltip=f"转到测试明细第 {n} 行")
            sheet.row_dimensions[target].height = max(42, wrapped_height(text, 31),
                                                      *(wrapped_height(sheet[f"{k}{target}"].value,widths[k]) for k in "EGHI"),
                                                      wrapped_height(sheet[f"J{target}"].value, 23))
            for col in ("L", "N"):
                sheet[f"{col}{target}"].number_format = "#,##0.000"
            sheet[f"K{target}"].number_format = "#,##0.000######"
            sheet[f"M{target}"].number_format = "0.000000"

    # Keep the stopping conditions visible on the summary even when no D threshold passed.
    for n, (stage, note) in enumerate((config.get("search_notes") or {}).items(), 10):
        if not note:
            continue
        summary.merge_cells(f"B{n}:N{n}")
        for col, value, template in (("A", stage, "C2"), ("B", note, "F3")):
            cell = summary[f"{col}{n}"]
            cell._style = copy(summary[template]._style)
            write_value(summary, cell.coordinate, value)
            wrap(cell, "left" if col == "B" else "center")
        summary.row_dimensions[n].height = max(27, wrapped_height(note, 202))
    format_ifb(summary,detail,proposal,rows,config)


def verify_results(book, rows, config, proposal, cached):
    """Check both summary areas against the actual winning detail rows after serialization."""
    detail = book["测试明细"]
    def require(sheet, address, expected):
        actual = sheet[address].value
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            ok = math.isclose(expected, actual, rel_tol=1e-12)
        else:
            ok = actual == expected
        if not ok:
            raise ValueError(f"workbook verification failed at {sheet.title}!{address}")

    meta=workbook_metadata([r for n,r in enumerate(rows, FIRST_DETAIL) if n not in proposal["excluded"]], config)
    if detail.freeze_panes is not None:
        raise ValueError("unexpected frozen panes in 测试明细")
    for sheet in book:
        require(sheet,"A1",("【部分结果】" if config.get("incomplete_reason") else "")+meta["model"])
    require(detail, f"C{HEADER_ROW}", "并行策略\nAttention + MoE")
    for address, expected in proposal["cells"].items():
        require(detail, address, expected)
        if address in ("A1", "B2"):
            require(book["性能总表"], address, expected)
    for number in range(FIRST_DETAIL, FIRST_DETAIL + len(rows)):
        for col in "STU":
            addr = f"{col}{number}"
            require(detail, addr, cached.get(addr))
    valid_ifb=[i for i,row in enumerate(rows, FIRST_DETAIL) if row["type"]=="IFB" and i not in proposal["excluded"]]
    source=proposal.get("ifb_source")
    if bool(valid_ifb)!=bool(source):
        raise ValueError("missing or unexpected IFB source")
    if valid_ifb:
        n=min(valid_ifb,key=lambda i:(-rows[i-FIRST_DETAIL]["output_tps"],rows[i-FIRST_DETAIL]["concurrency"]))
        row=rows[n-FIRST_DETAIL]
        if source!={"detail":f"B{n}","concurrency":row["concurrency"],"evidence":row["evidence"],"method":"IFB"}:
            raise ValueError("wrong IFB winner")
        top,header,data,foot=ifb_layout(rows,config)
        for sheet in (book.worksheets if top==1 else [book["性能总表"]]):
            require(sheet,f"C{top}","IFB 端到端实测")
            for col,title in zip("CDEFGHIJKLMN",IFB_HEADERS):
                require(sheet,f"{col}{header}",title)
            for dest,origin in {"C":"J","D":"K","E":"D","F":"M","J":"C","K":"V","L":"Q","M":"Z","N":"R"}.items():
                value=detail[f"{origin}{n}"].value
                require(sheet,f"{dest}{data}",value if value is not None else "未报告")
            for col in "GHI":
                require(sheet,f"{col}{data}",meta[col])
            link=sheet[f"C{foot}"].hyperlink
            if not link or link.location!=f"'测试明细'!B{n}":
                raise ValueError("wrong IFB source link")
            if top==1 and not all(sheet.row_dimensions[i].hidden for i in (3,6,7,8)):
                raise ValueError("unexpected visible untested P/D rows")
    for n, (stage, note) in enumerate((config.get("search_notes") or {}).items(), 10):
        if note:
            require(book["性能总表"], f"A{n}", stage)
            require(book["性能总表"], f"B{n}", note)

    for target, limit in ((3, None), (6, 20), (7, 30), (8, 50)):
        p = limit is None
        kind, metric = ("Prefill", "input_new") if p else ("Decode", "output_tps")
        indexes = [i for i, row in enumerate(rows, FIRST_DETAIL) if row["type"] == kind]
        valid = [i for i in indexes if i not in proposal["excluded"]]
        eligible = [i for i in valid if p or rows[i-FIRST_DETAIL]["mean_tpot"] < limit]
        index = max(eligible, key=lambda i: rows[i-FIRST_DETAIL][metric], default=None)
        source = proposal["summary_sources"].get(target)
        expected = {col:meta[col] for col in "GHI"}
        location = None
        if index is not None:
            row = rows[index-FIRST_DETAIL]
            location = f"'测试明细'!B{index}"
            if (not source or source["detail"] != f"B{index}" or source["concurrency"] != row["concurrency"]
                    or source["evidence"] != row["evidence"] or row["evidence"] not in detail[f"AL{index}"].value):
                raise ValueError(f"winner evidence mismatch in row {target}")
            status = f"C={row['concurrency']} · 明细第 {index} 行"
            columns = {"C":"J", "D":"K" if p else "F", "E":"D", "J":"C",
                       "K":"V" if p else "Z", "L":"Q" if p else "R", "M":"M", "N":"T" if p else "U"}
            expected.update({dest: detail[f"{origin}{index}"].value for dest, origin in columns.items()})
        else:
            if source is not None:
                raise ValueError(f"unexpected winner in row {target}")
            status = None
            if indexes:
                status = "已测档未达标" if valid else "无可核验档位"
                for col,origin in (("E","D"),("J","C")):
                    values={detail[f"{origin}{n}"].value for n in valid}
                    expected[col]=(next(iter(values)) if len(values)==1 else "待确认") if valid else "未核验"
        for sheet in book:
            label = sheet[f"F{target}"]
            for col in ("EGHIJ" if indexes else "GHI"):
                if not str(sheet[f"{col}{target}"].value or "").strip():
                    raise ValueError(f"missing deployment metadata in {sheet.title}!{col}{target}")
            if status is None:
                require(sheet, f"F{target}", "单p测试" if p else f"单d测试 · TPOT < {limit} ms")
            if ((status is not None and not (label.value or "").endswith("\n"+status))
                    or (not p and f"TPOT < {limit} ms" not in label.value)
                    or (label.hyperlink.location if label.hyperlink else None) != location):
                raise ValueError(f"winner label or link mismatch in {sheet.title}!F{target}")
            for col in "CDEGHIJKLMN":
                require(sheet, f"{col}{target}", expected.get(col))


def export(rows, config, out):
    if not rows:
        raise ValueError("no benchmark observations")
    if out.exists():
        raise FileExistsError(out)
    proposal=plan(rows,config,0,extend=True)
    workbook=load_workbook(Path(__file__).resolve().parents[1]/"assets/performance.xlsx")
    summary, detail=workbook["总表模板"],workbook["通用模板 · 横版"]
    summary.title="性能总表"
    detail.title="测试明细"
    if (f"B{SCENE_ROW}:AL{SCENE_ROW}" not in detail.merged_cells
            or detail[f"B{HEADER_ROW}"].value != "测试类型"
            or f"A{FIRST_DETAIL}:A{LAST_TEMPLATE_DETAIL}" not in detail.merged_cells):
        raise ValueError("离线母版与脚本的场景行和明细行不匹配，请使用同一版本的工具包")
    command_cell = f"A{FIRST_DETAIL}"
    if command_cell in proposal["cells"]:
        detail.column_dimensions["A"].width=63
        alignment=copy(detail[command_cell].alignment)
        alignment.horizontal="left"
        alignment.vertical="top"
        alignment.wrap_text=True
        detail[command_cell].alignment=alignment
        script_font=copy(detail[command_cell].font)
        script_font.color="FF173B55"
        detail[command_cell].font=script_font
    cached={}
    extend_detail(detail, FIRST_DETAIL + len(rows) - 1)
    for address,value in proposal["cells"].items():
        write_value(detail,address,value)
        if address in ("A1","B2") or coordinate_from_string(address)[1] in (3,6,7,8):
            write_value(summary,address,value)
    format_results(summary, detail, proposal, rows, config)
    for number in range(FIRST_DETAIL, FIRST_DETAIL + len(rows)):
        kind = rows[number - FIRST_DETAIL]["type"]
        for col,source,role in [("S","P","p_cards"),("T","Q","p_cards"),("U","R","d_cards")]:
            throughput=detail[f"{source}{number}"].value
            if not isinstance(throughput, (int, float)):
                continue
            # All logical tokens of an isolated stage use that stage's cards.
            # Keep the IFB formulas and the template's blank-cell guards.
            formula = detail[f"{col}{number}"]
            if kind == "Prefill" and role == "d_cards":
                role = "p_cards"
                formula.value = formula.value.replace("$L$9", "$J$9")
            elif kind == "Decode" and role == "p_cards":
                role = "d_cards"
                formula.value = formula.value.replace("$J$9", "$L$9")
            cards=config.get(role)
            if isinstance(cards,int) and cards>0:
                cached[f"{col}{number}"]=throughput/cards
    for sheet in (detail,summary):
        for cells in sheet:
            for cell in cells:
                if cell.comment:
                    cell.comment=None
    workbook.calculation.fullCalcOnLoad=True
    workbook.calculation.calcMode="autoNoTable"
    workbook.calculation.iterate=True
    workbook.calculation.iterateCount=100
    workbook.calculation.iterateDelta=0.001
    # Keep editable formulas and store their numeric result for previewers without a calc engine.
    buffer=BytesIO()
    workbook.save(buffer)
    packed=BytesIO()
    pending = {k.encode(): repr(v).encode() for k, v in cached.items()}
    def cache_value(match):
        value = pending.pop(match[2], None)
        return match[0] if value is None else match[1] + value + match[3]

    with ZipFile(buffer) as old, ZipFile(packed,"w") as new:
        for item in old.infolist():
            data=old.read(item)
            if item.filename=="xl/worksheets/sheet2.xml":
                data=data.replace(b'<v />',b'<v></v>').replace(b'<v/>',b'<v></v>')
                pattern = rb'(<c r="([STU]\d+)"[^>]*><f>[^<]*</f><v>)[^<]*(</v>)'
                data=re.sub(pattern,cache_value,data)
            new.writestr(item,data)
    if pending:
        raise ValueError("missing per-card formula: " + next(iter(pending)).decode())
    # Verify the serialized file, including formula caches, before publishing it.
    check=load_workbook(BytesIO(packed.getvalue()),data_only=True)
    try:
        verify_results(check, rows, config, proposal, cached)
    finally:
        check.close()
    with out.open("xb") as stream:
        stream.write(packed.getvalue())
    return proposal


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows",type=Path);p.add_argument("config",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.rows.open(encoding="utf-8-sig") as f:
        rows=[json.loads(line) for line in f if line.strip()]
    result=export(rows,json.loads(args.config.read_text(encoding="utf-8-sig")),args.output)
    print(json.dumps({k:result[k] for k in ("summary_sources","ifb_source","excluded","metadata_pending")},ensure_ascii=False))
