"""Export a separate, fixed-concurrency single-P prefix-cache comparison."""
from io import BytesIO
import math
from pathlib import Path, PureWindowsPath
import re
from zipfile import ZipFile

# Reuse the same offline dependency bootstrap and literal-string writer as the main export.
from export_excel import load_workbook, wrapped_height, write_value
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill


TITLE = "前缀缓存对照"
COUNTS = ("target_pct", "prefix_tokens", "input_len", "concurrency", "requests",
          "completed", "warmups", "cached_tokens", "input_tokens")


def _validate(records):
    if not isinstance(records, list) or not records:
        raise ValueError("expected a nonempty list of prefix observations")
    targets = set()
    for n, row in enumerate(records, 1):
        if not isinstance(row, dict):
            raise ValueError(f"invalid observation {n}")
        for key in COUNTS:
            if type(row.get(key)) is not int or not 0 <= row[key] < 10**15:
                raise ValueError(f"invalid {key} in observation {n}")
        for key in ("duration_s", "mean_ttft_ms", "min_hit", "max_hit"):
            x = row.get(key)
            if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
                raise ValueError(f"invalid {key} in observation {n}")
        target, length, count = row["target_pct"], row["input_len"], row["requests"]
        if target > 99 or target in targets:
            raise ValueError("target_pct must be distinct integers from 0 to 99")
        targets.add(target)
        if (not length or not 0 < row["concurrency"] <= count or row["completed"] != count
                or any(row[k] != records[0][k] for k in ("input_len", "requests", "concurrency"))):
            raise ValueError("expected complete rounds with the same workload and fixed concurrency")
        if row["prefix_tokens"] != length * target // 100:
            raise ValueError("prefix_tokens does not match target_pct")
        total, cached, seconds = row["input_tokens"], row["cached_tokens"], row["duration_s"]
        if (total != length * count or cached > total or not seconds or not math.isfinite(total / seconds)
                or row["mean_ttft_ms"] > (seconds + 1e-6) * 1000):
            raise ValueError(f"inconsistent token counts or duration in observation {n}")
        lo, hi = row["min_hit"], row["max_hit"]
        # Both extrema must have occurred at least once among equal-length requests.
        mean, spread = cached / total, (hi - lo) / count
        if (not lo <= mean <= hi <= 1 or mean < lo + spread - 1e-12
                or mean > hi - spread + 1e-12):
            raise ValueError("cached_tokens inconsistent with per-request hit rates")
        path = row.get("evidence")
        if not isinstance(path, str) or not path.strip() or any(ord(c) < 32 for c in path):
            raise ValueError("missing or invalid evidence")
        relative = PureWindowsPath(path)
        if relative.anchor or not relative.parts or ".." in relative.parts or ":" in path:
            raise ValueError("evidence must be a relative path within the test directory")


def _fill(sheet, family, model, records):
    sheet.sheet_view.showGridLines = False
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
    for side in ("top", "bottom", "left", "right"):
        setattr(sheet.page_margins, side, .25)
    for col, width in zip("ABCDEFGH", (18, 20, 19, 19, 20, 21, 21, 17)):
        sheet.column_dimensions[col].width = width
    expected = {}
    formulas = {}

    def put(address, value, bg, fg="173B55", *, bold=False, size=10, align="center",
            fmt="General", formula=None):
        expected[address] = value
        cell = sheet[address]
        if formula:
            formulas[address] = formula
            cell.value = formula
        else:
            write_value(sheet, address, value)
        cell.font = Font(name=family, size=size, bold=bold, color="FF" + fg)
        cell.fill = PatternFill("solid", fgColor="FF" + bg)
        cell.alignment = Alignment(horizontal=align, vertical="center", wrap_text=True,
                                   indent=1 if align == "right" else 0)
        cell.number_format = fmt

    def band(number, text, bg, fg="FFFFFF", size=10, height=26):
        sheet.merge_cells(f"A{number}:H{number}")
        put(f"A{number}", text, bg, fg, bold=True, size=size)
        sheet.row_dimensions[number].height = height

    band(1, model, "244A74", size=14, height=max(34, wrapped_height(model, 110)))
    band(2, "单 P 前缀缓存对照（固定并发）", "146A64")
    band(3, "预热不计入。TTFT 为非流式单 token 往返时间。DSPARK / MTP 接受率不适用。本页不参与性能总表寻优。",
         "EAF2F8", "294D6B")
    for label, col, title, field in (("A", "B", "固定并发", "concurrency"),
                                     ("C", "D", "输入长度 (token)", "input_len"),
                                     ("E", "F", "正式请求数", "requests"),
                                     ("G", "H", "完成数", "completed")):
        put(label + "4", title, "DBEAF9", bold=True)
        put(col + "4", records[0][field], "F4F8FC", fmt="#,##0")
    sheet.row_dimensions[4].height = 30
    for col, title in zip("ABCDEFGH", ("目标前缀占比", "实测命中率", "单请求\n最低命中率", "单请求\n最高命中率",
                                       "平均 TTFT\n(ms)", "总输入吞吐\n(tok/s)", "新增输入吞吐\n(tok/s)", "整轮耗时\n(s)")):
        put(col + "5", title, "DBEAF9" if col == "A" else "D4F1EB", bold=True)
    sheet.row_dimensions[5].height = 40
    header = len(records) + 8
    sheet.row_dimensions[header - 2].height = 9
    band(header - 1, "正式请求的输入与缓存计数", "365B83")
    sheet.merge_cells(f"F{header}:H{header}")
    for col, title in zip("ABCDEF", ("目标前缀占比", "共享前缀\n(token)", "预热请求数", "整轮输入\n(token)",
                                     "整轮命中\n(token)", "原始记录（相对路径）")):
        put(f"{col}{header}", title, "DBEAF9", bold=True)
    sheet.row_dimensions[header].height = 40
    for i, row in enumerate(records):
        n, raw = 6 + i, header + 1 + i
        total, cached, duration = row["input_tokens"], row["cached_tokens"], row["duration_s"]
        blue, green = ("F4F8FC", "EEFAF7") if i % 2 == 0 else ("EAF2F8", "E0F4F0")
        sheet.row_dimensions[n].height = 30
        sheet.row_dimensions[raw].height = max(30, wrapped_height(row["evidence"], 55))
        put(f"A{n}", row["target_pct"] / 100, blue, fmt="0%", bold=True)
        for col, metric, expression in (("B", cached / total, f"E{raw}/D{raw}"),
                                        ("F", total / duration, f"D{raw}/H{n}"),
                                        ("G", (total - cached) / duration, f"(D{raw}-E{raw})/H{n}")):
            put(f"{col}{n}", metric, green, "0C554E", bold=True, align="right",
                fmt="0.000%" if col == "B" else "#,##0.000", formula=f'=IFERROR({expression},"n.a.")')
        for col, field in zip("CDEH", ("min_hit", "max_hit", "mean_ttft_ms", "duration_s")):
            put(f"{col}{n}", row[field], blue, align="right", fmt="0.000%" if col in "CD" else "#,##0.000")
        put(f"A{raw}", row["target_pct"] / 100, blue, fmt="0%", formula=f"=A{n}")
        for col, field in zip("BCDE", ("prefix_tokens", "warmups", "input_tokens", "cached_tokens")):
            put(f"{col}{raw}", row[field], blue, fmt="#,##0", align="right")
        sheet.merge_cells(f"F{raw}:H{raw}")
        put(f"F{raw}", row["evidence"], blue)
    return expected, formulas


def _pack(book, original, expected, formulas):
    # openpyxl empties all formula caches on save. Preserve the original skill's worksheet
    # parts (including native links) and populate only the new sheet's calculated results.
    saved, out = BytesIO(), BytesIO()
    book.save(saved)
    new_sheet = book[TITLE].path.lstrip("/")
    remaining = {addr.encode(): repr(expected[addr]).encode() for addr in formulas}

    def cache(match):
        return match[1] + remaining.pop(match[2]) + match[3]

    with ZipFile(saved) as updated, ZipFile(out, "w") as packed:
        for item in updated.infolist():
            name = item.filename
            data = updated.read(name)
            if name == new_sheet:
                data = data.replace(b"<v/>", b"<v></v>").replace(b"<v />", b"<v></v>")
                data = re.sub(rb'(<c r="([A-Z]+\d+)"[^>]*><f>[^<]*</f><v>)[^<]*(</v>)', cache, data)
            elif name in original:
                data = original[name]
            packed.writestr(item, data)
    if remaining:
        raise ValueError("missing prefix comparison formula cache")
    return out.getvalue()


def export_prefix_sheet(base, dest, model, records):
    """Return a new path, appending to a copy of the skill export or creating a standalone file."""
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("missing model")
    _validate(records)
    original = {}
    if base is None:
        book = Workbook()
        book.active.title = TITLE
        family = "Calibri"
        book.calculation.calcMode = "autoNoTable"
        book.calculation.iterate = True
        book.calculation.iterateCount = 100
        book.calculation.iterateDelta = 0.001
    else:
        source = BytesIO(Path(base).read_bytes())
        book = load_workbook(source)
        if "性能总表" not in book or book["性能总表"]["A1"].value != model:
            raise ValueError("model does not match 性能总表!A1")
        if TITLE in book:
            raise ValueError(f"sheet already exists: {TITLE}")
        family = book["性能总表"]["B1"].font.name or "Calibri"
        with ZipFile(source) as archive:
            # Skill exports use inline strings. External shared-string indices cannot
            # safely be copied into openpyxl's inline-string output.
            if "xl/sharedStrings.xml" not in archive.namelist():
                original = {name: archive.read(name) for name in archive.namelist()
                            if name.startswith("xl/worksheets/")}
        book.create_sheet(TITLE)
    expected, formulas = _fill(book[TITLE], family, model, records)
    output = _pack(book, original, expected, formulas)
    check = load_workbook(BytesIO(output), data_only=True)
    try:
        if check.sheetnames != book.sheetnames or (base is not None and check["性能总表"]["A1"].value != model):
            raise ValueError("workbook identity check failed")
        for addr, value in expected.items():
            cell = check[TITLE][addr]
            if isinstance(value, float):
                ok = cell.data_type == "n" and cell.value is not None and math.isclose(cell.value, value, rel_tol=1e-12)
            else:
                ok = cell.value == value and cell.data_type == ("s" if isinstance(value, str) else "n")
            if not ok:
                raise ValueError(f"prefix comparison verification failed at {addr}")
    finally:
        check.close()
        book.close()
    with dest.open("xb") as stream:
        stream.write(output)
    return dest
