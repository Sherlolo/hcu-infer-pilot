"""Offline export of a concurrency sweep past the template's first 20 rows."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-fill" / "scripts"))
from export_excel import export, load_workbook, verify_results


def observation(stage, c, score, latency, cached_fraction=0):
    count = 5 * c
    prefill = stage == "Prefill"
    isl, osl = 131072, 1 if prefill else 1024
    cached = int(count * isl * cached_fraction)
    duration = (count * isl - cached if prefill else count * osl) / score
    row = dict(type=stage, input_len=isl, output_len=osl, duration_s=duration,
               requests=count, completed=count, success=1, eligible=True, concurrency=c,
               sending="保持固定并发", parallel="TP2" if prefill else "TP4",
               rps=count/duration, evidence=f"{stage}/c{c}/result.jsonl",
               total_input_tokens=count * isl, total_output_tokens=count * osl,
               note="采集数据，已核对。" * 12)
    if prefill:
        row.update(input_all=count * isl / duration, input_new=score, mean_ttft=latency,
                   total_cached_tokens=cached, cache_hit=cached_fraction, method="dedicated")
    else:
        row.update(mean_tpot=latency, output_tps=score, method="fake-decode")
    return row


class ExcelGrowthTests(unittest.TestCase):
    def test_scene_band_retains_first_and_last_presized_results(self):
        cfg = dict(date="2026-12-14", model="demo", p_cards=8, d_cards=8,
                   card_model="ExampleCard", card_memory="96G", supernode="否",
                   launch_command={"Prefill": "run-p", "Decode": "run-d"})
        rows = [observation("Prefill", 1, 8000, 50)] + [
            observation("Decode", c, 80*c, 18) for c in range(1, 20)]
        for row in rows:
            row.update(parallel="dp4/tp2 + ep8", draft="DSPARK 1/1/6 (block 5)")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.xlsx"
            export(rows, cfg, path)
            book = load_workbook(path)
            detail = book["测试明细"]
            self.assertIsNone(detail.freeze_panes)
            self.assertTrue(all(selection.pane is None for selection in detail.sheet_view.selection))
            self.assertIn("B10:AL10", detail.merged_cells)
            for band, column in (("AN10:BX10", "AO12"), ("BZ10:DJ10", "CA12")):
                self.assertIn(band, detail.merged_cells)
                self.assertIsNone(detail[band.split(":")[0]].value)
                self.assertEqual(detail[column].value, "并行策略\nAttention + MoE")
            self.assertIn("A11:A12", detail.merged_cells)
            self.assertEqual(detail["A11"].value, cfg["date"])
            scene = detail["B10"].value
            self.assertTrue(scene.startswith("2026.12.14"))
            for value in ("dp4/tp2 + ep8", "DSPARK", "block 5", "ExampleCard", "96G"):
                self.assertIn(value, scene)
            self.assertIn("测试参数", detail["B11"].value)
            self.assertIn("吞吐指标", detail["M11"].value)
            self.assertEqual(detail["B12"].value, "测试类型")
            self.assertEqual(detail["C12"].value, "并行策略\nAttention + MoE")
            self.assertIn("A13:A32", detail.merged_cells)
            for n, stage in ((13, "Prefill"), (32, "Decode")):
                self.assertEqual(detail[f"B{n}"].value, stage)
                self.assertEqual(detail[f"C{n}"].value, "dp4/tp2 + ep8")
                for col, metric, cards in (("S", "P", "J"), ("T", "Q", "J"), ("U", "R", "L")):
                    self.assertIn(f"{metric}{n}/${cards}$9", detail[f"{col}{n}"].value)
            for sheet in book:
                for address in ("J2", "J5"):
                    self.assertEqual(sheet[address].value, "并行策略\nAttention + MoE")
                for dest, source in (("F3", "B13"), ("F6", "B32")):
                    self.assertEqual(sheet[dest].hyperlink.location, f"'测试明细'!{source}")
            book.close()
            values = load_workbook(path, data_only=True)
            self.assertEqual(values["测试明细"]["T13"].value, 1000)
            self.assertEqual(values["测试明细"]["U32"].value, 190)
            values.close()

    def test_sweep_winners_after_row_32(self):
        notes = {"Prefill": "自动寻优，已测至并发 30。", "Decode": "固定档，已测 8 个并发档位。"}
        config = dict(p_cards=2, d_cards=4, model="demo", search_notes=notes,
                      launch_command={"Prefill": "run-p", "Decode": "run-d"})
        rows = [observation("Prefill", c, 3500 if c == 23 else 100*c, 123*c, 0.5 if c==30 else 0)
                for c in range(1, 31)]
        # Exact 20 and 30 ms boundaries qualify only for the next band.
        d = [(18, 100), (19.9, 120), (20, 160), (29, 125),
             (30, 210), (49, 130), (50, 500), (11, 80)]
        rows += [observation("Decode", c, score, latency) for c, (latency,score) in enumerate(d, 1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "multi.xlsx"
            audit = export(rows, config, path)
            self.assertFalse(audit["excluded"])
            formula = load_workbook(path)
            detail = formula["测试明细"]
            for value in ("Prefill TP2", "Decode TP4"):
                self.assertIn(value, detail["B10"].value)
            self.assertIn("A13:A50", detail.merged_cells)
            self.assertIn("run-p", detail["A13"].value)
            self.assertIn("run-d", detail["A13"].value)
            for n in (33, 34, 35, 42, 50):
                self.assertEqual(detail[f"B{n}"]._style, detail[f"B{31+(n-31)%2}"]._style)
                for col in ("B", "E"):
                    self.assertTrue(any(f"{col}{n}" in dv for dv in detail.data_validations.dataValidation))
                for col, metric, count in (("S","P","J"), ("T","Q","J"), ("U","R","L")):
                    self.assertIn(f"{metric}{n}/$"+count+"$9", detail[f"{col}{n}"].value)
                self.assertGreater(detail.row_dimensions[n].height, 25)
                self.assertTrue(detail[f"AL{n}"].alignment.wrap_text)
            self.assertGreaterEqual(detail.column_dimensions["AL"].width, 60)
            formula.close()
            book = load_workbook(path, data_only=True)
            detail, summary = book["测试明细"], book["性能总表"]
            self.assertEqual(detail["S42"].value, 3000)
            self.assertEqual(detail["T42"].value, 1500)
            self.assertIsNone(detail["U42"].value)
            self.assertIsNone(detail["T50"].value)
            self.assertEqual(detail["U50"].value, 20)
            for i,(stage,n) in enumerate((("Prefill",13),("Decode",43)),10):
                self.assertTrue(detail[f"AL{n}"].value.startswith(notes[stage]))
                self.assertNotIn(notes[stage],detail[f"AL{n+1}"].value)
                self.assertEqual(summary[f"B{i}"].value,notes[stage])
            for target, n in ((3,35), (6,44), (7,45), (8,47)):
                source = audit["summary_sources"][target]
                winner = rows[n-13]
                self.assertEqual(source["detail"], f"B{n}")
                for key in ("evidence","concurrency","method"):
                    self.assertEqual(source[key], winner[key])
                self.assertIn(f"入选总表第 {target} 行", detail[f"AL{n}"].value)
                for sheet in book:
                    label = sheet[f"F{target}"]
                    self.assertIn(f"C={winner['concurrency']}",label.value)
                    self.assertEqual(label.hyperlink.location,f"'测试明细'!B{n}")
                    for dest, original in (("C","J"), ("D","K" if target==3 else "F"),
                                           ("J","C"), ("K","V" if target==3 else "Z"),
                                           ("L","Q" if target==3 else "R"), ("M","M"),
                                           ("N","T" if target==3 else "U")):
                        self.assertEqual(sheet[f"{dest}{target}"].value, detail[f"{original}{n}"].value)
            book.close()

    def test_unmeasured_and_unmet_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "none.xlsx"
            export([observation("Decode", 1, 10, 50)], dict(d_cards=4), path)
            book = load_workbook(path, data_only=True)
            for sheet in book:
                self.assertEqual(sheet["F3"].value,"单p测试")
                self.assertIsNone(sheet["F3"].hyperlink)
                self.assertIsNone(sheet["E3"].value)
                self.assertIsNone(sheet["J3"].value)
                self.assertIsNone(sheet["L3"].value)
                for row in (6,7,8):
                    self.assertIn("已测档未达标",sheet[f"F{row}"].value)
                    self.assertIsNone(sheet[f"L{row}"].value)
                    self.assertIsNone(sheet[f"F{row}"].hyperlink)
            book.close()

    def test_reject_corrupted_summary_stale_rows_and_caches(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.xlsx"
            rows = [observation("Decode", 1, 40, 25)]
            config = dict(d_cards=4)
            proposal = export(rows, config, path)
            book = load_workbook(path, data_only=True)
            cache = {"U13": 10}
            verify_results(book, rows, config, proposal, cache)
            for addr in ("A1","G6","H6","I6","E7","J7"):
                originals=[ws[addr].value for ws in book]
                for ws in book:
                    ws[addr].value=None
                with self.assertRaises(ValueError):
                    verify_results(book,rows,config,proposal,cache)
                for ws,value in zip(book,originals):
                    ws[addr].value=value
            for sheet in book:
                for address in ("K7", "L7", "M7", "N7", "E7", "I7", "L6", "F7", "E3", "J3", "F3"):
                    cell = sheet[address]
                    original = cell.value
                    cell.value = "未测" if address.endswith("3") else ("wrong" if address == "F7" else 999)
                    with self.subTest(sheet=sheet.title, address=address), self.assertRaises(ValueError):
                        verify_results(book, rows, config, proposal, cache)
                    cell.value = original
            for address in ("U13", "T13", "AL13"):
                cell = book["测试明细"][address]
                original = cell.value
                cell.value = 1
                with self.subTest(address=address), self.assertRaises(ValueError):
                    verify_results(book, rows, config, proposal, cache)
                cell.value = original
            book["性能总表"]["F7"].hyperlink.location = "'测试明细'!B99"
            with self.assertRaises(ValueError):
                verify_results(book, rows, config, proposal, cache)
            book.close()


if __name__ == "__main__":
    unittest.main()
