"""Run with python3 -m pytest tests/inference_perf from the repository root."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile

from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-fill" / "scripts"))
from export_excel import export
from plan_cells import plan
from collect_suite import collect


CONFIG = dict(model="Example TP2", framework="SGLang 0.5.22", date="2026-12-12",
              p_cards=2, d_cards=2, hardware="test", card_model="ExampleCard",
              launch_command={"Prefill": "launch P", "Decode": "launch D", "IFB": "launch IFB"})


def sample(kind="Decode", c=2, *, score=100, latency=10, **extra):
    count = c * 5
    isl = 131072
    osl = 1 if kind == "Prefill" else 1024
    duration = count * (isl if kind == "Prefill" else osl) / score
    row = dict(type=kind, eligible=True, input_len=isl, output_len=osl,
               duration_s=duration, requests=count, completed=count, success=1,
               concurrency=c, sending="保持固定并发", model="/model", framework="sglang",
               rps=count / duration, evidence=f"{kind}/c{c}.json", parallel="TP2",
               total_input_tokens=count * isl, total_output_tokens=count * osl)
    if kind != "Prefill":
        row.update(mean_tpot=latency, output_tps=score)
    if kind != "Decode":
        row.update(mean_ttft=latency, input_all=count * isl / duration,
                   input_new=count * isl / duration, cache_hit=0, total_cached_tokens=0)
    return dict(row, **extra)


class FillTests(unittest.TestCase):
    def test_stage_throughput_denominators_and_blank_decode_cache(self):
        p = sample("Prefill", score=131072, output_tps=1, total_tps=131073)
        d = sample("Decode", score=1024, input_all=131072, input_new=1,
                   total_cached_tokens=1310710, total_tps=132096, cache_hit=.999)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.xlsx"
            audit = export([p, d], dict(CONFIG, p_cards=2, d_cards=4), out)
            self.assertFalse(audit["excluded"])
            book = load_workbook(out, data_only=True)
            sheet = book["测试明细"]
            self.assertIsNone(sheet["K14"].value)
            self.assertEqual(sheet["K13"].value, 0)
            for row in (13, 14):
                self.assertEqual(sheet[f"N{row}"].value,
                                 sheet[f"P{row}"].value + sheet[f"R{row}"].value)
            self.assertEqual(sheet["U13"].value, .5)
            self.assertEqual(sheet["S14"].value, 32768)
            self.assertEqual(sheet["T14"].value, .25)
            book.close()
        for row, wrong in ((p, "output_tps"), (p, "total_tps"), (d, "total_tps"),
                           (d, "input_all"), (d, "input_new")):
            with self.subTest(wrong=wrong):
                self.assertIn(13, plan([dict(row, **{wrong: 123})], CONFIG, 0)["excluded"])

    def test_date_block_limits_keep_headers_and_commands_separate(self):
        rows = [sample("Prefill", 1, score=5000)] + [sample(c=n, score=n*10) for n in range(1, 20)]
        for block, script, stage in ((0, "A", "B"), (1, "AM", "AN"), (2, "BY", "BZ")):
            with self.subTest(block=block):
                result = plan(rows, CONFIG, block, 13)
                cells = result["cells"]
                self.assertTrue(cells[stage + "10"].startswith("2026.12.12"))
                self.assertEqual(cells[script + "11"], CONFIG["date"])
                self.assertNotIn(stage + "12", cells)
                self.assertEqual(cells[stage + "13"], "Prefill")
                self.assertEqual(cells[stage + "32"], "Decode")
                self.assertIn("Prefill · 明细第 13 行", cells[script + "13"])
                self.assertIn("31、32 行", cells[script + "13"])
                self.assertEqual(result["summary_sources"][3]["detail"], stage + "13")
                self.assertEqual(result["summary_sources"][8]["detail"], stage + "32")
        with self.assertRaises(ValueError):
            plan(rows[:1], CONFIG, 0, 12)
        with self.assertRaises(ValueError):
            plan(rows + [sample(c=20)], CONFIG, 0, 13)
        self.assertEqual(plan(rows[:1], CONFIG, 0, 32)["summary_sources"][3]["detail"], "B32")

    def test_ifb_only_reports_one_real_row_without_filling_pd_metrics(self):
        rows=[sample("IFB",c=1,score=11,latency=18),sample("IFB",c=2,score=27,latency=29,
                draft="DSPARK 1/1/6 (block 5)"),sample("IFB",c=4,score=500,latency=10,smoke=True)]
        rows[0]["draft"]=rows[1]["draft"]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"ifb.xlsx"
            plan_out=export(rows,dict(CONFIG,card_memory="96G",supernode="否"),path)
            self.assertEqual(plan_out["summary_sources"],{})
            self.assertEqual(plan_out["ifb_source"]["detail"],"B14")
            wb=load_workbook(path,data_only=True)
            for sheet in wb:
                self.assertIn("IFB",sheet["C1"].value)
                self.assertEqual([sheet[f"{k}4"].value for k in "CDEGHIJ"],
                    ["131072 / 1024",0,rows[1]["draft"],"ExampleCard","96G","否","TP2"])
                for col,key in zip("FKLMN",("rps","mean_ttft","input_new","mean_tpot","output_tps")):
                    self.assertAlmostEqual(sheet[f"{col}4"].value,rows[1][key])
                self.assertIn("10/10",sheet["C5"].value)
                self.assertEqual(sheet["C5"].hyperlink.location,"'测试明细'!B14")
                for n in (3,6,7,8):
                    self.assertTrue(sheet.row_dimensions[n].hidden)
                    self.assertIsNone(sheet[f"L{n}"].value)
            wb.close()

    def test_ifb_tie_preserves_pd_winners_and_prefers_lower_concurrency(self):
        rows=[sample("IFB",c=3,score=120),sample("IFB",c=1,score=120),
              sample("Prefill",score=5000),sample("Decode",score=100,latency=36)]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"mixed.xlsx"
            result=export(rows,CONFIG,path)
            self.assertEqual(result["ifb_source"]["detail"],"B14")
            self.assertEqual(set(result["summary_sources"]),{3,8})
            wb=load_workbook(path,data_only=True)
            self.assertEqual(wb["性能总表"]["N16"].value,120)
            self.assertEqual(wb["性能总表"]["C17"].hyperlink.location,"'测试明细'!B14")
            for sheet in wb:
                self.assertEqual(sheet["L3"].value,5000)
                self.assertIsNone(sheet["L7"].value)
                self.assertEqual(sheet["L8"].value,100)
                self.assertFalse(sheet.row_dimensions[3].hidden)
            wb.close()

    def test_ifb_missing_counts_never_imply_zero_or_unverified_winner(self):
        row=sample("IFB")
        for key in ("cache_hit","total_cached_tokens","input_new"):
            row.pop(key)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"unknown.xlsx"
            export([row],CONFIG,path)
            wb=load_workbook(path,data_only=True)
            for sheet in wb:
                self.assertEqual(sheet["D4"].value,"未报告")
                self.assertEqual(sheet["L4"].value,"未报告")
                self.assertIn("仅测一档",sheet["G5"].value)
            wb.close()
            result=export([dict(row,eligible=False)],CONFIG,Path(tmp)/"excluded.xlsx")
            self.assertIsNone(result["ifb_source"])

    def test_metadata_even_when_threshold_not_met(self):
        rows=[sample("Prefill",draft="未启用"),sample("Decode",draft="NEXTN 3/1/4",latency=35)]
        cfg=dict(CONFIG,model="",benchmark_model="/model",supernode=False,card_memory="96G")
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"result.xlsx"
            result=export(rows,cfg,path)
            self.assertEqual(result["metadata_pending"],[])
            book=load_workbook(path,data_only=True)
            for sheet in book:
                self.assertEqual(sheet["A1"].value,"model")
                for n in (3,6,7,8):
                    self.assertEqual([sheet[f"{key}{n}"].value for key in "EGHIJ"],
                        ["未启用" if n==3 else "NEXTN 3/1/4","ExampleCard","96G","否","TP2"])
                self.assertIsNone(sheet["L6"].value)
                self.assertIsNone(sheet["K7"].value)
                self.assertEqual(sheet["L8"].value,100)
            book.close()

    def test_ifb_never_supplies_decode_draft(self):
        result=plan([sample("IFB",draft="DSPARK 1/1/6 (block 5)",card_memory="96G",supernode="no")],CONFIG,0,13)
        c=result["cells"]
        self.assertEqual(c["D13"],"DSPARK 1/1/6 (block 5)")
        self.assertEqual([c["H7"],c["I8"]],["96G","否"])
        for target in (3,6,7,8):
            for col in "EJ":
                self.assertNotIn(f"{col}{target}",c)
        self.assertNotIn("L8",c)
        self.assertEqual(result["metadata_pending"],[])

    def test_missing_deployment_values_are_reported(self):
        result=plan([sample()],CONFIG,0,13)
        for cell in ("D13","H3","I3","E6","I8"):
            self.assertEqual(result["cells"][cell],"待确认")
            self.assertIn(cell,result["metadata_pending"])
        self.assertEqual(plan([sample()],dict(CONFIG,draft="未启用"),0,13)["cells"]["E8"],"未启用")
        with self.assertRaisesRegex(ValueError,"supernode"):
            plan([sample(supernode=False)],dict(CONFIG,supernode="是"),0,13)

    def test_same_round_strict_thresholds(self):
        rows = [sample("Prefill", 1, score=5000, latency=50),
                sample("Prefill", 2, score=6000, latency=100),
                sample(c=1, latency=19.99, score=100), sample(c=2, latency=20, score=200),
                sample(c=4, latency=30, score=300), sample(c=8, latency=50, score=400),
                sample("IFB", c=8, score=1000)]
        original = deepcopy(rows)
        result = plan(rows, CONFIG, 0, 13)
        self.assertEqual(rows, original)
        self.assertEqual(result["excluded"], {})
        cells = result["cells"]
        for target, index in ((3, 1), (6, 2), (7, 3), (8, 4)):
            row = rows[index]
            self.assertEqual(cells[f"L{target}"], row["input_new" if target == 3 else "output_tps"])
            self.assertEqual(cells[f"K{target}"], row["mean_ttft" if target == 3 else "mean_tpot"])
            self.assertEqual(cells[f"M{target}"], row["rps"])
            self.assertEqual(cells[f"N{target}"], cells[f"L{target}"] / 2)
            self.assertEqual(result["summary_sources"][target]["detail"], f"B{13 + index}")
        self.assertEqual(cells["C3"], "131072 / 1")
        self.assertEqual(cells["C6"], "131072 / 1024")
        self.assertNotIn("V15", cells)
        self.assertNotIn("R13", cells)
        self.assertNotIn("入选", cells["AL19"])

    def test_smoke_failures_and_missing_evidence_do_not_displace_good_data(self):
        bad = [dict(requests=3, completed=3), dict(completed=9), dict(failed=1),
               dict(total_input_tokens=42), dict(total_output_tokens=10),
               dict(evidence=""), dict(duration_s=0), dict(sending="固定速率"),
               dict(target_rps=2), dict(eligible=False), dict(success=0.9),
               dict(duration_s=0.1), dict(avg_concurrency=3), dict(rps=10**6),
               dict(input_len=65536), dict(output_len=1), dict(phase="warmup"),
               dict(smoke=True), dict(mean_tpot=-1), dict(mean_tpot=0), dict(mean_tpot=None)]
        for override in bad:
            with self.subTest(override=override):
                rows = [sample(score=100), sample(score=999, **override)]
                result = plan(rows, CONFIG, 0, 13)
                self.assertEqual(result["cells"]["L6"], 100)
                self.assertIn(14, result["excluded"])
                self.assertIn("待核", result["cells"]["AL14"])

    def test_missing_history_and_stage_specific_checks(self):
        old = dict(type="Decode", eligible=True, success=1, mean_tpot=11, output_tps=999)
        rows = [old, sample("Prefill", output_len=1024), sample("Prefill", mean_ttft=0),
                sample("Prefill", input_new=None), sample("Prefill", total_cached_tokens=10**9),
                sample("Decode", latency=50)]
        result = plan(rows, CONFIG, 0, 13)
        self.assertEqual(result["summary_sources"], {})
        self.assertEqual(result["cells"]["R13"], 999)
        self.assertEqual(set(result["excluded"]), {13, 14, 15, 16, 17})

    def test_configured_custom_cases(self):
        row = sample(c=2, input_len=512, output_len=128, completed=6, requests=6,
                     duration_s=7.68, rps=6/7.68, total_input_tokens=3072, total_output_tokens=768)
        for override in ({"waves": 3}, {"requests_by_concurrency": {"2": 6}}):
            config = dict(CONFIG, input_len=512, output_len=128, **override)
            self.assertEqual(plan([row], config, 0, 13)["cells"]["L6"], 100)
        self.assertEqual(plan([row], CONFIG, 0, 13)["summary_sources"], {})
        with self.assertRaises(ValueError):
            plan([row], dict(CONFIG, waves=0), 0, 13)

    def test_scenario_conflicts(self):
        for key, a, b in (("model", "M1", "M2"), ("framework", "sglang", "vllm"),
                          ("hardware", "test", "other"), ("parallel", "TP2", "TP4"),
                          ("method", "dedicated", "first-token"),
                          ("draft", "none", "MTP"), ("cache_policy", "cold", "hot"),
                          ("seed", 1, 2), ("date", "2026-12-12", "2026-12-11")):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                plan([sample(**{key: a}), sample(**{key: b})], CONFIG, 0, 13)
        with self.assertRaisesRegex(ValueError, "model"):
            plan([sample()], dict(CONFIG, benchmark_model="/other"), 0, 13)

    def test_export_formula_cache_commands_and_sources(self):
        rows = [sample("Prefill", score=5000), sample("IFB", score=40)] + [
            sample(c=i, score=i * 10, note="measured") for i in range(1, 21)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.xlsx"
            result = export(rows, CONFIG, path)
            self.assertEqual(result["summary_sources"][6]["detail"], "B34")
            with self.assertRaises(FileExistsError):
                export(rows, CONFIG, path)
            book = load_workbook(path)
            sheet = book["测试明细"]
            self.assertIn("R34/$L$9", sheet["U34"].value)
            for stage, command in CONFIG["launch_command"].items():
                self.assertIn(stage, sheet["A13"].value)
                self.assertIn(command, sheet["A13"].value)
            self.assertIn("measured", sheet["AL34"].value)
            self.assertIn("Decode/c20.json", sheet["AL34"].value)
            self.assertIn("入选总表第 6、7、8 行", sheet["AL34"].value)
            self.assertEqual(sheet["B12"].value, "测试类型")
            self.assertEqual(sheet["B34"]._style, sheet["B32"]._style)
            book.close()
            book = load_workbook(path, data_only=True)
            self.assertEqual(book["测试明细"]["U34"].value, 100)
            self.assertEqual(book["测试明细"]["T13"].value, 2500)
            self.assertEqual(book["性能总表"]["L6"].value, 200)
            book.close()
            with ZipFile(path) as package:
                self.assertFalse(any("comments" in name.lower() for name in package.namelist()))


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "suite"
        self.out = Path(tmp.name) / "result.xlsx"
        self.manifest = dict(config=dict(CONFIG, benchmark_model="/model"), stages={}, complete=True)
        for kind in ("Prefill", "Decode", "IFB"):
            cases = []
            for c in (1, 2):
                folder = self.root / kind / f"c{c}"
                folder.mkdir(parents=True)
                row = sample(kind, c, score=c*100, evidence=f"/old/host/{kind}/c{c}/result.json")
                (folder / "rows.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
                (folder / "result.json").write_text('{"completed": %d}' % (5*c), encoding="utf-8")
                cases.append(folder.relative_to(self.root).as_posix())
            self.manifest["stages"][kind] = dict(cases=cases, concurrency=[1, 2])
        self.save()

    def save(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_portable_evidence_and_repeated_collection(self):
        report = collect(self.root, self.out)
        self.assertTrue(report["complete"])
        self.assertEqual(report["collected"], 6)
        self.assertEqual(len(report["summary_sources"]), 4)
        rows = (self.root / "rows.jsonl").read_text(encoding="utf-8").splitlines()
        for line in rows:
            row = json.loads(line)
            self.assertTrue((self.root / row["evidence"]).is_file())
            self.assertFalse(Path(row["evidence"]).is_absolute())
        audit = json.loads((self.root / "audit.json").read_text(encoding="utf-8"))
        self.assertIn("/old/host/", audit["cases"][0]["original_evidence"])
        book = load_workbook(self.out, data_only=True)
        self.assertIn("Prefill/c1/result.json", book["测试明细"]["AL13"].value)
        self.assertEqual(book["性能总表"]["L6"].value, 200)
        book.close()
        with self.assertRaises(FileExistsError):
            collect(self.root, self.root / "second.xlsx")
        self.assertFalse((self.root / "second.xlsx").exists())

    def test_partial_results_suppress_only_the_incomplete_stage(self):
        (self.root / "Decode/c2/result.json").unlink()
        with self.assertRaisesRegex(ValueError, "Decode C=2"):
            collect(self.root, self.out)
        for name in ("rows.jsonl", "config.json", "audit.json"):
            self.assertFalse((self.root / name).exists())
        self.assertFalse(self.out.exists())
        audit = collect(self.root, self.out, partial=True)
        self.assertFalse(audit["complete"])
        self.assertEqual(audit["collected"], 5)
        self.assertFalse(audit["stages"]["Decode"]["complete"])
        self.assertEqual(list(audit["summary_sources"]), [3])
        book = load_workbook(self.out, data_only=True)
        for sheet in book:
            self.assertIn("部分结果", sheet["A1"].value)
            self.assertEqual(sheet["L3"].value, 200)
            self.assertIsNone(sheet["L6"].value)
        self.assertIn("Decode C=2", book["测试明细"]["A13"].value)
        self.assertIn("仅列明细", book["测试明细"]["AL15"].value)
        book.close()

    def test_rejects_invalid_case_metadata(self):
        target = self.root / "Decode/c1/rows.jsonl"
        raw = target.read_text(encoding="utf-8")
        row = json.loads(raw)
        for invalid in (raw + raw, json.dumps(dict(row, concurrency=2)),
                        json.dumps(dict(row, type="IFB")), json.dumps(dict(row, completed=3)),
                        json.dumps(dict(row, requests=2)), json.dumps(dict(row, evidence="rows.jsonl"))):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "Decode C=1"):
                target.write_text(invalid, encoding="utf-8")
                collect(self.root, self.out)
        self.assertFalse(self.out.exists())

    def test_case_boundaries_and_incomplete_manifest(self):
        spec = self.manifest["stages"]["IFB"]
        self.manifest["stages"] = {"IFB": spec}
        self.manifest["complete"] = False
        self.save()
        with self.assertRaisesRegex(ValueError, "清单未确认"):
            collect(self.root, self.out)
        self.manifest["complete"] = True
        for unsafe in ("../another/run", "/absolute/path", r"C:\foreign\case"):
            spec["cases"][0] = unsafe
            self.save()
            with self.assertRaisesRegex(ValueError, "relative case directory"):
                collect(self.root, self.out)
        spec["cases"][0] = "IFB/c1"
        self.save()
        report = collect(self.root, self.out)
        self.assertTrue(report["complete"])
        self.assertEqual(report["summary_sources"], {})
        self.assertEqual(report["collected"], 2)


if __name__ == "__main__":
    unittest.main()
