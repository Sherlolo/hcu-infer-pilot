"""Offline regression tests for the optional single-P comparison sheet."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-fill" / "scripts"))
from prefix_sheet import TITLE, export_prefix_sheet
from export_excel import export, load_workbook


def observation(target=50):
    return dict(target_pct=target, prefix_tokens=101 * target // 100, input_len=101,
                concurrency=2, requests=10, completed=10, warmups=8, cached_tokens=470,
                input_tokens=1010, duration_s=2.5, mean_ttft_ms=250, min_hit=42/101,
                max_hit=50/101, evidence=f"prefix/{target}/result.json")


class PrefixSheetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name) / "baseline.xlsx"
        self.dest = self.base.with_name("comparison.xlsx")

    def baseline(self):
        row = dict(type="Prefill", input_len=131072, output_len=1, duration_s=5, requests=5,
                   completed=5, success=1, eligible=True, concurrency=1, sending="保持固定并发",
                   parallel="tp2", rps=1, evidence="Prefill/c1/result.jsonl", total_input_tokens=655360,
                   total_output_tokens=5, input_new=131072, mean_ttft=1000, total_cached_tokens=0,
                   cache_hit=0, method="dedicated")
        export([row], dict(model="DS", p_cards=2, d_cards=2, launch_command="run-p"), self.base)

    def test_append_keeps_original_sheet_xml_links_and_per_card_cache(self):
        self.baseline()
        original = self.base.read_bytes()
        self.assertEqual(export_prefix_sheet(self.base, self.dest, "DS", [observation()]), self.dest)
        self.assertEqual(self.base.read_bytes(), original)
        with ZipFile(self.base) as source, ZipFile(self.dest) as updated:
            for name in source.namelist():
                if name.startswith("xl/worksheets/"):
                    self.assertEqual(updated.read(name), source.read(name))
        book = load_workbook(self.dest, data_only=True)
        self.assertEqual(book.sheetnames, ["性能总表", "测试明细", TITLE])
        self.assertEqual(book["测试明细"]["T13"].value, 65536)
        self.assertEqual(book["性能总表"]["F3"].hyperlink.location, "'测试明细'!B13")
        self.assertEqual(book[TITLE]["A1"].value, "DS")
        book.close()
        with self.assertRaisesRegex(ValueError, "already exists"):
            export_prefix_sheet(self.dest, self.base.with_name("duplicate.xlsx"), "DS", [observation()])

    def test_standalone_target_and_measured_hit_are_separate(self):
        zero = dict(observation(0), cached_tokens=0, min_hit=0, max_hit=0, warmups=0)
        full = dict(observation(90), cached_tokens=1010, min_hit=1, max_hit=1)
        export_prefix_sheet(None, str(self.dest), "DS", [observation(), zero, full, observation(37)])
        book = load_workbook(self.dest, data_only=True)
        self.assertEqual(book.sheetnames, [TITLE])
        sheet = book[TITLE]
        self.assertIn("MTP 接受率不适用", sheet["A3"].value)
        self.assertEqual([sheet[f"A{r}"].value for r in range(6, 10)], [.5, 0, .9, .37])
        self.assertAlmostEqual(sheet["B6"].value, 470 / 1010)
        self.assertEqual(sheet["F6"].value, 404)
        self.assertEqual(sheet["G6"].value, 216)
        self.assertEqual(sheet["B7"].value, 0)
        self.assertEqual(sheet["G8"].value, 0)
        self.assertEqual(sheet["B13"].value, 50)
        self.assertEqual(sheet["C13"].value, 8)
        self.assertEqual(sheet["F13"].value, "prefix/50/result.json")
        self.assertEqual(sheet["F4"].value, 10)
        self.assertEqual(sheet["H4"].value, 10)
        book.close()
        book = load_workbook(self.dest)
        self.assertEqual(book[TITLE]["B6"].value, '=IFERROR(E13/D13,"n.a.")')
        self.assertEqual(book[TITLE]["G6"].value, '=IFERROR((D13-E13)/H6,"n.a.")')
        book.close()

    def test_literal_strings_never_become_formulas(self):
        export_prefix_sheet(None, self.dest, "=1+2", [dict(observation(), evidence="=1+3")])
        book = load_workbook(self.dest)
        for cell, text in (("A1", "=1+2"), ("F10", "=1+3")):
            self.assertEqual(book[TITLE][cell].data_type, "s")
            self.assertEqual(book[TITLE][cell].value, text)
            self.assertIsNone(book[TITLE][cell].hyperlink)
        book.close()

    def test_reject_bad_counts_rates_and_paths_before_publishing(self):
        for key, value in (("target_pct", 100), ("target_pct", True), ("prefix_tokens", 51),
                           ("requests", 0), ("concurrency", 11), ("completed", 9), ("input_len", 0),
                           ("warmups", -1), ("cached_tokens", None), ("cached_tokens", 1011),
                           ("input_tokens", 1818), ("duration_s", 0), ("duration_s", float("nan")),
                           ("mean_ttft_ms", float("inf")), ("mean_ttft_ms", 3000),
                           ("min_hit", .6), ("min_hit", 47 / 101), ("max_hit", .4),
                           ("min_hit", -.01), ("max_hit", 1.1), ("evidence", ""),
                           ("evidence", "C:/test/result.json"), ("evidence", "/absolute"),
                           ("evidence", r"dir\..\r.json"), ("evidence", "https://example.org/r.json")):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                export_prefix_sheet(None, self.dest, "DS", [dict(observation(), **{key:value})])
            self.assertFalse(self.dest.exists())
        for records in ([], [observation(), observation()], [observation(), dict(observation(90), concurrency=3)]):
            with self.assertRaises(ValueError):
                export_prefix_sheet(None, self.dest, "DS", records)
            self.assertFalse(self.dest.exists())

    def test_model_no_overwrite_and_failed_readback(self):
        self.baseline()
        with self.assertRaisesRegex(ValueError, "model"):
            export_prefix_sheet(self.base, self.dest, "other", [observation()])
        with self.assertRaises(FileExistsError):
            export_prefix_sheet(None, self.base, "DS", [observation()])
        self.assertFalse(self.dest.exists())
        with patch("prefix_sheet._pack", return_value=self.base.read_bytes()), self.assertRaises(ValueError):
            export_prefix_sheet(None, self.dest, "DS", [observation()])
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
