"""Use synthetic hy-smi responses only. No real device or command is touched."""

from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
import hardware_info


SERIES = """HCU[0]          : Card Series:           BW1100
HCU[1]          : Card Series:           BW1100
HCU[2]          : Card Series:           BW1000
"""
VRAM = """HCU[0]          : vram Total Memory (MiB): 98288
HCU[0]          : vram Total Used Memory (MiB): 55673
HCU[1]          : vram Total Memory (MiB): 98304
HCU[1]          : vram Total Used Memory (MiB): 0
HCU[2]          : vram Total Memory (MiB): 147440
"""
CLOCKS = """HCU[0]: mclk clock level: 0 (875Mhz) HCU[0]          : sclk clock level: 8 (1350Mhz)
HCU[1]          : mclk clock level: 0 (875 MHz)
HCU[1]          : sclk clock level: 8 (1350MHz)
HCU[2]          : mclk clock level: 1 (900.5 MHz)
HCU[2]          : sclk clock level: 7 (1200Mhz)
"""


class HardwareInfoTests(unittest.TestCase):
    def simulate(self, ids, series=SERIES, vram=VRAM, clocks=CLOCKS):
        outputs = [s if isinstance(s, Exception) else subprocess.CompletedProcess([], 0, s)
                   for s in (series, vram, clocks)]
        with patch.object(hardware_info.shutil, "which", return_value="/bin/hy-smi"), \
             patch.object(hardware_info.subprocess, "run", side_effect=outputs) as run:
            result = hardware_info.probe(ids)
        self.assertEqual([call.args[0] for call in run.call_args_list],
                         [["/bin/hy-smi", "--showproductname"], ["/bin/hy-smi", "--showmeminfo", "vram"],
                          ["/bin/hy-smi", "--showclocks"]])
        for call in run.call_args_list:
            self.assertGreater(call.kwargs["timeout"], 0)
            self.assertTrue(call.kwargs["check"])
            self.assertNotIn("shell", call.kwargs)
        return result

    def test_selected_hcus_only_and_measured_clocks(self):
        result = self.simulate([1, 0])
        self.assertEqual(result["card_model"], "BW1100")
        self.assertEqual(result["card_memory"], "96G")
        self.assertEqual((result["sclk_mhz"], result["mclk_mhz"]), (1350, 875))
        self.assertIsNotNone(result["clocks_sampled_at_utc"])
        first, second = result["cards"]
        self.assertEqual([first["device"], second["device"]], [1, 0])
        self.assertEqual((second["vram_total_mib"], second["vram_used_mib"]), (98288, 55673))
        self.assertEqual((first["sclk_level"], first["mclk_level"], first["vram_used_mib"]), (8, 0, 0))
        self.assertEqual(result["warnings"], [])

    def test_mixed_devices_preserve_individual_values(self):
        result = self.simulate([0, 2])
        for key in ("card_model", "card_memory", "sclk_mhz", "mclk_mhz"):
            self.assertIsNone(result[key])
        self.assertEqual(result["cards"][1]["card_memory"], "144G")
        self.assertEqual(result["cards"][1]["mclk_mhz"], 900.5)
        self.assertTrue(result["warnings"])

    def test_unknown_capacity_missing_device_and_conflicts_are_not_guessed(self):
        result = self.simulate([0, 3], series=SERIES + "HCU[0]: Card Series: OTHER\n",
                               vram=VRAM.replace("98288", "97001"),
                               clocks=CLOCKS + "HCU[0]: sclk clock level: 5 (780MHz)\n")
        self.assertIsNone(result["card_model"])
        card, missing = result["cards"]
        self.assertIsNone(card["card_model"])
        self.assertIsNone(card["card_memory"])
        self.assertEqual(card["vram_total_mib"], 97001)
        self.assertIsNone(card["sclk_mhz"])
        self.assertEqual(card["mclk_mhz"], 875)
        self.assertIsNone(missing["mclk_mhz"])
        self.assertIsNone(result["mclk_mhz"])

    def test_failures_do_not_override_successful_queries(self):
        result = self.simulate([0], vram=subprocess.CalledProcessError(1, ["hy-smi"]),
                               clocks=subprocess.TimeoutExpired(["hy-smi"], 10))
        self.assertEqual(result["card_model"], "BW1100")
        for key in ("card_memory", "sclk_mhz", "mclk_mhz", "clocks_sampled_at_utc"):
            self.assertIsNone(result[key])
        self.assertTrue(any("超时" in warning for warning in result["warnings"]))
        result = self.simulate([0], series="HCU[0]: Card Series: N/A",
                               vram="HCU[0]: vram Total Used Memory (MiB): 98304", clocks="")
        self.assertIsNone(result["card_model"])
        self.assertIsNone(result["card_memory"])

    def test_missing_tool_or_selection_never_probes_other_devices(self):
        with patch.object(hardware_info.shutil, "which", return_value=None), \
             patch.object(hardware_info.subprocess, "run") as run:
            for ids in ([0], []):
                result = hardware_info.probe(ids)
                self.assertIsNone(result["card_model"])
                self.assertTrue(result["warnings"])
            for ids in ([True], [-1], ["1"], [2, 2]):
                with self.assertRaises(ValueError):
                    hardware_info.probe(ids)
            run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
