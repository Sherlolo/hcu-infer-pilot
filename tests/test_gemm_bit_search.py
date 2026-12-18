from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import copy
import hashlib
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/one-click-quant/scripts"
sys.path.insert(0, str(SCRIPTS))
from bench_gemm_paths import measure
from solve_gemm_bits import solve
from plan_to_scheme import exact_config_groups


def write(root, name, data):
    path = root / name
    path.write_text(json.dumps(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class GemmSearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        target = {"hardware": "fixture", "engine": "fixture", "driver": "fixture", "tp": 1, "workload": "unit"}
        names = ["hot", "cold", "fixed"]
        self.plan = {"schema": "one-click-quant.auto_quantize", "schema_version": 1,
                     "effective_bits_target": 20 / 3, "actual_effective_bits": 20 / 3,
                     "cost": {"weight_elements": 300, "weight_payload_bytes": 250},
                     "policy": {"weight_granularity": "channel", "activation_granularity": "dynamic_per_token",
                                "activation_bits": 8}, "coverage": {"complete": True, "uncertain_groups": []},
                     "module_bits": dict(zip(names, [8, 4, 8])), "excluded_modules": {"head": ["protected"]},
                     "groups": {}, "modules": {n: {"status": "searched"} for n in names}}
        for n, bit in self.plan["module_bits"].items():
            self.plan["groups"][n] = {"status": "searched", "selected_bits": bit, "module_names": [n],
                                      "allowed_bits": [4, 8], "weight_elements": 100, "scores": {"4": 1, "8": 0}}
        ops = [{"key": n, "calls": c, "communication": False, "clipped_calls": 0, "attribution_status": "matched"}
               for n, c in zip(names, [100, 1, 1])]
        profile = {"time_unit": "microseconds", "ranks": {"0": {"operators": ops}}}
        digest = write(self.root, "prof.json", profile)
        self.config = {"target": target, "windows": {"pre": {"rank": 0, "profile": "prof.json", "sha256": digest}},
                       "bundles": []}
        for n in names[:2]:
            bench = {"device": "fixture", "target": target, "layout_id": n, "gemms": [[8, 64, 32]],
                     "measurements": {p: {"kernel": [p], "compute_kernels": [p], "samples_us": [t, t]} for p, t in
                                      [("original", 30), ("8", 20), ("4", 10)]}}
            path = n + ".json"
            case = {"window": "pre", "key": n, "bench": path, "sha256": write(self.root, path, bench),
                    "layout_id": n, "gemms": bench["gemms"]}
            case.update(physical_callsite=n, mapping_log="map-" + n,
                        mapping_sha256=write(self.root, "map-" + n, {n: {"profile_sha256": digest, "rank": 0,
                            "anchor_key": n, "groups": [n], "events_per_call": 1, "evidence": "fixture",
                            "calls": ops[names.index(n)]["calls"]}}))
            self.config["bundles"].append({"groups": [n], "cases": [case]})

    def run_plan(self, risk=None):
        return solve(self.plan, self.config, self.root, "latency", risk)

    def test_matches_exhaustive_and_output_feeds_exact_targets(self):
        expected = min((100 * (10 if hot == 4 else 20) + (10 if cold == 4 else 20), hot, cold)
                       for hot, cold in itertools.product([4, 8], repeat=2)
                       if hot + cold + 8 <= 20 and [hot, cold].count(4) <= 1)
        out = self.run_plan()
        self.assertEqual(out["gemm_ilp"]["measured_selected_us"], expected[0])
        self.assertEqual(out["module_bits"], {"hot": expected[1], "cold": expected[2], "fixed": 8})
        self.assertEqual(out["gemm_ilp"]["measured_original_us"], 3030)
        self.assertEqual(out["gemm_ilp"]["measured_native_us"], 2010)
        self.assertEqual(exact_config_groups(out)["w4a8"]["targets"], ["hot"])
        self.assertEqual(out["excluded_modules"], self.plan["excluded_modules"])
        self.assertEqual(self.plan["module_bits"]["hot"], 8)

    def test_high_sensitivity_and_unobserved_group_stay_at_8(self):
        self.plan["groups"]["hot"]["scores"]["4"] = 4
        self.assertEqual(self.run_plan()["module_bits"]["hot"], 8)
        self.plan["groups"]["hot"]["scores"]["4"] = 1
        self.plan["coverage"]["uncertain_groups"] = ["hot"]
        self.assertEqual(self.run_plan()["module_bits"]["hot"], 8)

    def test_unmeasured_path_and_fusion_constraints(self):
        case = self.config["bundles"][0]["cases"][0]
        bench = json.loads((self.root / case["bench"]).read_text())
        del bench["measurements"]["4"]
        case["sha256"] = write(self.root, case["bench"], bench)
        self.assertEqual(self.run_plan()["module_bits"]["hot"], 8)
        self.config["bundles"] = [{"groups": ["hot", "cold"], "cases": [case]}]
        mapping = json.loads((self.root / case["mapping_log"]).read_bytes())
        mapping["hot"]["groups"].append("cold")
        case["mapping_sha256"] = write(self.root, case["mapping_log"], mapping)
        with self.assertRaisesRegex(ValueError, "infeasible|Infeasible"):
            self.run_plan()

    def test_prevents_double_count_and_mismatched_identity(self):
        case = self.config["bundles"][0]["cases"][0]
        self.config["bundles"][0]["cases"].append(copy.deepcopy(case))
        with self.assertRaisesRegex(ValueError, "duplicated physical callsite"):
            self.run_plan()
        self.config["bundles"][0]["cases"].pop()
        case["layout_id"] = "different"
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.run_plan()

    def test_rejects_unverified_precision_and_device(self):
        case = self.config["bundles"][0]["cases"][0]
        path = self.root / case["bench"]
        bench = json.loads(path.read_bytes())
        bench["device"] = "wrong card"
        case["sha256"] = write(self.root, path.name, bench)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.run_plan()
        bench["device"] = "fixture"
        bench["measurements"]["4"] = bench["measurements"]["original"]
        case["sha256"] = write(self.root, path.name, bench)
        with self.assertRaisesRegex(ValueError, "dispatch"):
            self.run_plan()

    def test_slow_w4_on_hot_group_and_equal_time_flops_tiebreak(self):
        case = self.config["bundles"][0]["cases"][0]
        bench = json.loads((self.root / case["bench"]).read_bytes())
        for w4time, expected in [(31, 8), (20, 4)]:
            bench["measurements"]["4"]["samples_us"] = [w4time] * 2
            case["sha256"] = write(self.root, case["bench"], bench)
            if w4time == 20:
                cold = self.config["bundles"][1]["cases"][0]
                b = json.loads((self.root / cold["bench"]).read_bytes())
                b["measurements"]["4"]["samples_us"] = [20] * 2
                cold["sha256"] = write(self.root, cold["bench"], b)
            self.assertEqual(self.run_plan()["module_bits"]["hot"], expected)

    def test_timing_separates_dispatch_probe_and_warmup(self):
        backend = MagicMock()
        events = [SimpleNamespace(name=k, device_type=SimpleNamespace(name="CUDA")) for k in ("int4_gemm", "dynamic_a8")]
        backend.profiler.profile.return_value = nullcontext(SimpleNamespace(events=lambda: events))
        backend.cuda.Event.return_value.elapsed_time.return_value = 0.02
        call = MagicMock()
        result = measure(backend, call, ["int4_gemm", "dynamic_a8"], 2, 3)
        self.assertEqual(call.call_count, 2 + 1 + 3)
        self.assertEqual(result["samples_us"], [20, 20, 20])
        self.assertEqual(result["compute_kernels"], ["int4_gemm"])
        with self.assertRaisesRegex(ValueError, "Required dispatch"):
            measure(backend, call, ["w8_gemm"], 1, 2)

    def test_cli_refuses_stale_and_existing_output(self):
        self.config["plan_sha256"] = write(self.root, "plan", self.plan)
        write(self.root, "measurements", self.config)
        cmd = [sys.executable, str(SCRIPTS / "solve_gemm_bits.py"),
               "--measurements", "measurements", "--plan", "plan", "--out", "out"]
        subprocess.run(cmd, cwd=self.root, check=True)
        self.assertNotEqual(subprocess.run(cmd, cwd=self.root, capture_output=True).returncode, 0)
        self.config["plan_sha256"] = "stale"
        write(self.root, "measurements", self.config)
        self.assertIn("different plan", subprocess.run(cmd, cwd=self.root, capture_output=True, text=True).stderr)


if __name__ == "__main__":
    unittest.main()
