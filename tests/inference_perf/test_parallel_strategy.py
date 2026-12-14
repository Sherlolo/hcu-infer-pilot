"""Attention and expert groups are independently partitioned from the TP world."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
from parallel_strategy import format_parallel, model_evidence
from service_probe import annotate, preflight
from service_script import parse_script


class ParallelStrategyTests(unittest.TestCase):
    def strategy(self, **effective):
        return format_parallel({"tp": 8}, {"effective": effective})

    def test_split_attention_and_moe_from_full_tp(self):
        self.assertEqual(self.strategy(tp_size=8, dp_size=1, enable_dp_attention=True,
                                       attn_dp_size=4, ep_size=8), "dp4/tp2 + ep8")
        self.assertEqual(self.strategy(tp_size=8, dp_size=1, attn_dp_size=8,
                                       ep_size=8), "dp8/tp1 + ep8")
        self.assertEqual(self.strategy(tp_size=8, attn_dp_size=4, moe_ep_size=2,
                                       moe_dp_size=2), "dp4/tp2 + ep2/tp2/dp2")

    def test_legacy_attention_dp_and_regular_replicas(self):
        self.assertEqual(self.strategy(enable_dp_attention=True, dp_size=4, ep_size=8),
                         "dp4/tp2 + ep8")
        self.assertEqual(self.strategy(enable_dp_attention=False, dp_size=4, ep_size=8),
                         "tp8 + ep8（副本4）")
        self.assertEqual(self.strategy(attn_dp_size=2, attn_cp_size=2, dp_size=3,
                                       pp_size=2, ep_size=8), "dp2/tp2/cp2 + ep8（pp2，副本3）")

    def test_dense_moe_without_expert_sharding_and_unknown(self):
        self.assertEqual(self.strategy(tp_size=2, ep_size=1, model_type="qwen3_5_text"),
                         "tp2")
        self.assertEqual(self.strategy(tp_size=8, attn_dp_size=4, ep_size=1,
                                       model_type="qwen3_5_text"), "dp4/tp2")
        self.assertEqual(self.strategy(tp_size=8, attn_dp_size=1, ep_size=8,
                                       moe_dp_size=1, num_experts=256), "tp8 + ep8")
        self.assertEqual(self.strategy(tp_size=1, ep_size=1, num_experts=256),
                         "tp1 + ep1")
        self.assertEqual(self.strategy(tp_size=2, ep_size=1, model_type="qwen4_moe_text"),
                         "tp2 + ep1/tp2")
        self.assertEqual(self.strategy(tp_size=2, ep_size=1), "tp2 + MoE 待核")

    def test_invalid_groups_are_not_rounded(self):
        for size in (3, 0, False):
            with self.subTest(size=size):
                result = self.strategy(attn_dp_size=size, ep_size=size, num_experts=256)
                self.assertIn("待核", result.split(" + ")[0])
                self.assertIn("待核", result.split(" + ")[1])

    def test_explicit_local_path_and_minimum_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            info = dict(model=folder)
            cfg = dict(model_path=folder)
            config = Path(folder) / "config.json"
            self.assertEqual(model_evidence(info, cfg), {})
            config.write_text('{"model_type":"qwen3_5_text","token":"omit"}', encoding="utf8")
            self.assertEqual(model_evidence(info, cfg), {"model_type": "qwen3_5_text"})
            config.write_text(json.dumps(dict(model_type="other", text_config=dict(
                model_type="deepseek_v41_text", n_routed_experts=384, extra="omit"))), encoding="utf8")
            self.assertEqual(model_evidence(info, cfg), dict(model_type="deepseek_v41_text", num_experts=384))
            with patch.object(Path, "read_text", side_effect=AssertionError("unexpected access")):
                self.assertEqual(model_evidence(info, dict(model_path="/untrusted/path")), {})
                report = dict(cfg, effective=dict(tp_size=2, model_type="qwen3_5_text"))
                self.assertEqual(format_parallel(info, report), "tp2")

    def test_online_probe_records_evidence_for_offline_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder).as_posix()
            (Path(folder) / "config.json").write_text(json.dumps(dict(
                text_config=dict(model_type="qwen4_moe_text", num_experts=256))), encoding="utf8")
            info = parse_script(f'sglang serve "{path}" --tp 2 --disaggregation-mode decode '
                                '--disaggregation-transfer-backend fake')
            cfg = dict(model_path=path, context_length=4096, disaggregation_mode="decode",
                       disaggregation_transfer_backend="fake", ep_size=1, tp_size=2)
            with patch("service_probe.http", side_effect=[cfg, {"data": [{"id": path}]}]):
                report = preflight(info, "http://localhost", "Decode", 128, 8, "first-token")
        self.assertEqual(report["effective"]["num_experts"], 256)
        self.assertEqual(report["effective"]["ep_size"], 1)
        self.assertEqual(annotate({}, info, report)["parallel"], "tp2 + ep1/tp2")

    def test_vllm_runtime_width_and_replicas_are_preserved(self):
        info = parse_script("vllm serve test --tensor-parallel-size 2")
        cfg = dict(vllm_config=dict(model_config=dict(model="test", max_model_len=2048),
                                   parallel_config=dict(tensor_parallel_size=2,
                                                        pipeline_parallel_size=3, data_parallel_size=2)))
        with patch("service_probe.http", side_effect=[cfg, {"data": [{"id": "test"}]}]), \
             patch("service_probe.generation_check", return_value={}):
            report = preflight(info, "http://localhost", "IFB", 128, 8, "first-token")
        self.assertEqual(format_parallel(info, report), "tp2 + MoE 待核（pp3，副本2）")


if __name__ == "__main__":
    unittest.main()
