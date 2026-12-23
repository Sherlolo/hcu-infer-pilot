"""Static launch parsing and role derivation; no Bash interpreter or service needed."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
from service_script import derive_script, parse_script, simulation_label


SERVICE = r'''#!/usr/bin/env bash
set -euo pipefail
ROOT='/weights cluster'
MODEL="${ROOT}/Qwen"
export HIP_VISIBLE_DEVICES=4,7
export ENABLE_CACHE=1
PORT=31009
# --model-path /irrelevant --port 3232
exec /usr/bin/python3.11 -u -m sglang.launch_server \
    --model-path "$MODEL" \
    --host 0.0.0.0 --port=$PORT \
    --tp-size 2 --kv-cache-dtype fp8_e5m2 --quantization=fp8 \
    --enable-gdn-ssm-replay \
    --speculative-algorithm NEXTN --speculative-num-steps 3  # keep this
'''


class ServiceScriptTests(unittest.TestCase):
    def test_vllm_synthetic_json_and_dotted_options(self):
        flags = """--speculative-config '{"method":"mtp","num_speculative_tokens":3,"rejection_sample_method":"synthetic","synthetic_acceptance_length":3}'"""
        dotted = ("--speculative-config.method mtp --speculative-config.num_speculative_tokens=3 "
                  "--speculative-config.rejection_sample_method synthetic "
                  "--speculative-config.synthetic_acceptance_length 3")
        for options in (flags, dotted):
            info = parse_script("vllm serve test " + options)
            self.assertIn("目标 66.67%", info["acceptance_simulation"])
            effective = dict(rejection_sample_method="synthetic", synthetic_acceptance_length=None,
                             speculative_num_draft_tokens=3)
            self.assertEqual(simulation_label(info, effective), info["acceptance_simulation"])
            with self.assertRaises(ValueError):
                simulation_label(info, dict(effective, rejection_sample_method="standard"))
        self.assertNotIn("acceptance_simulation", parse_script("vllm serve test " +
                         dotted.replace("synthetic ", "standard ")))
        with self.assertRaises(ValueError):
            parse_script("vllm serve test " + dotted + " --speculative-config.num_speculative_tokens 2")
        with self.assertRaises(ValueError):
            parse_script("vllm serve test " + dotted[:-1] + "9")
        self.assertIn("模拟接受率", simulation_label(parse_script("vllm serve test"), effective))

    def test_vllm_runtime_rates_use_unconditional_survival_probabilities(self):
        info = parse_script("vllm serve test")
        effective = dict(rejection_sample_method="synthetic", synthetic_acceptance_rates=[.9, .6, .3],
                         speculative_num_draft_tokens=3)
        self.assertIn("目标 60.00%，长度 2.8", simulation_label(info, effective))
        for rates in ([1., 0.], [.7, 1., 0.], [1.1, 1., 0.], [1., 1., -1.]):
            with self.subTest(rates=rates), self.assertRaises(ValueError):
                simulation_label(info, dict(effective, synthetic_acceptance_rates=rates))

    def test_acceptance_simulation_requires_a_live_sglang_setting(self):
        command = "sglang serve test --speculative-algorithm DSPARK --speculative-dspark-block-size 5"
        env = "SGLANG_SIMULATE_ACC_LEN=5 SGLANG_SIMULATE_ACC_METHOD=match-expected"
        for prefix in ("", "# export "+env+"\n", env+"\n",
                       "export "+env+"\nSGLANG_SIMULATE_ACC_LEN=0\n"):
            self.assertNotIn("acceptance_simulation",parse_script(prefix+command))
        for prefix in ("export "+env+"\n", "exec env "+env+" "):
            self.assertEqual(parse_script(prefix+command)["acceptance_simulation"],"模拟接受率（目标猜 5 中 4）")
        self.assertEqual(parse_script("export SGLANG_SIMULATE_ACC_LEN=3\n"+command)["acceptance_simulation"],"模拟接受率")
        self.assertNotIn("acceptance_simulation",parse_script("export "+env+"\nvllm serve test"))

    def test_hcu_cookbook_launcher(self):
        text=SERVICE.replace("sglang.launch_server","hcu_sglang.launch_server")
        self.assertEqual(parse_script(text),parse_script(SERVICE))
        self.assertEqual(parse_script(derive_script(text,"Decode"))["backend"],"fake")

    def test_export_quotes_aliases_and_comments(self):
        info = parse_script(SERVICE)
        self.assertEqual(info["framework"], "sglang")
        self.assertEqual(info["model"], "/weights cluster/Qwen")
        self.assertEqual((info["host"], info["port"], info["tp"]), ("0.0.0.0", 31009, 2))
        self.assertEqual(info["devices"], "4,7")
        self.assertEqual((info["role"], info["backend"]), ("IFB", ""))
        self.assertEqual((info["quantization"], info["kv_cache_dtype"]), ("fp8", "fp8_e5m2"))
        self.assertEqual(derive_script(SERVICE, "IFB"), SERVICE)

    def test_derive_stages_preserves_settings(self):
        for kind, backend in (("Prefill", "mooncake_tcp"), ("Decode", "fake")):
            stage = derive_script(SERVICE, kind)
            self.assertIn('export HIP_VISIBLE_DEVICES=4,7', stage)
            self.assertIn('--model-path "$MODEL"', stage)
            self.assertIn('--speculative-num-steps 3', stage)
            self.assertIn("# keep this", stage)
            self.assertIn("--disaggregation-mode " + kind.lower(), stage)
            info = parse_script(stage)
            self.assertEqual((info["role"], info["backend"]), (kind, backend))
            self.assertEqual(derive_script(stage, kind), stage)
            self.assertNotIn("--enable-gdn-ssm-replay", stage)
            if kind == "Prefill":
                self.assertEqual(info["bootstrap_port"], 31130)
            else:
                self.assertIsNone(info["bootstrap_port"])

    def test_ulimit_numeric_preamble_preserved(self):
        preamble = "ulimit -c 0\nulimit -s 67108864\nulimit -Sn 65536\n"
        for kind in ("IFB", "Prefill", "Decode"):
            stage = derive_script(preamble + SERVICE, kind)
            self.assertTrue(stage.startswith(preamble))
            self.assertEqual(parse_script(stage)["role"], kind)
        for limit in ("ulimit -c unlimited", "ulimit -c 0 extra", "ulimit -s $(id)", "ulimit -a"):
            with self.assertRaises(ValueError):
                parse_script(limit + "\nsglang serve model")

    def test_overrides_replaced_exactly_once(self):
        source = ("CUDA_VISIBLE_DEVICES=0,1 sglang serve /model --port 65535 --tp 2 "
                  "--disaggregation-mode=null --disaggregation-transfer-backend old "
                  "--disaggregation-bootstrap-port 22222 --enable-gdn-ssm-replay # tail")
        stage = derive_script(source, "Prefill")
        self.assertEqual(parse_script(stage)["bootstrap_port"], 65414)
        self.assertEqual(stage.count("--disaggregation-mode"), 1)
        self.assertNotIn("22222", stage)
        decoder = derive_script(source, "Decode")
        self.assertNotIn("--enable-gdn-ssm-replay", decoder)
        self.assertIn("fake # tail", decoder)
        self.assertEqual(parse_script(decoder)["devices"], "0,1")

    def test_vllm_existing_connector(self):
        kv = """'{"kv_connector":"DecodeBenchConnector", "kv_role":"kv_both"}'"""
        for entry in ("vllm serve model-name", "python -m vllm.entrypoints.openai.api_server --model model-name"):
            source = ("KV=" + kv + "\nexec env ROCR_VISIBLE_DEVICES=2,3 " + entry
                      + ' --tensor-parallel-size 2 --kv-transfer-config "$KV"')
            info = parse_script(source)
            self.assertEqual(info["framework"], "vllm")
            self.assertEqual(info["tp"], 2)
            self.assertEqual((info["role"], info["backend"]), ("Decode", "DecodeBenchConnector"))
            self.assertEqual(info["devices"], "2,3")
            self.assertEqual(derive_script(source, "Decode"), source)
        for stage in ("Prefill", "Decode"):
            with self.assertRaises(ValueError):
                derive_script("vllm serve /models/qwen", stage)
        multi = """vllm serve x --kv-transfer-config '{
            "kv_connector": "DecodeBenchConnector",
            "kv_role": "kv_consumer"
        }'"""
        self.assertEqual(parse_script(multi)["role"], "Decode")

    def test_single_quotes_and_crlf(self):
        raw = "sglang serve \\\r\n --model-path '/dir/$X#2' --tp=2\r\n"
        info = parse_script(raw)
        self.assertEqual(info["model"], "/dir/$X#2")
        self.assertEqual(info["devices"], "")
        self.assertEqual(info["tp"], 2)
        self.assertEqual(parse_script(derive_script(raw, "Decode"))["role"], "Decode")

    def test_no_execution_and_fail_closed(self):
        bad = [
            "", "# just comments", "source settings; sglang serve model",
            "python -m another.server --model model", "python -c 'print(42)'",
            "sglang serve x; echo done", "sglang serve x && echo done",
            "sglang serve x &", "sglang serve x | tee server.log",
            "sglang serve x >/tmp/file", "sglang serve x\nsglang serve y",
            "sglang serve $(id)", 'sglang serve "`id`"', "sglang serve $UNKNOWN",
            "sglang serve --model-path ${MODEL:-default}", "sglang serve 'unterminated",
            "sglang serve x --tp 2 --tensor-parallel-size 2", "sglang serve x --tp 0",
            "sglang serve x --port 99999", "sglang serve x --config a.yaml",
            "sglang serve x --port 20000 --disaggregation-bootstrap-port 20000",
            "sglang serve x --disaggregation-mode disagg", "sglang serve x --nnodes 2",
            "vllm serve x --kv-transfer-config not-json",
            """vllm serve x --kv-transfer-config '{"kv_connector":"DecodeBenchConnector","kv_role":"kv_producer"}'""",
            "export HIP_VISIBLE_DEVICES=2\nCUDA_VISIBLE_DEVICES=3 sglang serve x",
        ]
        with patch("subprocess.Popen") as popen, patch("os.system") as system:
            for script in bad:
                with self.subTest(script=script), self.assertRaises(ValueError):
                    parse_script(script)
            popen.assert_not_called()
            system.assert_not_called()

    def test_cannot_convert_non_ifb_or_unknown_role(self):
        with self.assertRaises(ValueError):
            derive_script("sglang serve x --disaggregation-mode decode", "Prefill")
        with self.assertRaises(ValueError):
            derive_script("sglang serve x", "other")


if __name__ == "__main__":
    unittest.main()
