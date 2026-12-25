import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "skills/one-click-quant/scripts"
sys.path.insert(0, str(SCRIPTS))
import plan_to_scheme
import report_quant_coverage as coverage
import score_trace_kl as kl


class SearchTests(unittest.TestCase):
    def test_exact_plan_keeps_minority_and_protected_module(self):
        bits = {"layers.0.mlp.up_proj": 4, "layers.1.mlp.up_proj": 4, "layers.2.mlp.up_proj": 8}
        plan = {"schema": "one-click-quant.auto_quantize", "schema_version": 1,
                "coverage": {"complete": True},
                "modules": {name: {"status": "searched"} for name in bits},
                "module_bits": bits, "excluded_modules": {"head": ["source.ignore"]},
                "policy": {"weight_granularity": "channel", "activation_bits": 8,
                           "activation_granularity": "dynamic_per_token"}}
        groups = plan_to_scheme.exact_config_groups(plan)
        self.assertEqual(groups["w8a8"]["targets"], ["layers.2.mlp.up_proj"])
        self.assertEqual(groups["w4a8"]["targets"], sorted(bits)[:2])
        self.assertEqual(groups["w4a8"]["input_activations"]["strategy"], "token")
        plan["excluded_modules"]["layers.2.mlp.up_proj"] = ["source.ignore"]
        with self.assertRaises(ValueError):
            plan_to_scheme.exact_config_groups(plan)

    def test_coverage_distinguishes_lookup_projection_and_packed_byte(self):
        names = ["head.weight", "mtp.0.markov_head.head.weight", "mtp.0.markov_head.embed.weight",
                 "layers.2.ffn.shared_experts.w2.weight", "layers.2.ffn.experts.3.w2.weight"]
        self.assertEqual([coverage.classify_role(n) for n in names],
                         ["lm_head", "markov_head", "markov_embed", "shared_expert", "routed_expert"])
        rows, _, _ = coverage.build_rows({names[0]: "BF16"}, {names[0]: "I8"}, [],
                                         {names[0]: [16, 32]}, {names[0]: [16, 16]})
        self.assertEqual(rows[0]["src_numel"], 512)
        self.assertEqual(rows[0]["artifact_precision"], "INT4-packed")

    def test_plan_check_rejects_wrong_or_missing_storage(self):
        plan = {"schema": "one-click-quant.auto_quantize", "module_bits": {"lm_head": 8, "up": 4}}
        rows = [{"key": "up.weight", "artifact_precision": "INT4-packed"},
                {"key": "head.weight", "artifact_precision": "INT8"}]
        check = coverage.verify_planned_weights
        self.assertEqual(check(rows, plan, {"lm_head": ["head.weight"]}), [])
        self.assertTrue(check(rows, plan, {}))
        self.assertTrue(check(rows, plan, {"lm_head": ["up.weight"]}))

    def test_sglang_cache_and_score(self):
        # Teacher and candidate top IDs differ. Gathering the candidate's own top IDs
        # or dropping the residual bucket gives a different result.
        def request(url, payload=None):
            teacher = "teacher" in url
            prob = [0.5, 0.3, 0.2] if teacher else [0.2, 0.3, 0.5]
            if payload is None:
                return {"model_path": "bf" if teacher else "q"}
            ids = payload["input_ids"][payload["logprob_start_len"]:]
            if "top_logprobs_num" in payload:
                field, selected = "input_top_logprobs", [0, 1]
            else:
                field, selected = "input_token_ids_logprobs", payload["token_ids_logprob"]
            return {"meta_info": {"input_token_logprobs": [[None, i, None] for i in ids],
                                  field: [None] + [[[math.log(prob[i]), i, None] for i in selected]
                                                   for _ in ids[1:]]}}

        with tempfile.TemporaryDirectory() as tmp, patch.object(kl, "request_json", request):
            source, cache = Path(tmp, "traces"), Path(tmp, "cache")
            source.write_text('{"token_ids":[2,0,1,0],"score_start":2}\n'
                              '{"token_ids":[1,2],"score_start":1}\n')
            common = ["--traces", str(source), "--cache", str(cache), "--top-k", "2",
                      "--teacher-id", "bf-rev", "--teacher-model", "bf", "--protocol-id", "proto",
                      "--block-size", "1"]

            def run(mode, endpoint, name):
                with patch.object(sys, "argv", ["kl", mode, "--endpoint", endpoint,
                                               "--served-model", name] + common):
                    result = io.StringIO()
                    with contextlib.redirect_stdout(result):
                        kl.main()
                    return result.getvalue()
            run("teacher", "http://teacher", "bf")
            self.assertAlmostEqual(json.loads(run("score", "http://teacher", "bf"))["mean_kl"], 0)
            scores = json.loads(run("score", "http://candidate", "q"))
            self.assertAlmostEqual(scores["mean_kl"], 0.3 * math.log(2.5))
            self.assertEqual(scores["tokens"], 3)
            source.write_text('{"token_ids":[1,2],"score_start":1}\n')
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run("score", "http://candidate", "q")

    def test_vllm_sparse_gathers_per_position_in_one_prefill(self):
        params_type = type("Params", (SimpleNamespace,), {"__struct_fields__": ("prompt_logprob_token_ids",)})
        calls = []
        def generate(prompts, sampling_params, use_tqdm):
            calls.append((prompts, sampling_params))
            return [SimpleNamespace(prompt_token_ids=[2, 1, 0, 2],
                                    prompt_token_id_logprobs=[[-1, -3], [-2, -1]])]
        engine = SimpleNamespace(generate=generate)
        args = SimpleNamespace(engine_options="{}", served_model="q", top_k=2, probe_k=2, vllm_compat=False)
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(LLM=lambda **kw: engine, SamplingParams=params_type)}):
            rows = list(kl.vllm_reader(args)([2, 1, 0, 2], 2, [[(0, -1), (1, -3)], [(2, -2), (0, -1)]]))
        self.assertEqual(rows, [{0: -1, 1: -3}, {2: -2, 0: -1}])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1].prompt_logprob_start, 1)
        self.assertEqual(calls[0][1].prompt_logprob_token_ids, [[0, 1], [2, 0]])

    def test_vllm_rescores_missing_teacher_id_at_same_prefix(self):
        calls = []
        class Engine:
            def __init__(self, **kwargs):
                pass

            def generate(self, prompts, sampling_params, use_tqdm):
                outputs = []
                for prompt in prompts:
                    ids = prompt["prompt_token_ids"]
                    calls.append((ids, sampling_params.prompt_logprobs))
                    rows = [None]
                    for j, token in enumerate(ids[1:], start=1):
                        p = [0.2, 0.3, 0.5] if ids[j-1] == 0 else [0.1, 0.3, 0.6]
                        present = {token, 2} if sampling_params.prompt_logprobs else {token}
                        rows.append({i: SimpleNamespace(logprob=math.log(p[i])) for i in present})
                    outputs.append(SimpleNamespace(prompt_token_ids=ids, prompt_logprobs=rows))
                return outputs

        args = SimpleNamespace(engine_options="{}", served_model="q", top_k=1, probe_k=1)
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(LLM=Engine, SamplingParams=SimpleNamespace)}):
            read = kl.vllm_reader(args)
            results = list(read([1, 0, 2], 1, [[(1, -1)], [(0, -1)]]))
        self.assertEqual(results, [{1: math.log(0.3)}, {0: math.log(0.2)}])
        self.assertIn(([1, 1], 0), calls)
        self.assertIn(([1, 0, 0], 0), calls)


if __name__ == "__main__":
    unittest.main()
