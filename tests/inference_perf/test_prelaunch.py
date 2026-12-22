import sys
import os
import io
import json
import shlex
from contextlib import redirect_stderr, redirect_stdout
import signal
import subprocess
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills"/"inference-perf-run"/"scripts"))
from bench_stage import allocation_dtype, allocation_info, measure
from run_suite import check_free, sharing_limit, stop_owned, arguments, stage_plan, selected_devices, run
from service_probe import annotate,valid_probe,generation_check
from run_suite import cache_note,configured,plan_digest,record_hardware
from service_probe import draft_label,preflight
from service_script import parse_script
import prefix_probe


class Prelaunch(unittest.TestCase):
    def test_explicit_mooncake_derivation_and_supplied_script_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            script.write_text("sglang serve model-x --tp 2\n")
            choice=["--sglang-pd-backend","mooncake"]
            default=arguments([str(script)])
            ordinary=stage_plan(default)
            self.assertNotIn("sglang_pd_backend",configured(default,ordinary))
            self.assertEqual(ordinary["Decode"]["info"]["backend"],"fake")
            self.assertEqual(ordinary["Prefill"]["info"]["role"],"IFB")
            digest=plan_digest(default,ordinary,{})
            del default.sglang_pd_backend
            self.assertEqual(digest,plan_digest(default,ordinary,{}))
            args=arguments([str(script),*choice])
            plan=stage_plan(args)
            self.assertEqual(configured(args,plan)["sglang_pd_backend"],"mooncake")
            self.assertEqual(plan["IFB"],ordinary["IFB"])
            self.assertEqual(plan["Prefill"]["method"],"dedicated")
            self.assertEqual(plan_digest(args,plan,{}),plan_digest(arguments([str(script),*choice]),plan,{}))
            self.assertNotEqual(plan_digest(args,plan,{}),plan_digest(default,plan,{}))
            for kind in ("Prefill","Decode"):
                with self.subTest(kind=kind):
                    entry=plan[kind]
                    self.assertEqual((entry["info"]["role"],entry["info"]["backend"]),(kind,"mooncake"))
                    supplied=Path(tmp)/"dedicated.sh"
                    supplied.write_text(entry["script"])
                    cli=[str(script),"--stages",kind,"--"+kind.lower()+"-script",str(supplied),*choice]
                    self.assertEqual(stage_plan(arguments(cli))[kind],entry)
                    self.assertEqual(stage_plan(arguments([str(supplied),*choice]))[kind],entry)
                    if kind=="Decode":
                        with self.assertRaises(ValueError):
                            stage_plan(arguments([str(supplied)]))
                    supplied.write_text(entry["script"].replace("mooncake","fake"))
                    with self.assertRaisesRegex(ValueError,"sglang-pd-backend"):
                        stage_plan(arguments(cli))
            for other in (["--stages","IFB"],["--stages","Prefill","--prefill-mode","first-token"]):
                with self.assertRaisesRegex(ValueError,"sglang-pd-backend"):
                    stage_plan(arguments([str(script),*choice,*other]))
            script.write_text("vllm serve model-x\n")
            with self.assertRaises(ValueError):
                stage_plan(arguments([str(script),*choice]))

    def test_vllm_json_sections_and_matched_context(self):
        info=parse_script("vllm serve model-x --tensor-parallel-size 2")
        cfg=dict(model_config=json.dumps(dict(model="model-x",served_model_name=["alias-x"],max_model_len=8192)),
                 parallel_config=json.dumps(dict(tensor_parallel_size=2,pipeline_parallel_size=1)),
                 speculative_config=json.dumps(dict(method="mtp",num_speculative_tokens=3)))
        entries=[dict(id="other",max_model_len=16),dict(id="alias-x",max_model_len=136)]
        for stage,osl in (("IFB",8),("Prefill",1),("Decode",8)):
            kv=dict(kv_connector="DecodeBenchConnector",kv_role="kv_consumer")
            cfg["kv_transfer_config"]=json.dumps(kv) if stage=="Decode" else None
            response=dict(vllm_config=json.dumps(cfg),vllm_version="test")
            with self.subTest(stage=stage), patch("service_probe.http",side_effect=[response,dict(data=entries)]), \
                 patch("service_probe.generation_check",return_value={}) as probe:
                report=preflight(info,"http://localhost",stage,128,osl,"first-token")
                self.assertEqual(report["effective"]["tp_size"],2)
                self.assertEqual(report["effective"]["speculative_algorithm"],"mtp")
                self.assertEqual(report["effective"]["speculative_num_draft_tokens"],3)
                self.assertEqual(report["fake_decode"],stage=="Decode")
                if stage=="Decode":
                    probe.assert_not_called()
                else:
                    probe.assert_called_once_with("http://localhost","alias-x")
            with self.subTest(short=stage), patch("service_probe.http",side_effect=[response,dict(data=entries)]), \
                 patch("service_probe.generation_check",side_effect=AssertionError("late rejection")):
                with self.assertRaisesRegex(ValueError,"insufficient context"):
                    preflight(info,"http://localhost",stage,137-osl,osl,"first-token")

    def test_vllm_invalid_json_sections_rejected(self):
        info=parse_script("vllm serve model-x --tp 2")
        cfg=dict(model_config=dict(model="model-x",max_model_len=8192))
        bad=[("model_config","[]"),("parallel_config","not-json"),("parallel_config","[1]"),
             ("parallel_config",'{"tensor_parallel_size":4}'),("speculative_config","true"),
             ("kv_transfer_config","[]")]
        for field,value in bad:
            response=dict(vllm_config=dict(cfg, **{field:value}))
            with self.subTest(field=field,value=value), \
                 patch("service_probe.http",side_effect=[response,{"data":[{"id":"model-x"}]}]), \
                 patch("service_probe.generation_check",side_effect=AssertionError("late rejection")):
                with self.assertRaises(ValueError):
                    preflight(info,"http://localhost","IFB",128,8,"first-token")

    def test_vllm_runtime_synthetic_sampling(self):
        configured = dict(method="mtp", rejection_sample_method="synthetic",
                          num_speculative_tokens=3, synthetic_acceptance_length=3)
        info = parse_script("vllm serve test --speculative-config '" + json.dumps(configured) + "'")
        spec = dict(method="mtp", rejection_sample_method="synthetic", num_speculative_tokens=3,
                    synthetic_acceptance_length=None, synthetic_acceptance_rates=[1., 1., 0.])
        cfg = dict(model_config=dict(model="test", max_model_len=8192),
                   kv_transfer_config=dict(kv_connector="DecodeBenchConnector", kv_role="kv_both"))

        def probe(settings):
            response = dict(vllm_config=dict(cfg, speculative_config=json.dumps(settings)))
            with patch("service_probe.http", side_effect=[response, {"data":[{"id":"test"}]}]):
                return preflight(info, "http://localhost", "Decode", 128, 8, "first-token")

        report = probe(spec)
        self.assertEqual(report["effective"]["rejection_sample_method"], "synthetic")
        self.assertIn("目标 66.67%", report["acceptance_simulation"])
        for invalid in (None, dict(spec, rejection_sample_method="standard"), dict(spec, num_speculative_tokens=2),
                        dict(spec, synthetic_acceptance_rates=[1., 0., 0.])):
            with self.subTest(spec=invalid), self.assertRaises(ValueError):
                probe(invalid)

    def test_vllm_preview_requires_decode_bench_connector(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            script.write_text("vllm serve model-x\n")
            decode=Path(tmp)/"decode.sh"
            for connector in ("NixlConnector","DecodeBenchConnector"):
                kv=json.dumps(dict(kv_connector=connector,kv_role="kv_consumer"))
                decode.write_text(f"vllm serve model-x --kv-transfer-config '{kv}'\n")
                for flags in ([str(decode)],[str(script),"--decode-script",str(decode)]):
                    with self.subTest(connector=connector,flags=flags):
                        args=arguments([*flags,"--plan"])
                        if connector=="DecodeBenchConnector":
                            self.assertEqual(stage_plan(args)["Decode"]["info"]["backend"],connector)
                        else:
                            with self.assertRaisesRegex(ValueError,"DecodeBenchConnector"):
                                stage_plan(args)

    def test_deployment_configuration_from_plan(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,PERF_SUPERNODE="no"):
            script=Path(tmp)/"test.sh"
            script.write_text("sglang serve /models/Model-MTP --tp 2 --speculative-algorithm NEXTN "
                              "--speculative-num-steps 3 --speculative-eagle-topk=1 --speculative-num-draft-tokens 4\n")
            args=arguments([str(script),"--name","nightly"])
            plan=stage_plan(args)
            cfg=configured(args,plan)
            self.assertEqual(cfg["supernode"],"否")
            self.assertIn("Model-MTP",cfg["model"])
            self.assertEqual(arguments([str(script),"--supernode","yes"]).supernode,"是")
            for scheduled in plan.values():
                self.assertEqual(draft_label(scheduled["info"],{},{}),"NEXTN 3/1/4（脚本，生效待确认）")
            sample=dict(card_model="BW1100",card_memory=None,cards=[dict(vram_total_mib=98123)]*2)
            with patch("run_suite.shutil.which",return_value="hy-smi"),patch("hardware_info.probe",return_value=sample):
                record_hardware(plan,cfg)
            self.assertEqual((cfg["card_model"],cfg["card_memory"]),("BW1100","98123 MiB"))

    def test_missing_algorithm_is_not_disabled(self):
        self.assertEqual(draft_label({}, {}, {}),"待确认")
        self.assertEqual(draft_label({}, {"speculative_algorithm":None}, {}),"未启用")
        self.assertIn("算法待确认",draft_label({}, {}, {"spec_num_proposed_drafts":12}))
        self.assertEqual(draft_label({"framework":"vllm"},{"speculative_algorithm":"mtp",
                         "speculative_num_draft_tokens":3},{}),"mtp（草稿 3）")

    def test_cache_scope_in_delivery(self):
        cases=[dict(concurrency=c,cache_fraction=f) for c,f in [(1,0),(3,0),(5,0.5)]]
        self.assertEqual(cache_note(cases[:2]),"缓存命中率0%")
        self.assertEqual(cache_note(cases),"缓存命中率0% 至 50%（最高值在 C=5）")
        cases[0].pop("cache_fraction")
        self.assertIn("另有 1 档未确认",cache_note(cases))
        self.assertEqual(cache_note(cases[:1]),"缓存命中率未确认")

    def preview_args(self,script,*flags):
        stream=io.StringIO()
        with redirect_stdout(stream):
            run(arguments([str(script),"--plan",*flags]))
        output=stream.getvalue()
        plan=json.loads(output[output.index("{"):])
        argv=shlex.split(plan["run_command"])[3:]
        self.assertNotIn("--plan",argv)
        self.assertEqual(argv[-2:],["--expect-plan",plan["plan_id"]])
        return argv

    def test_reviewed_command_rejects_changes_before_launch(self):
        with tempfile.TemporaryDirectory() as temp, patch("run_suite.record_hardware",side_effect=AssertionError("hardware accessed")):
            script=Path(temp)/"my serve.sh"
            script.write_text("sglang serve model --tp 2\n")
            cmd=self.preview_args(script,"--stages","Prefill,Decode","--concurrency","1,3,5")
            for change in (["--name","model"],["--input-len","8192"],["--prefill-mode","dedicated"]):
                with self.assertRaisesRegex(ValueError,"plan mismatch"):
                    run(arguments(cmd+change))
            script.write_text("sglang serve model --tp 2 --port 31045\n")
            with self.assertRaisesRegex(ValueError,"plan mismatch"):
                run(arguments(cmd))

    def test_reviewed_command_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            script=Path(temp)/"a b.sh"
            script.write_text("sglang serve model --tp 2\n")
            cmd=self.preview_args(script,"--note","this is a test")
            with patch("run_suite.record_hardware",side_effect=RuntimeError("digest matched")), \
                 patch("run_suite.importlib.util.find_spec",return_value=True):
                with self.assertRaisesRegex(RuntimeError,"digest matched"):
                    run(arguments(cmd))

    def test_grid_flags_preserve_the_stage_scope_and_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            for framework in ("sglang","vllm"):
                script.write_text(f"{framework} serve /models/demo --tp 2\n")
                normal=["IFB","Prefill","Decode"] if framework=="sglang" else ["IFB","Prefill"]
                for flags, stages, levels in (
                    (["--max-concurrency","15"],normal,[1,2,4,8,12]),
                    (["--concurrency","1,3,6"],["IFB"],[1,3,6]),
                    (["--concurrency","12","--stages","IFB,Prefill"],["IFB","Prefill"],[12]),
                ):
                    with self.subTest(framework=framework,flags=flags):
                        stream=io.StringIO()
                        with redirect_stdout(stream):
                            run(arguments([str(script),"--plan",*flags]))
                        output=stream.getvalue()
                        plan=json.loads(output[output.index("{"):])
                        self.assertEqual(list(plan["stages"]),stages)
                        self.assertTrue(all(s["concurrency"]==levels for s in plan["stages"].values()))
                        self.assertEqual(plan["preview"]["total_requests"],5*sum(levels)*len(stages))
                        self.assertFalse(plan["preview"]["adaptive"])

    def test_controlled_prefill_is_opt_in_and_bound_to_the_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            script.write_text("sglang serve /models/demo --tp 2\n")
            default=arguments([str(script),"--plan"])
            standard=stage_plan(default)
            self.assertEqual(standard["Prefill"]["method"],"first-token")
            self.assertNotIn("prefill_cache_hit_rate",configured(default,standard))
            for rate in ("0","0.90","0.999"):
                with self.subTest(rate=rate):
                    opts=arguments([str(script),"--prefill-cache-hit-rate",rate,"--plan"])
                    self.assertEqual(opts.prefill_mode,"dedicated")
                    stream=io.StringIO()
                    with redirect_stdout(stream):
                        run(opts)
                    output=stream.getvalue()
                    plan=json.loads(output[output.index("{"):])
                    self.assertEqual(plan["config"]["prefill_cache_hit_rate"],float(rate))
                    self.assertEqual(plan["preview"]["prefill_method"],"dedicated")
                    self.assertEqual(plan["stages"]["Prefill"]["concurrency"],
                                     [1,2,4,8,12,16,20,24,28,32])
                    launches=plan["config"]["launch_command"]
                    self.assertIn("--disaggregation-mode prefill",launches["Prefill"])
                    for s in ("IFB","Decode"):
                        self.assertEqual(launches[s],standard[s]["script"])
                    cmd=shlex.split(plan["run_command"])[3:]
                    cmd[cmd.index("--prefill-cache-hit-rate")+1]="0.4"
                    with self.assertRaisesRegex(ValueError,"plan mismatch"):
                        run(arguments(cmd))

    def test_explicit_online_target_uses_unmodified_regular_service(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            original="sglang serve /models/demo --tp 2 --port 31045\n"
            script.write_text(original)
            flags=["--stages","Prefill","--prefill-mode","first-token","--prefill-cache-hit-rate","0.90"]
            args=arguments([str(script),*flags,"--plan"])
            entry=stage_plan(args)["Prefill"]
            self.assertEqual((entry["info"]["role"],entry["method"]),("IFB","first-token"))
            stream=io.StringIO()
            with redirect_stdout(stream):
                run(args)
            output=stream.getvalue()
            plan=json.loads(output[output.index("{"):])
            self.assertEqual(list(plan["stages"]),["Prefill"])
            self.assertEqual(plan["config"]["launch_command"],{"Prefill":original})
            self.assertEqual(plan["config"]["prefill_cache_hit_rate"],.9)
            self.assertEqual(plan["config"]["prefill_output_len"],1)
            self.assertEqual(plan["preview"]["prefill_method"],"first-token")
            self.assertEqual(plan["preview"]["total_requests"],735)
            self.assertNotIn("sglang_pd_backend",plan["config"])
            cmd=shlex.split(plan["run_command"])[3:]
            cmd[cmd.index("first-token")]="dedicated"
            with self.assertRaisesRegex(ValueError,"plan mismatch"):
                run(arguments(cmd))

    def test_online_prefill_rejects_dedicated_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            script.write_text("sglang serve /models/demo\n")
            dedicated=Path(tmp)/"dedicated.sh"
            dedicated.write_text("sglang serve /models/demo --disaggregation-mode prefill "
                                 "--disaggregation-transfer-backend mooncake_tcp\n")
            flags=["--stages","Prefill"]
            target=["--prefill-cache-hit-rate","0.90"]
            self.assertEqual(stage_plan(arguments([str(script),*flags,*target]))["Prefill"]["method"],"dedicated")
            self.assertEqual(stage_plan(arguments([str(dedicated)]))["Prefill"]["method"],"dedicated")
            for rate in ([],target):
                for base,extra in ((dedicated,[]),(script,["--prefill-script",str(dedicated)]),
                                   (script,["--sglang-pd-backend","mooncake"])):
                    opts=arguments([str(base),*flags,"--prefill-mode=first-token",*rate,*extra])
                    with self.subTest(base=base,rate=rate,extra=extra), self.assertRaisesRegex(ValueError,"first-token"):
                        stage_plan(opts)

    def test_controlled_prefill_refuses_invalid_rates_and_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            for bad in ("-0.1","1","90","nan","inf","bad"):
                with self.subTest(rate=bad), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    arguments([str(script),"--prefill-cache-hit-rate",bad])
            for framework,extra in (("sglang",["--stages","IFB,Decode"]),
                                    ("sglang",["--concurrency","1,2"]),
                                    ("vllm",["--stages","Prefill","--prefill-mode","first-token"]),
                                    ("vllm",["--stages","Prefill"])):
                script.write_text(f"{framework} serve /models/demo\n")
                args=arguments([str(script),"--prefill-cache-hit-rate","0.90",*extra])
                with self.subTest(extra=extra), self.assertRaisesRegex(ValueError,"--prefill-cache-hit-rate"):
                    stage_plan(args)

    def test_controlled_prefill_delegates_after_preflight_without_native_smoke(self):
        script="sglang serve /models/demo --disaggregation-mode prefill --disaggregation-transfer-backend mooncake_tcp"
        controlled=Mock()
        checkpoint=Mock()
        proc=object()
        report={"effective":{}}
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict(sys.modules,controlled_prefill=controlled), \
             patch.dict(os.environ,PERF_CASE_TIMEOUT="12345"), \
             patch("bench_stage.wait_ready") as ready, \
             patch("bench_stage.preflight",return_value=report) as preflight, \
             patch("bench_stage.native_bench.main",side_effect=AssertionError("extra smoke")):
            folder=Path(tmp)/"Prefill"
            result=measure(script,folder,"Prefill",None,131072,1024,ready=3600,process=proc,
                           prefill_cache_hit_rate=0.9,note="controlled",checkpoint=checkpoint)
            self.assertIs(result,report)
            self.assertEqual(json.loads((folder/"effective.json").read_text()),report)
            controlled.run_grid.assert_called_once()
            args=controlled.run_grid.call_args.args
            info,base=args[1],args[3]
            ready.assert_called_once_with(base,3600,proc)
            preflight.assert_called_once_with(info,base,"Prefill",131072,1,"dedicated")
            self.assertEqual(args[:5],(folder,parse_script(script),report,base,131072))
            self.assertEqual(args[5],dict(mode="fixed",levels=[1,2,4,8,12,16,20,24,28,32]))
            self.assertEqual(args[6:],(0.9,12345,"controlled",checkpoint))

    def test_online_target_preflight_and_role_checks(self):
        script="sglang serve /models/demo"
        dedicated=script+" --disaggregation-mode prefill --disaggregation-transfer-backend mooncake_tcp"
        controlled=Mock()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), \
             patch.dict(sys.modules,controlled_prefill=controlled), patch("bench_stage.wait_ready") as ready, \
             patch("bench_stage.preflight",return_value={"effective":{}}) as preflight:
            folder=Path(tmp)/"Prefill"
            for base,method,backend in ((script,None,None),(dedicated,"first-token",None),
                                        (script,"first-token","mooncake")):
                with self.subTest(base=base,method=method,backend=backend), self.assertRaises(ValueError):
                    measure(base,folder,"Prefill",None,131072,1024,method,
                            prefill_cache_hit_rate=.9,sglang_pd_backend=backend)
            ready.assert_not_called()
            measure(script,folder,"Prefill",None,131072,1024,"first-token",prefill_cache_hit_rate=.9)
            controlled.run_grid.assert_called_once()
            args=controlled.run_grid.call_args.args
            self.assertEqual(args[1]["role"],"IFB")
            preflight.assert_called_once_with(args[1],args[3],"Prefill",131072,1,"first-token")
            self.assertEqual(controlled.run_grid.call_args.kwargs,{"pd_backend":None})

    def test_prefix_request_and_replay_enforce_peer_kind(self):
        meta=dict(id="r",cached_tokens=0,prompt_tokens=2,completion_tokens=1)
        ids=[1,2]
        prepared=[[(0,0,0,ids,prefix_probe.request_hash(ids))]]
        with patch("prefix_probe.http",return_value={"meta_info":meta}) as http:
            for invalid in (""," ",False):
                with self.assertRaises(ValueError):
                    prefix_probe.send("http://localhost",ids,0,3,invalid)
            http.assert_not_called()
            for fake in (False,True):
                with self.subTest(fake=fake), tempfile.TemporaryDirectory() as tmp:
                    folder=Path(tmp)/"probe"
                    prefix_probe.measure_batch(folder,"http://localhost",prepared,10,"peer" if fake else None)
                    body=http.call_args.args[2]
                    self.assertEqual(body["sampling_params"]["max_new_tokens"],1)
                    self.assertNotIn("rid",body)
                    if fake:
                        self.assertEqual((body["bootstrap_host"],body["bootstrap_room"]),("peer",0))
                        prefix_probe.verify_batch(folder,prepared)
                    else:
                        self.assertNotIn("bootstrap_host",body)
                        self.assertNotIn("bootstrap_room",body)
                    rows,_=prefix_probe.verify_batch(folder,prepared,fake_peer=fake)
                    self.assertIs(rows[0]["meta"]["fake_peer"],fake)
                    for wrong in (not fake,int(fake),None):
                        with self.assertRaises(ValueError):
                            prefix_probe.verify_batch(folder,prepared,fake_peer=wrong)
                    rows[0]["meta"]["fake_peer"]=int(fake)
                    (folder/"responses.jsonl").write_text(json.dumps(rows[0]),encoding="utf8")
                    with self.assertRaises(ValueError):
                        prefix_probe.verify_batch(folder,prepared,fake_peer=fake)

    def test_prefill_rate_is_not_forwarded_to_ifb_or_decode(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), \
             patch("run_suite.record_hardware",return_value={}), patch("run_suite.check_free"), \
             patch("run_suite.stop_owned"), patch("run_suite.subprocess.Popen"), \
             patch("run_suite.time.sleep"), patch("run_suite.importlib.util.find_spec",return_value=True), \
             patch("run_suite.measure",return_value={}) as measured, \
             patch.dict(sys.modules,collect_suite=Mock()), patch("run_suite.delivery",return_value={}), \
             redirect_stdout(io.StringIO()):
            script=Path(tmp)/"serve.sh"
            script.write_text("sglang serve /models/demo --tp 2\n")
            output=Path(tmp)/"out"
            cmd=self.preview_args(script,"--out",str(output),"--prefill-cache-hit-rate","0.90")
            run(arguments(cmd))
            manifest=json.loads((output/"manifest.json").read_text(encoding="utf8"))
            self.assertTrue(manifest["matched_preview"])
            self.assertEqual(manifest["config"]["prefill_cache_hit_rate"],0.9)
            self.assertEqual([(call.args[2],call.kwargs["prefill_cache_hit_rate"]) for call in measured.call_args_list],
                             [("IFB",None),("Prefill",0.9),("Decode",None)])

    def test_card_count_must_fit_mask_and_parallelism(self):
        with tempfile.TemporaryDirectory() as tmp:
            script=Path(tmp)/"serve.sh"
            for mask,count in (("4,5",8),("4,5",1),("4,4",2),("4,04",2)):
                script.write_text(f"export HIP_VISIBLE_DEVICES={mask}\nsglang serve /m --tp 2\n")
                with self.subTest(mask=mask,count=count), self.assertRaises(ValueError):
                    stage_plan(arguments([str(script),"--plan","--card-count",str(count)]))
            script.write_text("sglang serve /m --tp 2 --base-gpu-id 4\n")
            with self.assertRaises(ValueError):
                stage_plan(arguments([str(script),"--plan"]))

    def test_pipeline_checks_all_physical_devices(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,clear=True):
            script=Path(tmp)/"serve.sh"
            script.write_text("sglang serve /m --tp 2 --pp-size=2\n")
            for extra in ([],["--card-count","2"]):
                with self.assertRaises(ValueError):
                    stage_plan(arguments([str(script),"--plan",*extra]))
            info=stage_plan(arguments([str(script),"--plan","--card-count","4"]))["IFB"]["info"]
            self.assertEqual(selected_devices(info),[0,1,2,3])
            with patch.dict(os.environ,HIP_VISIBLE_DEVICES="4,5"):
                with self.assertRaises(ValueError):
                    selected_devices(info)

    def test_invalid_generation_even_when_nonempty(self):
        for text in (" \n\nP3 ---Word\n-","Z</ZZZZZZZZZ  ZZZZZZ","London","not Paris","Parisian"):
            self.assertFalse(valid_probe(dict(text=text,finish_reason="stop",tokens=10)))
        first={"choices":[{"text":"bad","finish_reason":"stop"}],"usage":{"completion_tokens":2}}
        second={"choices":[{"message":{"content":"巴黎。"},"finish_reason":"stop"}],"usage":{"completion_tokens":2}}
        with patch("service_probe.http",side_effect=[first,second]):
            self.assertEqual(generation_check("http://localhost","test")["endpoint"],"/v1/chat/completions")
        with patch("service_probe.http",side_effect=[first,first]):
            with self.assertRaisesRegex(ValueError,"short real generation failed"):
                generation_check("http://localhost","test")

    @unittest.skipUnless(os.name=="posix","Linux service cleanup")
    def test_supervisor_drains_workers_before_exit(self):
        child="import time;print('ready',flush=True);time.sleep(40)"
        script="""
import signal,subprocess,sys,time
def drain(*_):
    time.sleep(0.15)
    assert child.poll() is None, "worker received SIGTERM before drain"
    child.terminate()
    child.wait()
    sys.exit(0)
signal.signal(signal.SIGTERM,drain)
child=subprocess.Popen([sys.executable,"-S","-c",sys.argv[1]])
time.sleep(40)
"""
        p=subprocess.Popen([sys.executable,"-S","-c",script,child],
                           stdout=subprocess.PIPE,start_new_session=True)
        try:
            self.assertEqual(p.stdout.readline(),b"ready\n")
            stop_owned(p)
            self.assertEqual(p.returncode,0)
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                p.wait(timeout=5)
            p.stdout.close()

    def test_runtime_dp_is_not_attention_dp(self):
        effective=dict(tp_size=8,dp_size=1,ep_size=8,attn_dp_size=8,moe_dp_size=1,
                       speculative_algorithm="DSPARK",speculative_dspark_block_size=5,
                       speculative_num_steps=1,speculative_eagle_topk=1,speculative_num_draft_tokens=6)
        row=annotate({},dict(devices="",tp=8),dict(effective=effective))
        self.assertEqual(row["parallel"], "dp8/tp1 + ep8")
        self.assertEqual(row["draft"],"DSPARK 1/1/6 (block 5)")

    def test_sharing_is_opt_in_limited_and_per_device(self):
        output="HCU[6] : vram Total Used Memory (MiB): 211\nHCU[7] : vram Total Used Memory (MiB): 4\n"
        info={"devices":"6,7","tp":2}
        with patch("run_suite.in_use",return_value=False),patch("run_suite.shutil.which",return_value="hy-smi"),patch("run_suite.subprocess.check_output",return_value=output):
            for overrides in (None, {6:210}, {7:256}):
                with self.assertRaises(RuntimeError):
                    check_free(info,overrides)
            check_free(info, dict([sharing_limit("6:256")]))
            with self.assertRaises(RuntimeError):
                check_free(dict(info,devices="0,6,7"),{6:256})

    def test_kv_allocation_must_be_unambiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"server.log"
            example="TP0] KV Cache is allocated. dtype: torch.bfloat16, #tokens: 327680\n"
            p.write_text(example*2)
            self.assertEqual(allocation_dtype(p),"bfloat16")
            p.write_text(example+example.replace("bfloat16","float8_e4m3fn"))
            self.assertIsNone(allocation_dtype(p))
            self.assertIsNone(allocation_dtype(None))

    def test_mini_max_clamped_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"server.log"
            log.write_text("max_total_tokens=165120 is larger than the profiled value 119040. Use the profiled value instead.\n"
                           "KV Cache is allocated. dtype: torch.bfloat16, #tokens: 119040, K size: 1.70 GB\n")
            self.assertEqual(allocation_info(log,119040)["kv_pool_sizes"],[119040])
            with self.assertRaisesRegex(ValueError,"119040"):
                allocation_info(log,131072+1024)

    def test_quantization_override_requires_explicit_runtime_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"server.log"
            log.write_text("model_path=DeepSeek-W4A8\n")
            self.assertNotIn("moe_activation_override",allocation_info(log))
            log.write_text("HCU adapter: CT W4A8 -> W4A16 route: dropped input_activations on 2 int4 group(s)\n")
            self.assertIn("W4A16",allocation_info(log)["moe_activation_override"])

    def test_adapter_override_and_deepep_path_are_separate_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=Path(tmp)/"server.log"
            log.write_text("HCU W4A8 reference DeepEP enabled: normal=INT8, low_latency=INT8; contiguous_hipc=True\n"
                           "HCU adapter: CT W4A8 -> W4A16 route: dropped input_activations on 2 int4 group(s)\n")
            info=allocation_info(log)
            self.assertIn("W4A16", info["moe_activation_override"])
            self.assertIn("W4A8 DeepEP", info["moe_runtime"])
