"""Deterministic performance curves. No models, GPUs, timers or network."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2] / "skills"/"inference-perf-run"/"scripts"))
import concurrency_search as scan


def observation(stage, c, score, latency=10):
    row = dict(type=stage, concurrency=c, requests=5*c, completed=5*c,
               eligible=True, success=1, peak_tps=1e6*c, avg_concurrency=c*.94)
    if stage=="Prefill":
        row.update(input_new=score, input_all=3e6*c, mean_ttft=100*c)
    else:
        row.update(output_tps=score,mean_tpot=latency)
    return row


GRID = [1,2,4,8,12,16,20,24,28,32]


class FixedGridTests(unittest.TestCase):
    def check(self,kind,curve,limit=None,levels=None):
        captured={}
        history=[]
        policy=scan.policy(levels,limit)
        def checkpoint(trace):
            history.append(deepcopy(trace))
        def request(c):
            self.assertNotIn(c,captured)
            self.assertEqual(history[-1]["order"],list(captured)+[c])
            self.assertIsNone(history[-1]["reason"])
            captured[c]=observation(kind,c,*curve(c))
            return captured[c]
        trace=scan.search(kind,policy,request,checkpoint)
        self.assertEqual(trace,history[-1])
        self.assertEqual(trace["order"],list(captured))
        expected=levels if levels is not None else [c for c in GRID if not limit or c<=limit]
        self.assertEqual(trace["order"],expected)
        self.assertEqual(trace["mode"],"fixed")
        self.assertEqual(trace["actions"],["fixed"]*len(expected))
        self.assertEqual(trace["reason"],"fixed_grid")
        self.assertEqual(trace["highest"],max(captured))
        if limit:
            self.assertLessEqual(max(captured),limit)
        stage=dict(concurrency=sorted(captured),validated=True,search=trace,
                   cases=[f"{kind}/c{c}" for c in sorted(captured)])
        self.assertEqual(scan.replay(kind,policy,stage,list(captured.values())),trace)
        return trace

    def test_prefill_uses_best_measured_new_input_only(self):
        # The true optimum at C=13 is outside the grid.
        trace=self.check("Prefill",lambda c:(max(1,500-abs(13-c)*10),))
        self.assertEqual(trace["winners"],{"input_new":12})
        self.assertEqual(trace["highest"],32)
        self.assertNotIn("自动",scan.note(trace))

    def test_decode_strict_separate_thresholds(self):
        # Exactly 20, 30 and 50 ms fail their own thresholds.
        latency={8:20,12:26,16:30,20:38,24:49,28:50,32:60}
        trace=self.check("Decode",lambda c:(100*c,latency.get(c,19)))
        self.assertEqual(trace["winners"],{"20":4,"30":12,"50":24})

    def test_nonmonotonic_decode_pass_fail_pass(self):
        trace=self.check("Decode",lambda c:(100*c, 15 if c<=3 or 7<=c<=10 else 51))
        self.assertEqual(trace["winners"],{"20":8,"30":8,"50":8})

    def test_fastest_decode_point_not_largest_eligible_c(self):
        trace=self.check("Decode",lambda c:(max(10,5000-200*abs(c-8)),15+c))
        self.assertEqual(trace["winners"],{"20":4,"30":8,"50":8})

    def test_plateau_does_not_end_a_run(self):
        trace=self.check("Prefill",lambda c:({1:100,2:200,4:195,8:340}.get(c,320),))
        self.assertEqual(trace["winners"]["input_new"],8)
        self.assertEqual(trace["highest"],32)

    def test_ties_lowest_c_and_noise_does_not_change_exact_winner(self):
        trace=self.check("IFB",lambda c:(101 if c==28 else 100,))
        self.assertEqual(trace["winners"]["output_tps"],28)
        fixed=self.check("Decode",lambda c:(200,29),levels=[2,4,17])
        self.assertEqual(fixed["order"],[2,4,17])
        self.assertEqual(fixed["winners"],{"20":None,"30":2,"50":2})

    def test_highest_level_wins_without_extending_grid(self):
        trace=self.check("IFB",lambda c:(100+c/1000,))
        self.assertEqual(trace["winners"]["output_tps"],32)
        self.assertEqual(sum(trace["order"])*5,735)

    def test_zero_qualifiers_and_slow_recovery(self):
        t=self.check("Decode",lambda c:(c,51))
        self.assertEqual(set(t["winners"].values()),{None})
        self.assertEqual(t["highest"],32)
        t=self.check("Decode",lambda c:(10*c,max(48,75-c*3)),limit=16)
        self.assertEqual(t["winners"]["50"],16)
        self.assertEqual(t["reason"],"fixed_grid")

    def test_upper_limit_and_user_explicit_singleton(self):
        t=self.check("Prefill",lambda c:(10*c,),limit=15)
        self.assertEqual(t["winners"]["input_new"],12)
        self.assertEqual(t["order"],[1,2,4,8,12])
        t=self.check("Prefill",lambda c:(10*c,),limit=128)
        self.assertEqual(t["order"],GRID)
        t=self.check("Prefill",lambda c:(10*c,),levels=[1])
        self.assertEqual(t["order"],[1])
        self.assertIn("单档",scan.note(t))
        t=self.check("IFB",lambda c:(c,),limit=1)
        self.assertIn("单档",scan.note(t))

    def test_archived_adaptive_policy_can_only_be_replayed(self):
        old=dict(mode="adaptive",version=1,max_concurrency=None,gain=0.02,
                 min_probes=4,thresholds_ms=[20,30,50])
        with self.assertRaisesRegex(ValueError,"fixed"):
            scan.search("IFB",old,lambda c:self.fail("attempted to run an old adaptive policy"))
        trace=dict(mode="adaptive",order=[1,2,4,8,3],actions=["expand"]*4+["low_range"],
                   reason="plateau",winners={"output_tps":1},highest=8,contiguous=False)
        levels=sorted(trace["order"])
        stage=dict(concurrency=levels,validated=True,search=trace,cases=[f"IFB/c{c}" for c in levels])
        rows=[observation("IFB",c,100) for c in levels]
        self.assertEqual(scan.replay("IFB",old,stage,rows),trace)
        with self.assertRaises(ValueError):
            scan.replay("IFB",dict(old,gain=0.03),stage,rows)
        with self.assertRaises(ValueError):
            scan.replay("IFB",old,stage,rows[:-1])

    def test_fail_closed(self):
        for change in ({"mean_tpot":float("nan")},{"success":0},{"output_tps":0},
                       {"completed":4},{"eligible":False},{"smoke":True}):
            with self.assertRaises(ValueError):
                scan.search("Decode",scan.policy(),lambda c:dict(observation("Decode",c,1),**change))
        with self.assertRaises(TimeoutError):
            scan.search("IFB",scan.policy(),lambda c:(_ for _ in ()).throw(TimeoutError()))
        for levels,limit in (([1],2),([1,1],None),(None,0),(None,True),([],None)):
            with self.assertRaises(ValueError):
                scan.policy(levels,limit)

if __name__=="__main__":
    unittest.main()
