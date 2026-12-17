import contextlib
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "skills" / "inference-perf-run" / "scripts"))
import prefix_probe as probe
import run_prefix_check
import run_suite


class PrefixTest(unittest.TestCase):
    def test_preview_is_explicit_and_preserves_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / 'serve.sh'
            script.write_text('exec python -m sglang.launch_server --model-path /models/M '
                              '--port 31909 --tp-size 2 --disable-radix-cache '
                              '--speculative-algorithm DSPARK --speculative-dspark-block-size 5\n')
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_prefix_check.run([str(script), '--plan'])
            buf = io.StringIO()
            argv = [str(script), '--prefix-reuse-pct', '0,50,90', '--compare-concurrency', '2', '--plan']
            with contextlib.redirect_stdout(buf):
                run_prefix_check.run(argv)
            plan = json.loads(buf.getvalue())
            self.assertEqual(plan['targets'], [0, 50, 90])
            self.assertEqual(plan['requests_per_group'], 10)
            self.assertIn('--disable-radix-cache', plan['launch_command'])
            self.assertIn('--speculative-algorithm DSPARK', plan['launch_command'])
            self.assertIn('--disaggregation-mode prefill', plan['launch_command'])
            self.assertNotIn('--flush-cache', plan['launch_command'])
            a = run_suite.arguments([str(script), '--plan'])
            self.assertNotIn('prefix', repr(run_suite.stage_plan(a)).lower())
            cli = shlex.split(plan['run_command'])[3:]
            cli[cli.index('0,50,90')] = '0,25,90'
            with self.assertRaisesRegex(ValueError, 'plan mismatch'):
                run_prefix_check.run(cli)
            self.assertEqual(list(Path(tmp).iterdir()), [script])

    def test_token_reuse_length_and_isolation(self):
        pool = list(range(1024))
        for pct in (0, 50, 90, 99):
            length = 131072 * pct // 100
            ids = [probe.request_ids(pool, 'a', pct, 2, i, 131072) for i in range(-1, 5)]
            self.assertEqual(len(ids[0]), length+1)
            self.assertTrue(all(row[:length] == ids[0][:length] for row in ids))
            self.assertEqual(len(set(row[length] for row in ids)), 6)
            self.assertTrue(all(len(row) == 131072 for row in ids[1:]))
            self.assertNotEqual(ids[1], probe.request_ids(pool, 'b', pct, 2, 0, 131072))

    def test_invalid_measurements(self):
        meta = dict(prompt_tokens=100, completion_tokens=1, cached_tokens=0, dp_rank=2)
        self.assertEqual(probe.decode_reply(meta, 100, 2), 0)
        for change in [dict(cached_tokens=x) for x in (None, True, 101, -1, 0.5)] + [
                dict(dp_rank=1), dict(completion_tokens=2), dict(prompt_tokens=99),
                dict(finish_reason=dict(type='abort'))]:
            with self.assertRaises(ValueError):
                probe.decode_reply(dict(meta, **change), 100, 2)

    def test_separate_groups_replay_measured_counts(self):
        # Exercise actual request assembly and evidence checks. The test endpoint
        # rounds hits down, deliberately producing a result below the target.
        cache, calls = {}, []
        def mock_http(url, path, body, timeout):
            self.assertEqual(path, '/generate')
            self.assertEqual(body['sampling_params']['max_new_tokens'], 1)
            self.assertEqual(body['bootstrap_host'], 'fake-only')
            ids, rank = body['input_ids'], body['routed_dp_rank']
            pool = cache.setdefault(rank, [])
            hit = max((next((i for i,(x,y) in enumerate(zip(p, ids)) if x != y),
                            min(len(p),len(ids))) for p in pool), default=0)
            pool.append(ids)
            rid = probe.request_hash(ids)
            calls.append((rank, rid))
            return dict(meta_info=dict(id=rid, dp_rank=rank, cached_tokens=hit//16*16,
                                       prompt_tokens=len(ids), completion_tokens=1))

        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, 'http', mock_http), \
             patch.object(probe, 'token_pool', return_value=list(range(4000))), \
             patch.dict(sys.modules, {'sglang.srt.disaggregation.utils': types.SimpleNamespace(
                 FAKE_BOOTSTRAP_HOST='fake-only')}):
            root = Path(tmp)
            data = probe.compare(root, 'local', '/models/M', dict(dp_size=1, attn_dp_size=2),
                                 [0, 50, 90], 2, 100, 30)
            self.assertEqual([r['cached_tokens'] for r in data], [0,480,800])
            self.assertEqual([r['requests'] for r in data], [10,10,10])
            self.assertEqual(len(calls), 2 + 2*2 + 3*10)
            self.assertEqual(sum(rank == 1 for rank, _ in calls), 18)
            for r in data:
                self.assertEqual(len((root / r['evidence']).read_text().splitlines()), 10)
            def replay():
                return probe.compare(root, None, '/models/M', dict(dp_size=1, attn_dp_size=2),
                                     [0, 50, 90], 2, 100, 30, replay=True)
            self.assertEqual(data, replay())
            self.assertEqual(len(calls), 36)
            path = root / data[0]['evidence']
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            del rows[0]['meta']['dp_rank']
            path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            with self.assertRaisesRegex(ValueError, 'DP rank'):
                replay()
            from prefix_sheet import export_prefix_sheet
            export_prefix_sheet(None, root / 'diagnostic.xlsx', 'M', data)
            from openpyxl import load_workbook
            wb = load_workbook(root / 'diagnostic.xlsx', data_only=True)
            self.assertAlmostEqual(wb['前缀缓存对照']['B8'].value, 0.8)
            wb.close()
