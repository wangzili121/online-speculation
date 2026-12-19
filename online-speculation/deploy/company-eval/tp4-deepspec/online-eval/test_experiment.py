import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from eval_control import EvaluationControl
from experiment import split_rows, break_even, check_frozen, choose, snapshot
from prepare import write_json


class OnlineEvaluationTests(unittest.TestCase):
    def test_disjoint_split(self):
        def row(d,i):return dict(id=f'{d}:{i}',tokens=[i+1])
        held=[row('alpaca',i) for i in range(64)]
        canary=[row('gsm8k',i+1000) for i in range(16)]
        raw=dict(rows=dict(alpaca=held,gsm8k=canary),eos=[0])
        pool=dict(rows=dict(alpaca=held+[row('alpaca',i) for i in range(64,400)],mt_bench=[],**{'arena-hard-v2':[]}))
        split=split_rows(raw,pool)
        self.assertEqual(len(split['adaptation']),256)
        self.assertFalse({tuple(r['tokens']) for r in split['adaptation']} & {tuple(r['tokens']) for r in held+canary})
        with self.assertRaises(ValueError):split_rows(raw,dict(rows=dict(alpaca=held)))

    def test_exact_pause_resume_detach(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'control.json';write_json(path,{'target':20})
            closed=SimpleNamespace(online=None)
            service=SimpleNamespace(runtime=SimpleNamespace(closed=closed),policy=SimpleNamespace(max_updates=800),updates=0,published=0,stopped=False,close=Mock())
            closed.online=service
            c=EvaluationControl(service,path)
            service.updates=service.published=20;c.after_update();self.assertTrue(c.paused);self.assertIsNone(closed.online)
            write_json(path,{'target':50});c.poll();self.assertIs(closed.online,service);self.assertFalse(c.paused)
            service.updates=service.published=50;c.after_update();write_json(path,{'detach':True});c.poll()
            self.assertTrue(service.stopped);self.assertIsNone(closed.online);service.close.assert_called_once()
            c.poll();service.close.assert_called_once()

    def test_unpublished_and_overshoot_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'control.json';write_json(p,{'target':1})
            s=SimpleNamespace(runtime=SimpleNamespace(closed=SimpleNamespace(online=True)),policy=SimpleNamespace(max_updates=800),updates=0,published=0,stopped=False)
            c=EvaluationControl(s,p);s.updates=1
            with self.assertRaises(RuntimeError):c.after_update()
            s.updates=2
            with self.assertRaises(RuntimeError):c.after_update()

    def test_frozen_evaluation_and_payback(self):
        p=lambda x:{'tp4':{'speculative':{'online':dict(evaluation_paused=True,updates=x)}}}
        check_frozen(p(20),p(20))
        with self.assertRaises(RuntimeError):check_frozen(p(20),p(21))
        self.assertAlmostEqual(break_even(50,100,10),1000)
        self.assertIsNone(break_even(50,49,10))
        b={'canary_gsm8k_accept_len':5}
        p1={'canary_gsm8k_accept_len':5,'break_even_tokens':200,'heldout_accept_len':5,'heldout_tps_frozen':60,'cum_update_wall_s':2}
        p2=dict(p1,canary_gsm8k_accept_len=4,break_even_tokens=100)
        self.assertEqual(choose([p1,p2],b),p1)

    def test_update_time_includes_snapshots(self):
        p={'tp4':{'memory':[{'sampled_peak_hbm_bytes':2**33}], 'speculative':{'online':{'windows':1,'updates':1,'window_timings':[{'total_ms':8,'snapshot_ms':2}],'skipped_snapshot_ms':5,'skipped_high_accept_windows':1,'timings':[{'loss':.1,'global_grad_norm':.2}]}}}}
        v=snapshot(p,100,1.0)
        self.assertEqual(v['windows_seen'],2);self.assertAlmostEqual(v['cum_update_wall_s'],.015);self.assertEqual(v['peak_hbm_gib'],8)

if __name__=='__main__':unittest.main()
