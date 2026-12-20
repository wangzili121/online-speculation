import asyncio
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from eval_control import EvaluationControl
from experiment import split_rows, break_even, check_frozen, choose, snapshot, screening_report, main, load, checkpoint_interval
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

    def test_checkpoint_intervals_match_upstream_acceptance(self):
        self.assertEqual([checkpoint_interval(n) for n in (1,4,8,16,32)], [0,0,0,0,4])

    def test_cold_and_steady_update_times(self):
        windows = [dict(total_ms=t,snapshot_ms=10,update=u) for t,u in [(990,None),(90,1),(90,None),(90,2)]]
        online = dict(updates=2,policy=dict(grad_accum=2),window_timings=windows,
                      timings=[dict(update=1),dict(update=2)],total_snapshot_ms=40)
        v = snapshot(dict(tp4=dict(speculative=dict(online=online))), 50, 2.)
        self.assertAlmostEqual(v['cum_update_wall_s'],1.3)
        self.assertAlmostEqual(v['first_step_update_wall_s'],1.1)
        self.assertAlmostEqual(v['post_first_step_update_wall_s'],.2)
        self.assertEqual(v['steady_mean_window_ms'],100)
        self.assertAlmostEqual(v['cold_excess_est_s'],.9)

    def test_screen_gate_requires_repeat_and_detach(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            b=dict(heldout_accept_len=3.218)
            p=dict(heldout_accept_len=3.3,heldout_accept_len_confirm=3.2,cum_update_wall_s=10,detached=True)
            self.assertIsNone(screening_report(root,b,[p]))
            self.assertEqual(load(root/'screening-v3.json')['status'],'NO_GO')
            self.assertIsNone(screening_report(root,b,[dict(p,heldout_accept_len_confirm=None)]))
            self.assertIsNone(screening_report(root,b,[dict(p,heldout_accept_len_confirm=3.3,detached=False)]))
            q=dict(p,heldout_accept_len_confirm=3.218)
            self.assertEqual(screening_report(root,b,[p,q]),q)
            self.assertEqual(load(root/'screening-v3.json')['status'],'PASS')

    def test_no_go_does_not_start_main_and_preserves_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=SimpleNamespace(output=root,split=root/'split.json')
            write_json(args.split,{})
            baseline=[dict(heldout_accept_len=3.218)]
            (root/'baseline').mkdir()
            write_json(root/'baseline'/'complete.json',baseline)
            p=dict(heldout_accept_len=3.152,detached=True,cum_update_wall_s=10)
            async def fake_arm(*args,**kwargs):
                if args[2]=='baseline': return baseline
                self.assertTrue(args[2].startswith('screen-'))
                return [dict(p,lr=args[4],mask=args[5],grad_accum=kwargs['grad_accum'])]
            with patch('experiment.arm',new=AsyncMock(side_effect=fake_arm)) as mocked:
                asyncio.run(main(args))
                self.assertEqual(mocked.await_count,7)
            self.assertEqual(load(root/'baseline'/'complete.json'),baseline)
            self.assertEqual(load(root/'screening-v3.json')['status'],'NO_GO')
            self.assertFalse((root/'results-v3.json').exists())

    def test_go_uses_confirmed_accum_for_every_main_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=SimpleNamespace(output=root,split=root/'split.json',gate=6)
            write_json(args.split,{})
            baseline=dict(heldout_accept_len=3.218,canary_gsm8k_accept_len=7)
            main_arms=[]
            async def fake_arm(*args,**kwargs):
                name,n,lr,mask,steps=args[2:7]
                if name=='baseline': return [baseline]
                accum=kwargs['grad_accum']
                if name.startswith('screen-'):
                    accept=3.3 if lr==1e-5 and accum==16 else 3.1
                    return [dict(heldout_accept_len=accept,heldout_accept_len_confirm=accept,detached=True,
                                 cum_update_wall_s=10,lr=lr,mask=mask,grad_accum=accum)]
                self.assertEqual((lr,accum,mask),(1e-5,16,'accepted_plus_one'))
                main_arms.append(name)
                return [dict(last_n=n,step_U=steps[-1],heldout_accept_len=3.4,heldout_tps_frozen=150,
                             canary_gsm8k_accept_len=7,adaptation_requests=40,break_even_tokens=100,
                             cum_update_wall_s=10)]
            with patch('experiment.arm',new=AsyncMock(side_effect=fake_arm)):
                asyncio.run(main(args))
            self.assertEqual(len(main_arms),6)
            self.assertTrue(all('-a16-' in name for name in main_arms))
            self.assertTrue(any(name.startswith('last-32') and name.endswith('-ckpt4') for name in main_arms))
            self.assertEqual(load(root/'results-v3.json')['screening']['grad_accum'],16)

if __name__=='__main__':unittest.main()
