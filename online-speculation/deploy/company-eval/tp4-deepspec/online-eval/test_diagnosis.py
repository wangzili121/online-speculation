import asyncio
import copy
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch

from diagnosis import domain_split, eligible, matched_loss, main, overfit
from prepare import write_json, digest

# Import the same package-relative control modules used inside the private serving tree.
package=types.ModuleType("diagnostic_test_package")
package.__path__=[str(Path(__file__).parent)]
sys.modules[package.__name__]=package
DiagnosticControl=importlib.import_module("diagnostic_test_package.diagnostic_control").DiagnosticControl


class DiagnosisTests(unittest.TestCase):
    def test_probe_pause_resume_and_teacher_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"control.json"
            closed=types.SimpleNamespace(online=None)
            s=types.SimpleNamespace(runtime=types.SimpleNamespace(closed=closed),window=None,
                policy=types.SimpleNamespace(max_updates=151),updates=0,published=0,stopped=False,rounds=0,next_round=0,close=Mock())
            write_json(p,{"pause":True})
            control=DiagnosticControl(s,p)
            closed.online=s
            control.poll()
            self.assertIsNone(closed.online)
            write_json(p,{"probe":True});control.poll()
            self.assertIs(closed.online,s)
            req=types.SimpleNamespace(prompt_ids=[1,2],generated=[3])
            control.begin_window(req,[4],3)
            control.teacher_rows([5,6],range(2))
            control.record_loss(1.2,2)
            self.assertEqual(len(control.probe_records),1)
            self.assertEqual(s.updates,0)
            write_json(p,{"target":150});control.poll()
            self.assertFalse(control.probing)
            self.assertFalse(control.paused)
            s.updates=s.published=100
            write_json(p,{"probe":True});control.poll()
            control.begin_window(req,[4],3)
            control.teacher_rows([5,6],range(2))
            control.record_loss(.8,2)
            self.assertEqual(s.updates,100)
            write_json(p,{"detach":True});control.poll()
            self.assertTrue(s.stopped);s.close.assert_called_once()
            self.assertIsNone(closed.online)

    def test_loss_matches_only_identical_prefix_and_teacher(self):
        a=dict(prompt="p",anchor=10,prefix="x",teacher="t",valid=15,loss=2.)
        b=dict(a,loss=1.)
        v=matched_loss([a],[b,dict(b,anchor=11)])
        self.assertEqual(v["matched_windows"],1)
        self.assertAlmostEqual(v["matched_loss_change_pct"],-50)
        self.assertEqual(matched_loss([a],[dict(b,teacher="different")])["matched_windows"],0)
        self.assertFalse(eligible(3.2,3.21,None))
        self.assertFalse(eligible(3.2,4,3.3))
        self.assertTrue(eligible(3.2,4,3.9))

    def test_code_split_is_disjoint(self):
        rows=[dict(id=f"livecodebench:{i}",tokens=[i]) for i in range(100)]
        rows.append(dict(id="livecodebench:duplicate",tokens=[0]))
        s=domain_split(dict(eos=[0],canary=[dict(id="gsm8k:1",tokens=[-1])]),dict(eos=[0],rows=dict(livecodebench=rows)))
        self.assertEqual((len(s["adaptation"]),len(s["heldout"])),(70,30))
        self.assertFalse({tuple(r["tokens"]) for r in s["adaptation"]}&{tuple(r["tokens"]) for r in s["heldout"]})

    def test_overfit_probes_do_not_update_and_repeat_gate(self):
        from experiment import online
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);args=types.SimpleNamespace(output=root)
            rows=[dict(id=f"alpaca:{i}",tokens=[i]) for i in range(16)]
            split=dict(adaptation=rows,heldout=[],eos=[0])
            class FakeService:
                def __init__(self,args,path,*unused,**kwargs):
                    self.control=path/"control.json"
                    self.state=dict(updates=0,published=0,windows=0,window_timings=[],timings=[],
                        captured_windows=0,total_snapshot_ms=0.,evaluation_paused=True,stopped=False,
                        registry=dict(native_callables=22,final_callables=22))
                def start(self,target,max_updates,initial_control):
                    write_json(self.control,initial_control)
                async def ready(self):pass
                async def metrics(self):
                    return dict(tp4=dict(speculative=dict(online=copy.deepcopy(self.state))))
                async def close(self):pass
                async def measure(self,rows,eos,concurrency=4):
                    before=await self.metrics()
                    cmd=json.loads(self.control.read_text())
                    state=self.state
                    if cmd.get("probe"):
                        state.update(diagnostic_probing=True,diagnostic_probe_records=[
                            dict(prompt="a",anchor=2,prefix="b",teacher="c",valid=15,loss=2. if state["updates"]==0 else 1.)])
                    elif cmd.get("target"):
                        state["diagnostic_probing"]=False
                        state["updates"]+=4
                        state["published"]=state["updates"]
                        state["windows"]+=32
                        state["captured_windows"]+=32
                        state["total_snapshot_ms"]+=32
                        for i in range(32):
                            state["window_timings"].append(dict(total_ms=10,snapshot_ms=1,update=1 if len(state["window_timings"])==7 else None))
                    elif cmd.get("detach"):
                        state.update(stopped=True,evaluation_paused=True,diagnostic_probing=False)
                    after=await self.metrics()
                    return dict(before=before,after=after,requests=[],summary=dict(
                        draft_accepted_per_round=4.0 if state["updates"] else 3.2,
                        tok_s=100.,output_tokens=40,wall_s=1.))
            with patch("diagnosis.Service",FakeService):
                result=asyncio.run(overfit(args,split))
            self.assertTrue(result["eligible"])
            self.assertEqual(result["passes"],7)
            self.assertEqual(result["step_U"],112)
            self.assertEqual(result["loss"]["matched_loss_change_pct"],-50.)
            self.assertTrue(result["detached"])

    def test_stop_gate_and_direct_layer_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); args=types.SimpleNamespace(output=root,split=root/"split.json",baseline=root/"baseline.json",domain=root/"domain.json")
            write_json(args.split,dict(heldout=[{}]*64,canary=[{}]*16))
            base=dict(step_U=0,heldout_accept_len=3.218,heldout_tps_frozen=180.,canary_gsm8k_accept_len=7.,cum_update_wall_s=0.)
            write_json(args.baseline,[base]);write_json(args.domain,dict(adaptation=[{}]*70,heldout=[{}]*30))
            point=dict(base,step_U=200,heldout_accept_len=4.)
            calls=[]
            async def fake_arm(*a,**kw):
                calls.append((a[2],a[3],a[4],a[6],kw))
                return [base] if a[3]==0 else [point]
            with patch("diagnosis.report"),patch("diagnosis.overfit",new=AsyncMock(return_value=dict(eligible=False))),patch("diagnosis.arm",new=AsyncMock(side_effect=fake_arm)):
                asyncio.run(main(args))
                self.assertEqual(calls,[])
            with patch("diagnosis.report"),patch("diagnosis.overfit",new=AsyncMock(return_value=dict(eligible=True,delta_accept=.9))),patch("diagnosis.arm",new=AsyncMock(side_effect=fake_arm)):
                asyncio.run(main(args))
            self.assertEqual([c[1] for c in calls],[16,32,0,16])
            for c in (calls[0],calls[1],calls[3]):
                self.assertEqual((c[2],c[4]["grad_accum"],c[4]["weight_decay"],c[4]["extend"]),(1e-5,16,0,False))


if __name__=="__main__":
    unittest.main()
