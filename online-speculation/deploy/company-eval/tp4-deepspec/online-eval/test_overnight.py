import asyncio
import copy
import gzip
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

from overnight import LEVELS, alpaca_split, evaluate_arm, make_probe_rows, stopping, suite
from overnight_report import report
from prepare import digest, write_json


def point(u,tau,canary=7.2):
    return dict(step_U=u,heldout_accept_len=tau,heldout_tps_frozen=180+u/20,
                canary_gsm8k_accept_len=canary,loss=dict(matched_loss_change_pct=-u/50,
                matched_windows=25,matched_prompts=16,matched_before_mean=2.,matched_after_mean=2.-u/2500,
                after_all_mean=1.8),tokens_generated=u*120,adaptation_requests=u,
                adaptation_wall_s=u*2.,cum_update_wall_s=u*1.,steady_update_wall_s=u*.9,
                steady_mean_window_ms=100 if u else None,peak_hbm_gib=46.,probe_wall_s=u*.1,
                detached=u==400,stop_reason="400_step_endpoint" if u==400 else None)


class OvernightTests(unittest.TestCase):
    def test_schedule_and_guards(self):
        self.assertEqual(LEVELS,(32,16,8,4))
        self.assertIsNone(stopping([point(0,3.2),point(50,3.19)],32))
        plateau=[point(0,3.2),point(50,3.3),point(100,3.31),point(200,3.32)]
        self.assertEqual(stopping(plateau,32),"converged")
        self.assertEqual(stopping([point(0,3.2),point(100,3.4),point(200,3.35)],16),"acceptance_drop")
        self.assertEqual(stopping([point(0,3.2),point(100,3.3),point(200,3.4,6.95)],16),"canary_drop")
        improving=[point(0,3.2),point(50,3.3),point(100,3.35),point(200,3.4),point(400,3.51)]
        self.assertIsNone(stopping(improving,32));self.assertIsNone(stopping(improving,16))
        self.assertEqual(stopping(improving,8),"400_step_endpoint")
        self.assertEqual(stopping([*improving,point(600,3.57),point(800,3.62)],16),"800_step_endpoint")

    def test_probe_length_and_frozen_selection(self):
        rows=[dict(id=str(i),tokens=[i]) for i in range(64)]
        result=dict(heldout=dict(requests=[dict(id=str(i),completion_tokens=500 if i%2 else 20) for i in range(64)]))
        probe=make_probe_rows(dict(heldout=rows),result)
        self.assertEqual(len(probe),16)
        self.assertTrue(all(r["fixed_output_tokens"]==256 for r in probe))
        self.assertEqual(probe[0]["id"],"1")

    def test_pack_runtime_validation(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs): return messages[0]["content"]
            def __call__(self,text,**kwargs):return {"input_ids":list(map(ord,text))}
            def decode(self,ids,**kwargs):return "".join(map(chr,ids))
        tok=Tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=[(i,f"prompt {i}") for i in range(2065)]
            held=[dict(id=f"alpaca:{i}",tokens=list(map(ord,text))) for i,text in source[:64]]
            canary=[dict(id=f"gsm8k:{i}",tokens=[1000+i]) for i in range(16)]
            a=dict(heldout=held,canary=canary,eos=[0])
            def pack(rows):
                blob=gzip.compress("".join(json.dumps(r)+"\n" for r in rows).encode())
                (root/"alpaca-2000.jsonl.gz").write_bytes(blob)
                write_json(root/"alpaca-2000-manifest.json",dict(pack_sha256=digest(blob),training_rows=2000,
                    predicted_heldout_ids=[r["id"] for r in held],deepspec_pool_ids=list(range(64))))
            rows=[dict(id=f"stanford-alpaca:{i}",prompt=text) for i,text in source[64:2064]]
            pack(rows)
            with patch("overnight.read_source",return_value=source):
                self.assertEqual(len(alpaca_split(a,root,root,tok)["adaptation"]),2000)
                rows[-1]=dict(id="stanford-alpaca:0",prompt="prompt 0");pack(rows)
                with self.assertRaisesRegex(ValueError,"overlaps"):
                    alpaca_split(a,root,root,tok)

    def test_report_outputs_all_three_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            levels={str(n):[point(0,3.2),point(200,3.35),point(400,3.5)] for n in LEVELS}
            levels["4"][1]["loss"]["matched_loss_change_pct"]=None
            report(p,"alpaca-2000",point(0,3.2),levels)
            for name in ("convergence.png","pareto.png","payback.png"):
                self.assertTrue((p/name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue((p/"REPORT.md").exists())
            self.assertTrue((p/"checkpoints.csv").exists())

    def test_exact_checkpoint_probe_and_detach(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);args=types.SimpleNamespace(output=root)
            rows=[dict(id=str(i),tokens=[i]) for i in range(16)]
            split=dict(adaptation=rows,heldout=rows,canary=rows,eos=[0])
            class FakeService:
                def __init__(self, args,path,*a,**kw):
                    path.mkdir(parents=True);self.control=path/"control.json"
                    self.state=dict(updates=0,published=0,windows=0,window_timings=[],timings=[],
                        captured_windows=0,total_snapshot_ms=0.,evaluation_paused=True,stopped=False,
                        registry=dict(native_callables=22,final_callables=22))
                def start(self,target,max_updates,initial_control):
                    self.assert_initial=initial_control
                    write_json(self.control,initial_control)
                async def ready(self):pass
                async def metrics(self):
                    return dict(tp4=dict(speculative=dict(online=copy.deepcopy(self.state))))
                async def close(self):pass
                async def measure(self,rows,eos,concurrency=4):
                    cmd=json.loads(self.control.read_text());s=self.state
                    if cmd.get("target"):
                        old=s["updates"];u=cmd["target"]
                        for i in range((u-old)*16):
                            s["window_timings"].append(dict(total_ms=100,snapshot_ms=1,update=1 if len(s["window_timings"])==15 else None))
                        s.update(updates=u,published=u,windows=u*16,evaluation_paused=True)
                        s["captured_windows"]+=(u-old)*16
                        s["total_snapshot_ms"]+=(u-old)*16
                    elif cmd.get("detach"):
                        s["stopped"]=True
                    return dict(after=await self.metrics(),summary=dict(output_tokens=100,wall_s=1.))
            async def fake_eval(s,split,filename):
                return dict(heldout_accept_len=3.2,heldout_tps_frozen=180.,canary_gsm8k_accept_len=7.2)
            async def fake_probe(s,rows,eos,f):
                s.state["captured_windows"]+=1;s.state["total_snapshot_ms"]+=100
                record=dict(prompt="x",anchor=1,prefix="y",teacher="z",valid=15,loss=1.)
                write_json(f,dict(records=[record],summary=dict(wall_s=1.)))
                return [record]
            with patch("overnight.Service",FakeService),patch("overnight.frozen_eval",new=AsyncMock(side_effect=fake_eval)),patch("overnight.probe",new=AsyncMock(side_effect=fake_probe)):
                ps=asyncio.run(evaluate_arm(args,split,root,32,rows))
            self.assertEqual([p["step_U"] for p in ps],[0,50,100,200])
            self.assertEqual(ps[-1]["windows_seen"],3200)
            self.assertAlmostEqual(ps[-1]["cum_update_wall_s"],323.2)
            self.assertEqual(ps[-1]["unique_adaptation_prompts"],12)
            self.assertEqual(ps[-1]["stop_reason"],"converged")
            self.assertTrue(ps[-1]["detached"])

    def test_suite_order_and_immediate_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=types.SimpleNamespace(output=Path(tmp))
            split=dict(adaptation=[{}],heldout=[{}],canary=[{}])
            calls=[]
            async def baseline(*a,**kw):
                write_json(Path(tmp)/"test"/"baseline"/"baseline.json",{})
                return [point(0,3.2)]
            async def evaluate(*a):
                calls.append(a[3]);return [point(0,3.2),point(200,3.4)]
            with patch("overnight.arm",new=AsyncMock(side_effect=baseline)),patch("overnight.make_probe_rows",return_value=[]),patch("overnight.evaluate_arm",new=AsyncMock(side_effect=evaluate)),patch("overnight.report") as rpt:
                asyncio.run(suite(args,"test",split))
                self.assertEqual(calls,[32,16,8,4])
                self.assertEqual(rpt.call_count,4)
                self.assertTrue((Path(tmp)/"test"/"SUITE_COMPLETE.json").exists())


if __name__=="__main__":unittest.main()
