import asyncio
from importlib import import_module
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import bench
import core_profile
import ultimate_match as match
from prepare import digest, write_json


class UltimateTests(unittest.TestCase):
    def test_profiles(self):
        env=dict(CORE_ULTIMATE='1', CORE_ULTIMATE_MATCHED='1', CORE_PR28='1', CORE_PR27='1',
                 CORE_MTP_BACKEND='pypto', CORE_GROUPED_CLOSED='1', CORE_WAVE5_PAIR='1', LONG_VERIFY_WIDTH='16')
        counts=(32,16,8,4,1)
        with patch.dict(os.environ,env,clear=True):
            p=core_profile.profile('deepspec',counts)
            self.assertEqual((p['slots'],p['step'],p['kv'],p['cap'],p['dual']),(32,2048,131072,15,False))
            self.assertEqual(p['mtp_flags']['TP4_MTP_INTERLEAVE'],0)
        with patch.dict(os.environ,dict(env,CORE_DRAFT_WINDOW_TOKENS='8192',CORE_DRAFT_WINDOW_POLICY='mean',CORE_PAGED_HISTORY_NZ='1'),clear=True):
            p=core_profile.profile('speed',counts)
            self.assertEqual((p['slots'],p['step'],p['kv'],p['cap'],p['dual']),(32,4096,1835008,15,False))
            self.assertTrue(p['matched_native_both'] and p['dynamic_block'] and p['entropy_wave_packing'] and p['compact_heap'])
            self.assertEqual(p['mtp_flags']['TP4_MTP_INTERLEAVE'],1)
            with patch.dict(os.environ,dict(CORE_PR28_AGENTX_FIXED='1',CORE_AGENTX_SERVER_SLOTS='32',CORE_AGENTX_KV_BUDGET='1835008')):
                p=core_profile.blueprint_profile((32,),262144,262143,True,agentx_width=16)
                self.assertEqual((p['slots'],p['kv'],p['prefix_entries']),(32,1835008,64))
                self.assertFalse(p['reserve_prefill'])
                self.assertTrue(p['sharded_embedding'])

    def test_dual_assignment_covers_matrix_once(self):
        report=import_module('ultimate-report')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'dual-node8').touch()
            rows=list(report.all_rows(root))
            self.assertEqual(len(rows),80)
            self.assertEqual(len({(r['suite'],r['dataset'],r['C']) for r in rows}),80)
            self.assertEqual(sum(r['physical_cards']=='0,1,2,3' for r in rows),55)
            self.assertEqual(sum(r['physical_cards']=='4,5,6,7' for r in rows),25)
            for label,expected in (('0123',55),('4567',25)):
                group=root/label;group.mkdir();(group/'group.txt').write_text(label)
                self.assertEqual(len(list(report.all_rows(group))),expected)
            with patch('builtins.print') as out:
                report.progress(root,rows)
            self.assertLessEqual(out.call_count,12)

    def test_reference_reuse_and_common_capacity(self):
        rows=[dict(id=str(i),tokens=[2]*100) for i in range(4)]
        fixture=dict(context=262144,max_tokens=256,model_files={'x':'abc'},rows={'bucket':rows})
        profile=dict(suite='speed', output=256,kv=1024)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{},clear=True):
            root=Path(folder);src=root/'src';src.mkdir();dst=root/'dst'
            f=src/'fixture.json';write_json(f,fixture)
            header=dict(fixture_sha256=digest(f.read_bytes()),model_files=fixture['model_files'],host='node8',cards='0,1,2,3',context=262144,max_tokens=256,temperature=0,top_p=1,core_profile=profile)
            records=[dict(id=r['id'],prompt_tokens=100,completion_tokens=28) for r in rows]
            launch=f'{match.PR28}/sha256:abc/native-mtp3/tp4/core-abc'
            prov=dict(header,arm='mtp3',dataset='bucket',smoke=False,launch=launch,output_policy='natural',concurrency=1)
            ref=match.ref_path(src,'bucket');ref.parent.mkdir(parents=True)
            write_json(ref,dict(provenance=prov,requests=records))
            fixed,h=match.validate_reference(ref,'bucket',rows,header,launch)
            self.assertEqual(core_profile.capacity_plan(fixture,profile,(4,1))['bucket/c4']['status'],'SKIPPED_KV')
            self.assertEqual(match.fixed_plan(fixture,profile,(4,1),{'bucket':fixed},512)['bucket/c4']['status'],'READY')
            payload=dict(provenance=dict(prov,output_policy=match.POLICY,length_reference_sha256=h),requests=records,summary={'wall_s':1},resources={'samples':1})
            cell=src/'mtp3/bucket/c1.json';cell.parent.mkdir(parents=True);write_json(cell,payload)
            self.assertEqual(match.seed_baseline(src,dst,f,profile,'node7','0,1,2,3','sha256:abc'),0)
            self.assertEqual(match.seed_baseline(src,dst,f,profile,'node8','0,1,2,3','sha256:abc'),1)
            self.assertEqual(match.seed_baseline(src,dst,f,profile,'node8','0,1,2,3','sha256:abc'),0)
            match.check_results(payload,payload,fixed,h)
            wrong=dict(payload,requests=[dict(records[0],completion_tokens=27)]+records[1:])
            with self.assertRaises(ValueError): match.check_results(payload,wrong,fixed,h)

    def test_both_sse_arms_ignore_eos_and_reject_short_output(self):
        class Response:
            is_success=True
            headers={'content-type':'text/event-stream'}
            async def __aenter__(self): return self
            async def __aexit__(self,*_): pass
            async def aiter_lines(self):
                event={'choices':[{'token_ids':[1,2], 'finish_reason':'length'}], 'usage':{'prompt_tokens':2,'completion_tokens':2}}
                yield 'data: '+json.dumps(event)
                yield 'data: [DONE]'
        class Client:
            def stream(self,*_,json): self.payload=json; return Response()
        with patch.dict(os.environ,{'CORE_MTP_BACKEND':'pypto'},clear=True):
            for arm in ('mtp3','orthrus'):
                client=Client(); args=SimpleNamespace(arm=arm,model_name='test')
                row=dict(id='x',tokens=[3,4],fixed_output_tokens=2)
                result=asyncio.run(bench.completion(client,args,row,256,[]))
                self.assertEqual(result['completion_tokens'],2)
                self.assertEqual((client.payload['max_tokens'],client.payload['ignore_eos']),(2,True))
                with self.assertRaises(ValueError): asyncio.run(bench.completion(client,args,dict(row,fixed_output_tokens=3),256,[]))


if __name__=='__main__': unittest.main()
