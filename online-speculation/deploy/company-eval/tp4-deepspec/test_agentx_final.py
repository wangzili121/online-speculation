import copy
import csv
import json
from importlib import import_module
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

agentx = import_module('blueprint-agentx')
report = import_module('agentx-final-report')


class FinalAgentXTests(unittest.TestCase):
    def test_live_configuration(self):
        graph = dict(block_size=16,verify_max_candidates=15,dual_view=False,compact_heap=True,
                     sharded_embedding=True,reserve_prefill=False,dynamic_block=True,entropy_wave_packing=True,
                     dynamic_widths=[4,8,16],draft_window_tokens=8192,draft_window_policy='mean',
                     pool_pages=14401,kv_bytes_per_rank=30201085952)
        env=dict(TP4_ORTHRUS_COMPACT_HEAP='1',TP4_ORTHRUS_SHARDED_EMBEDDING='1',
                 ORTHRUS_DYNAMIC_BLOCK='1',ORTHRUS_ENTROPY_WAVE_PACKING='1',TP4_ORTHRUS_RESERVE_PREFILL='0',TP4_PAGED_HISTORY_NZ='1',TP4_ORTHRUS_HOST_PREFIX_MIRROR='0')
        config=dict(tp=4,dp=1,ep=1,devices=[0,1,2,3],max_num_seqs=32,max_model_len=262144,
                    max_num_batched_tokens=4096,kv_page_tokens=128,kv_pool_tokens=1835008,
                    kv_admission_budget_tokens=1835008,mtp_draft_count=0,prefix_cache=True,prefix_cache_entries=64)
        tp=dict(state_slots=32,cache=dict(free_blocks=14400,used_blocks=0,admission_budget_pages=14336,admission_watermark_pages=16,host_snapshot_spills=0,host_snapshot_restores=0),
                memory=[dict(ring_heap_bytes=[0,0,1<<30,4<<30],target_kv_pool_bytes=30201085952) for _ in range(4)],
                speculative=dict(dynamic_width={'widths':[4,8,16]},entropy_wave_packing=True,sharded_embedding=True,
                                 embedding_shard_bytes=[248320*1280*2]*4,host_prefix_mirror_active=False,effective_prefix_entries=32))
        snapshot=dict(config=config,tp4=tp)
        deploy=dict(physical_cards=[0,1,2,3],pypto_kv_admission_tokens=1835008,orthrus_config=graph,
                    server_launch={'environment':env})
        agentx.check_ultimate_agentx(snapshot,deploy)
        for label, cards, overtakes in (("bounded", [0,1,2,3], 2), ("fifo", [4,5,6,7], 0)):
            active = copy.deepcopy(snapshot)
            active["scheduler"] = {"admission_policy": dict(adaptive_short_lane=True,
                max_overtakes=overtakes, hard_wait_ns=30_000_000_000)}
            configured = copy.deepcopy(deploy)
            configured["physical_cards"] = cards
            configured["server_launch"]["environment"].update(TP4_ORTHRUS_MAX_OVERTAKES=str(overtakes),
                TP4_ORTHRUS_HARD_WAIT_S="30")
            agentx.check_ultimate_agentx(active,configured,schedule_arm=label)
            active["scheduler"]["admission_policy"]["max_overtakes"] += 1
            with self.assertRaisesRegex(ValueError, "scheduler configuration"):
                agentx.check_ultimate_agentx(active,configured,schedule_arm=label)
        for section,key,value in [('cache','admission_budget_pages',14335),('speculative','embedding_shard_bytes',[1]*4),
                                  ('speculative','entropy_wave_packing',False), ('cache','host_snapshot_spills',1),('speculative','host_prefix_mirror_active',True),('speculative','effective_prefix_entries',64)]:
            bad=copy.deepcopy(snapshot);bad['tp4'][section][key]=value
            with self.assertRaises(ValueError): agentx.check_ultimate_agentx(bad,deploy)
        bad=copy.deepcopy(snapshot);bad['tp4']['memory'][0]['ring_heap_bytes'][2]=2<<30
        with self.assertRaises(ValueError): agentx.check_ultimate_agentx(bad,deploy)

    def test_four_way_report_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[]
            for label,tps in zip(report.VERSIONS,(84.22,83.04,84.54,65.09,85.00)):
                r=dict(version=label,cards='0,1,2,3',tok_s=tps,vs_mtp3_pct=100*(tps/84.22-1),TPOT_metric='time_per_output_token',
                       accepted_round=5, K4_wave_pct=10,K8_wave_pct=20,K16_wave_pct=70,prefix_hit_pct=76,HBM_GiB=62,errors=0,stalls=0,host_spills=0,host_restores=0,valid=True)
                for name in ('TTFT','TPOT'):
                    for stat in ('mean','p50','p95'): r[f'{name}_{stat}_ms']=1
                rows.append(r)
            report.write_table(root,rows)
            with (root/'agentx-comparison.tsv').open() as f:
                self.assertEqual(len(list(csv.DictReader(f,delimiter='\t'))),5)
            with patch('builtins.print') as out:
                report.progress(root)
            self.assertLessEqual(out.call_count,10)
            self.assertIn('1a54268',str(out.call_args_list))

    def test_exclusive_relay_gate_thresholds(self):
        relay = import_module('agentx-bounded-relay')
        row = dict(valid=True, errors=0, stalls=0, host_spills=0, host_restores=0,
                   HBM_GiB=63.499, tok_s=84.5)
        self.assertEqual(relay.blockers(row), [])
        for field, invalid in (('HBM_GiB',63.5), ('tok_s',84.499), ('valid',False),
                               ('errors',1), ('stalls',None), ('host_spills',1),
                               ('host_restores',1), ('tok_s',float('inf'))):
            with self.subTest(field=field, invalid=invalid):
                self.assertEqual(len(relay.blockers(dict(row, **{field:invalid}))), 1)

    def test_manual_quartet_script(self):
        script=Path(__file__).with_name('run-agentx-final.sh').read_text()
        self.assertIn('official|fixed)',script)
        self.assertIn('for c in 0 1 2 3;',script)
        self.assertNotIn('npu4.lock',script)
        self.assertNotIn('bash "$0" fixed',script)
        self.assertIn(report.REV,script)


if __name__=='__main__': unittest.main()
