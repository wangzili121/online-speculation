import os
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch
import core_profile
import retake_baseline

report = import_module('agentx-dynamic-quick-report')


class DynamicQuickTests(unittest.TestCase):
    def test_profiles_and_baseline(self):
        common = dict(CORE_PR28='1',CORE_PR27='1',CORE_MTP_BACKEND='pypto',CORE_WAVE5_PAIR='1',LONG_VERIFY_WIDTH='16')
        with patch.dict(os.environ, common, clear=True):
            old=core_profile.profile('speed',(4,8))
        with patch.dict(os.environ, dict(common,CORE_DYNAMIC_QUICK='1',CORE_PR28_RING_FIX='1',
                            CORE_DRAFT_WINDOW_TOKENS='8192',CORE_DRAFT_WINDOW_POLICY='mean'), clear=True):
            new=core_profile.profile('speed',(4,8))
            self.assertTrue(new['dynamic_block'] and new['entropy_wave_packing'] and new['compact_heap'])
            self.assertEqual(retake_baseline.comparable(old,True),retake_baseline.comparable(new,True))
            self.assertNotEqual(retake_baseline.comparable(old,True),retake_baseline.comparable(dict(new,kv=2),True))
        with patch.dict(os.environ, dict(common,CORE_DYNAMIC_QUICK='1',CORE_GROUPED_CLOSED='1',
                            CORE_PR28_AGENTX_FIXED='1',CORE_AGENTX_SERVER_SLOTS='32',CORE_AGENTX_KV_BUDGET='1638400',
                            CORE_DRAFT_WINDOW_TOKENS='8192',CORE_DRAFT_WINDOW_POLICY='mean',CORE_PAGED_HISTORY_NZ='1'),clear=True):
            p=core_profile.blueprint_profile((32,),262144,262143,True,agentx_width=16)
            self.assertEqual((p['slots'],p['kv'],p['cap'],p['dual'],p['compact_heap']),(32,1638400,15,False,True))

    def test_width_shares(self):
        before={'dynamic_width':{'executed_waves':{'4':{'4':1},'8':{},'16':{'8':3}}}}
        after={'dynamic_width':{'executed_waves':{'4':{'4':3},'8':{'8':3},'16':{'8':8}}}}
        self.assertEqual(report.delta_waves(before,after),[20,30,50])

    def test_progress_start(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('builtins.print') as out:
                report.progress(Path(folder))
            self.assertLessEqual(out.call_count,10)


if __name__=='__main__': unittest.main()
