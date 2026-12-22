import json
import os
import subprocess
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import core_profile

gate = import_module('agentx-f616-gate')


class DualAgentXTests(unittest.TestCase):
    def test_profile_capacity_scope(self):
        common = dict(CORE_PR28='1', CORE_PR27='1', CORE_MTP_BACKEND='pypto', CORE_WAVE5_PAIR='1',
                      CORE_PR28_AGENTX_FIXED='1', CORE_PR28_AGENTX_DUAL_F616='1',
                      CORE_DRAFT_WINDOW_TOKENS='8192', CORE_DRAFT_WINDOW_POLICY='mean', CORE_PAGED_HISTORY_NZ='1')
        for slots, capacity, valid in ((8, 1703936, True), (8, 1638400, True),
                                       (32, 1638400, True), (32, 1703936, False)):
            with patch.dict(os.environ, dict(common, CORE_AGENTX_SERVER_SLOTS=str(slots),
                            CORE_AGENTX_KV_BUDGET=str(capacity), CORE_GROUPED_CLOSED=str(int(slots == 32))), clear=True):
                if valid:
                    p = core_profile.blueprint_profile((32,), 262144, 262143, True, agentx_width=16)
                    self.assertEqual((p['slots'], p['kv'], p['cap'], p['dual']), (slots, capacity, 15, False))
                else:
                    with self.assertRaises(ValueError):
                        core_profile.blueprint_profile((32,), 262144, 262143, True, agentx_width=16)

    def test_gate_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp)
            cell = arm / 'c32'
            (cell / 'aiperf').mkdir(parents=True)
            def write(path, data):
                path.write_text(json.dumps(data))
            write(arm / 'deployment.json', dict(software=gate.REV+'/image', max_active=32, model_context=262144,
                    step_budget=4096, pypto_kv_admission_tokens=1638400, physical_cards=[0,1,2,3],
                    orthrus_config=dict(block_size=16, verify_max_candidates=15, dual_view=False,
                    draft_window_tokens=8192, draft_window_policy='mean', compact_heap=True, reserve_prefill=False)))
            write(cell / 'validation.json', dict(valid=True, submission_valid=True))
            write(cell / 'aiperf/profile_export_aiperf.json', {})
            row = dict(metadata=dict(phase_kind='profiling'), metrics=dict(output_sequence_length=dict(value=4)))
            (cell / 'aiperf/profile_export.jsonl').write_text(json.dumps(row)+'\n')
            def counters(n):
                return dict(tp4=dict(speculative=dict(nonfinite_fallbacks=2, capacity_fallbacks=n)))
            write(cell / 'metrics-before.txt', counters(3))
            write(cell / 'metrics-after.txt', counters(3))
            self.assertTrue(gate.check(arm, 32, 1638400)['pass'])
            write(cell / 'metrics-after.txt', counters(4))
            self.assertFalse(gate.check(arm, 32, 1638400)['pass'])
            write(cell / 'metrics-after.txt', counters(3))
            row['error'] = 'request failed'
            (cell / 'aiperf/profile_export.jsonl').write_text(json.dumps(row)+'\n')
            self.assertFalse(gate.check(arm, 32, 1638400)['pass'])

    def test_progress_before_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = subprocess.check_output(['python3', 'agentx-f616-progress.py', tmp], text=True)
            self.assertLessEqual(len(output.splitlines()), 15)
            self.assertIn('等待公共预检', output)


if __name__ == '__main__':
    unittest.main()
