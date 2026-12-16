import json
import tempfile
import unittest
from pathlib import Path

import core_profile as core
import kv_audit


class AuditTests(unittest.TestCase):
    def test_real_page_metrics_and_alignment(self):
        line = ('vllm:cache_config_info{block_size="128",effective_attention_block_size="896",'
                'mamba_block_size="262144",kv_cache_size_tokens="2233810",'
                'enable_prefix_caching="False",gpu_memory_utilization="0.85"} 1.0')
        fields = kv_audit.vllm_config(line)
        self.assertEqual(fields["effective_attention_block_size"], 896)
        self.assertEqual(fields["kv_cache_size_tokens"], 2233810)
        rows = [dict(tokens=range(n)) for n in (12, 897, 900)]
        self.assertEqual(core.required_tokens(rows, 2, 1, 896), 3584)
        self.assertEqual(core.required_tokens(rows, 2, 1, 128), 2048)

    def test_physical_hbm(self):
        sample = """
| 0     910B3               | OK            | 92.9        37                0    / 0             |
| 0                         | 0000:C1:00.0  | 0           0    / 0          18972/ 65536         |
| 4     910B3               | OK            | 90.4        36                0    / 0             |
| 0                         | 0000:C2:00.0  | 0           0    / 0          21056/ 65536         |
"""
        self.assertEqual(kv_audit.hbm_snapshot(sample, ["4"]), {"4": dict(used_mb=21056, total_mb=65536)})

    def test_pair_plan_keeps_feasible_cells(self):
        counts = (1, 4, 8)
        fixture = dict(rows={"a": [dict(tokens=range(100000))] * 8})
        p = core.profile("speed", counts, fixture)
        self.assertEqual(p["kv"], core.LARGE_POOL)
        self.assertEqual(core.profile("speed", (4,), fixture)["kv"], 532480)
        fixture["rows"]["b"] = [dict(tokens=range(140000))] * 8
        plan = core.capacity_plan(fixture, p, counts)
        self.assertEqual(plan["a/c8"]["status"], "READY")
        self.assertEqual(plan["b/c4"]["status"], "READY")
        self.assertEqual(plan["b/c8"]["status"], "SKIPPED_KV")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "kv-plan.json").write_text(json.dumps(plan))
            kv_audit.plan_status(root)
            self.assertEqual((root / "resource-status.txt").read_text().strip(), "PARTIAL")

    def test_missing_or_nonzero_signals_are_not_clean(self):
        snapshot = {str(i): {"used_mb": 22000} for i in range(4)}
        record = dict(provenance=dict(cards="0,1,2,3", max_tokens=2048),
                      summary=dict(client_peak_in_flight=1))
        a = dict(record, resources=dict(effective_attention_block_size=896, kv_cache_size_tokens=65536,
                                        enable_prefix_caching="False", gpu_memory_utilization="0.85",
                                        ready_hbm_mb=snapshot))
        b = dict(record, health=dict(config=dict(kv_page_tokens=128)),
                 resources=dict(pool_pages=272, admission_budget_pages=256,
                                admission_watermark_pages=0, ready_hbm_mb=snapshot))
        clean = dict(concurrency=1, mtp3_preemptions=0, orthrus_capacity_fallbacks=0, orthrus_decode_grant_stalls=0)
        for key in (None, "mtp3_preemptions", "orthrus_capacity_fallbacks", "orthrus_decode_grant_stalls"):
            for value in (None, 1):
                row = dict(clean)
                if key:
                    row[key] = value
                kv_audit.audit(row, a, b, [dict(tokens=[1])])
                self.assertEqual(row["resource_status"], "REVIEW" if key else "PASS")
        del a["resources"]["effective_attention_block_size"]
        kv_audit.audit(clean, a, b, [dict(tokens=[1])])
        self.assertEqual(clean["resource_status"], "REVIEW")
