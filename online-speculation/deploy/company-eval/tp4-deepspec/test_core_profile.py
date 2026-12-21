"""Run from tp4-deepspec with python3 -m unittest test_core_profile."""

import argparse
import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import bench
import core_profile as core
from prepare import digest


class CoreTests(unittest.TestCase):
    def test_short(self):
        for counts, slots, dual, cap in (((1, 4, 8), 8, False, 15), ((16,), 16, True, 7), ((32,), 32, True, 7)):
            p = core.profile("short", counts)
            self.assertEqual((p["slots"], p["dual"], p["cap"]), (slots, dual, cap))
            self.assertEqual(p["vllm_capture_sizes"][-1], 4 * slots)
            self.assertEqual(p["kv"], slots * 4096)
            self.assertEqual(p["step"], 1024 if dual else 2048)

    def test_agentx_client_32_with_eight_service_slots(self):
        env = dict(CORE_PR28="1", CORE_PR27="1", CORE_MTP_BACKEND="pypto",
                   CORE_AGENTX_SERVER_SLOTS="8", CORE_PR28_AGENTX_FIXED="1",
                   CORE_AGENTX_KV_BUDGET="1638400", CORE_GROUPED_CLOSED="0",
                   CORE_DRAFT_WINDOW_TOKENS="8192", CORE_DRAFT_WINDOW_POLICY="mean",
                   CORE_PAGED_HISTORY_NZ="1", CORE_WAVE5_PAIR="1")
        with patch.dict("os.environ", env, clear=True):
            p = core.blueprint_profile((32,), 262144, 262143, True, agentx_width=16)
            self.assertEqual((p["slots"], p["kv"], p["step"], p["cap"], p["dual"],
                              p["prefix_entries"], p["compact_heap"], p["reserve_prefill"]),
                             (8, 1638400, 4096, 15, False, 64, True, False))
            with tempfile.TemporaryDirectory() as root:
                import blueprint
                path = Path(root) / "plan.json"
                blueprint.plan(argparse.Namespace(concurrency="32", wave2=True,
                                                   long_fused_vocab=False, out=path))
                plan = json.loads(path.read_text())
                self.assertEqual((plan["agentx_concurrency"], plan["max_active"]), ([32], 8))
        with patch.dict("os.environ", dict(env, CORE_PR28_AGENTX_FIXED="0"), clear=True):
            with self.assertRaises(ValueError):
                core.blueprint_profile((32,), 262144, 262143, True, agentx_width=16)

    def test_widths_share_baselines(self):
        for counts in ((1,), (4, 8), (16,), (32,)):
            narrow, full = (core.profile(s, counts) for s in core.WIDTHS)
            self.assertEqual((narrow["cap"], full["cap"]), (7, 15))
            self.assertEqual(narrow["dual"], max(counts) >= 16)
            self.assertFalse(full["dual"])
            for key in ("slots", "kv", "context", "output", "vllm_capture_sizes", "vllm_step", "vllm_async"):
                self.assertEqual(narrow[key], full[key])
            for profile in (narrow, full):
                self.assertEqual(core.datasets({}, profile, False), core.RETEST)

    def test_optional_preemptions(self):
        client = Mock(get=AsyncMock(return_value=Mock()))
        base = "".join(f"{name}_total 2\n" for name in bench.METRICS.values())
        client.get.return_value.text = base
        self.assertNotIn("preemptions", asyncio.run(bench.counters(client, "mtp3")))
        client.get.return_value.text += 'vllm:num_preemptions_total{engine="0"} 3.0\n'
        self.assertEqual(asyncio.run(bench.counters(client, "mtp3"))["preemptions"], 3)

    def test_mixed_graphs_and_legacy_limits(self):
        for counts in ((4, 16), (16, 32), (32, 32), (0,), (9,)):
            with self.assertRaises(ValueError):
                core.profile("speed", counts)
        with self.assertRaises(argparse.ArgumentTypeError):
            bench.parse_concurrency("8,16")
        self.assertEqual(bench.parse_concurrency("32", allow_wide=True), (32,))

    def test_runtime_does_not_confuse_physical_block_and_cap(self):
        data = dict(method="orthrus", block_size=16, candidates=15, verify_mode="direct",
                    verify_max_candidates=7, dual_view=dict(waves=9))
        client = Mock(get=AsyncMock(return_value=Mock()))
        client.get.return_value.json.return_value = {"tp4": {"speculative": data}}
        with self.assertRaisesRegex(ValueError, "candidate cap"):
            asyncio.run(bench.counters(client, "orthrus", core.profile("short", (8,))))
        p = core.profile("speed", (32,))
        counts = asyncio.run(bench.counters(client, "orthrus", p))
        self.assertEqual(counts["dual_view_waves"], 9)
        del data["dual_view"]
        with self.assertRaisesRegex(ValueError, "geometry"):
            asyncio.run(bench.counters(client, "orthrus", p))

    def test_long_capacity_and_eos(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root)
            files = {}
            for name in ("config.json", "model.safetensors.index.json", "generation_config.json", "tokenizer.json"):
                data = json.dumps(dict(eos_token_id=17)).encode()
                (model / name).write_bytes(data)
                files[name] = digest(data)
            rows = [dict(id=str(i), tokens=[8] * 131072) for i in range(4)]
            fixture = dict(suite="longswe", context=262144, revision="test", max_tokens=4096,
                           source_sha256={"demo": digest(b"demo")}, rows={"demo": rows}, eos=[17], model_files=files)
            p = core.profile("longswe", (1, 4), fixture)
            core.check_fixture(fixture, p, (1, 4), model)
            with self.assertRaisesRegex(ValueError, "KV"):
                core.check_fixture(fixture, dict(p, kv=532480), (1, 4), model)
            rows[0]["fixed_output_tokens"] = 42
            with self.assertRaisesRegex(ValueError, "natural-EOS"):
                core.check_fixture(fixture, p, (1, 4), model)
