"""Optional launch integration tests use TP4_SOURCE pointing at the pinned TP4 package."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import core_profile as core
from cpu_layout import order_nodes, split


class DeploymentTests(unittest.TestCase):
    def test_partition(self):
        cores = {n: {n % 4, n % 4 + 4} for n in range(8)}
        a, b = {0, 1, 4, 5}, {2, 3, 6, 7}
        self.assertEqual(split([a, b], cores, ("", "")), [a, b])
        self.assertEqual(split([a | b], cores, ("", "")), [{0, 2, 4, 6}, {1, 3, 5, 7}])
        self.assertEqual(split([a, b], cores, ("2-3,6-7", "0-1,4-5")), [b, a])
        for pair in (("0", "4"), ("0", "8"), ("0", "0")):
            with self.assertRaises(ValueError):
                split([a, b], cores, pair)

    def test_reversed_pci_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            pci, snapshot = Path(tmp), ""
            for card in range(8):
                addr = f"0000:{card+1:02X}:00.0"
                snapshot += f"| {card}  910B3 | OK |\n| 0 | {addr} |\n"
                (pci / addr.lower()).mkdir()
                (pci / addr.lower() / "numa_node").write_text(str((3 - card // 2) * 2))
            self.assertEqual(set(order_nodes(range(8), snapshot, pci)[:4]), {4, 5, 6, 7})
            with self.assertRaises(ValueError):
                order_nodes(range(8), snapshot[:-18], pci)

    def test_incompatible_flags(self):
        with patch.dict(os.environ, LONG_VERIFY_WIDTH="16"):
            with self.assertRaises(ValueError):
                core.profile("speed", (16,))
            flags = core.switches(core.profile("longswe", (8,)))
            self.assertTrue(flags["ORTHRUS_STATIC_NZ"] and flags["ORTHRUS_DEVICE_LOOP"])
            self.assertFalse(flags["ORTHRUS_DRAFT_BF16"] or flags["PYPTO_ORTHRUS_COMPACT_BANKS"])
        p = core.blueprint_profile((16,), 262144, 2048, True)
        self.assertTrue(core.switches(p)["ORTHRUS_DUAL_PREFIX"])
        with self.assertRaises(ValueError):
            core.switches(dict(p, kv=524288))

    @unittest.skipUnless(os.getenv("TP4_SOURCE"), "Set TP4_SOURCE for upstream launcher checks")
    def test_launcher(self):
        source = Path(os.environ["TP4_SOURCE"]).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copy(source / "run.sh", root)
            (root / "serving").symlink_to(source / "serving")
            (root / "manifest.json").write_text('{"block_size":16}')
            with patch.dict(os.environ, PYPTO_ORTHRUS_CACHE_TASK_ARGS="0"):
                profiles = [core.profile("w8", (1,))]
                self.assertFalse(profiles[0]["cache_task_args"])
            for group in ((1,), (4, 8), (16,), (32,)):
                for suite in (*core.WIDTHS, "deepspec", "speed", "longswe"):
                    profiles.append(core.profile(suite, group))
                if max(group) <= 8:
                    profiles.append(core.profile("deepspec-w8", group))
                    for budget in core.LONG_POOLS:
                        profiles.append(dict(core.profile("speed", group), kv=budget))
                        profiles.append(dict(core.profile("longswe", group), kv=budget))
                for prefix in (True, False):
                    profiles.append(core.blueprint_profile(group, 262144, 2048, prefix))
                if max(group) <= 8:
                    with patch.dict(os.environ, LONG_VERIFY_WIDTH="16"):
                        profiles.append(core.profile("speed", group))
            for group in ((1,), (4,), (8,), (16,), (32,)):
                profiles.append(core.blueprint_profile(group, 262144, 262143, True))
                profiles.append(core.blueprint_profile(group, 262144, 4096, False))
                if max(group) <= 8:
                    profiles.append(core.blueprint_profile(group, 4096, 2048, False))
                    with patch.dict(os.environ, LONG_VERIFY_WIDTH="16"):
                        profiles.append(core.profile("longswe", group))
            with patch.dict(os.environ, CORE_DRAFT_WINDOW_TOKENS="8192"):
                for group in ((1,), (4, 8)):
                    for suite in core.LONG:
                        for width in ("8", "16"):
                            with patch.dict(os.environ, LONG_VERIFY_WIDTH=width):
                                profiles.append(dict(core.profile(suite, group), kv=1048576))
            for p in profiles:
                with self.subTest(profile=p):
                    env = dict(PATH=os.environ["PATH"], PYTHON=sys.executable)
                    args = ["bash", "run.sh", "--model-root", tmp, "--devices", "0,1,2,3",
                            "--tp", "4", "--kv-page-tokens", "128", "--max-num-seqs", str(p["slots"]),
                            "--max-model-len", str(p["context"]), "--max-output-tokens", str(p["output"]),
                            "--max-num-batched-tokens", str(p["step"]), "--mixed-prefill-chunk-tokens", "0",
                            "--kv-admission-budget-tokens", str(p["kv"]),
                            "--prefix-cache", str(int(p.get("prefix", False))), "--check-config"]
                    result = subprocess.run(args + ["--speculative-method", "orthrus", "--orthrus-head", tmp,
                            "--orthrus-dual-view", str(int(p["dual"])), "--orthrus-verify-max-candidates", str(p["cap"])]
                            + (["--orthrus-draft-window-tokens", str(p["draft_window_tokens"])]
                               if p.get("draft_window_tokens") else [])
                            + (["--prefix-cache-entries","16","--mixed-prefill-chunk-tokens","512"]
                               if p.get("prefix") and p["dual"] else []),
                                            cwd=tmp, env=env, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    cfg = json.loads(result.stdout)
                    core.check_config(cfg, p)
                    cfg["orthrus"]["short_split_verify"] = not cfg["orthrus"]["short_split_verify"]
                    with self.assertRaisesRegex(ValueError, "short_split_verify"):
                        core.check_config(cfg, p)
                    if "prefix" in p:
                        ar = subprocess.run(args + ["--speculative-method", "none"], cwd=tmp,
                                            env=dict(PATH=os.environ["PATH"], PYTHON=sys.executable),
                                            capture_output=True, text=True)
                        self.assertEqual(ar.returncode, 0, ar.stderr)
                        ar_cfg = json.loads(ar.stdout)
                        for key in ("max_num_seqs", "max_model_len", "kv_admission_budget_tokens", "prefix_cache"):
                            self.assertEqual(cfg[key], ar_cfg[key])


if __name__ == "__main__":
    unittest.main()
