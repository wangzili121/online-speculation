import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
import sys
from types import SimpleNamespace
from contextlib import nullcontext

import c64
import c64_monitor
with patch.dict(sys.modules, {"scripts.evidence": Mock(), "validation.serving.service_process": Mock()}):
    import newtpf_phase1
with patch.dict(os.environ), patch.dict(sys.modules):
    sys.modules.pop("blueprint", None)
    import night
import night_client


class C64(unittest.TestCase):
    def test_queue_is_opt_in(self):
        with patch.dict(os.environ, NIGHT_C64="1", CLEAN_V2="1"):
            for long in (False, True):
                for orth in (False, True):
                    args = night_client.launch(newtpf_phase1.launch, long, 18070, orth)
                    for flag, expected in (("--max-queued-requests", "128"),
                                           ("--max-num-seqs", "32"), ("--queue-timeout-s", "0")):
                        self.assertEqual(args[args.index(flag)+1], expected)
                    self.assertEqual("--enable-prefix-caching" in args, long)
                    self.assertEqual(args[args.index("--mtp-draft-count")+1], "0" if orth else "3")
            args = night.client_args("0123", "mtp3", "url", Path("/tmp/c64"), 1800, Path("/tmp"), "0")
            self.assertEqual(args[args.index("--concurrency")+1], "64")
            self.assertIn("NIGHT_C64=1", args)
        with patch.dict(os.environ, NIGHT_C64="0"):
            self.assertNotIn("--max-queued-requests", newtpf_phase1.launch(True, 18070, False))

    def test_reject_server_errors(self):
        snap = dict(config=dict(max_num_seqs=32, max_queued_requests=128, queue_timeout_s=0),
                    requests=dict(errors=0, cancelled=0), request_counters=dict.fromkeys(
                        ("queue_full", "queue_timeout", "execution_timeout", "device_timeout",
                         "runtime_error", "kv_capacity"), 0))
        c64_monitor.validate(snap, snap)
        for key in snap["request_counters"]:
            bad = json.loads(json.dumps(snap))
            bad["request_counters"][key] = 1
            with self.assertRaises(ValueError):
                c64_monitor.validate(snap, bad)

    def test_incremental_ar(self):
        with tempfile.TemporaryDirectory() as root, patch.object(night, "BASE", Path(root)):
            point = dict(dataset="gsm8k", cap=2048, rows=[
                dict(id="old", tokens=[1], fixed_output_tokens=7), dict(id="new", tokens=[2])], reused=1)
            with patch.object(c64, "send", return_value=({}, [dict(completion_tokens=8)])) as send:
                c64.freeze(night, (Path(root), None, None), point)
                self.assertEqual([row["id"] for row in send.call_args.args[4]], ["new"])
                self.assertEqual(send.call_args.args[-1], 1)
            vector = c64.read(Path(root)/"lengths/gsm8k.json")
            self.assertEqual(vector["rows"], [["old", 1, 7], ["new", 1, 8]])

    def test_symmetric_warmup(self):
        point = dict(dataset="gsm8k", name="gsm8k/c64", profile="short",
                     rows=[dict(id=str(i), tokens=[1, 2], fixed_output_tokens=4) for i in range(80)])
        server = (Path("/tmp"), "container", "url")
        with patch.object(night, "save"), patch.object(night, "sha256", return_value="fixture"):
            for arm in c64.ARMS:
                outputs = [(dict(namespace=ns, output_tokens=320, tok_s=1, prefix_cache_hits_tokens=0,
                                 first_batch_ttft_ms_mean=200, remaining_ttft_ms_mean=100), [])
                           for ns in ("warm", "test")]
                with patch.object(c64, "send", side_effect=outputs) as send:
                    c64.measure(night, "0123", server, point, arm)
                    warm, formal = [call.args[4] for call in send.call_args_list]
                    self.assertEqual(formal, point["rows"])
                    self.assertEqual([len(r["tokens"]) for r in warm], [2]*80)
                    self.assertEqual([r["fixed_output_tokens"] for r in warm], [4]*80)
                    self.assertTrue(all(r["tokens"] != [1,2] for r in warm))
                    if arm == "mtp3":
                        baseline = warm
                    else:
                        self.assertEqual(warm, baseline)

    def test_agentx_failure_still_starts_static(self):
        args = SimpleNamespace(data=Path("/data"), all_small=["longswe-32k"], skip=[])
        with tempfile.TemporaryDirectory() as root, patch.object(c64, "HERE", Path(root)/"eval"):
            with patch.object(c64.subprocess, "run", side_effect=[
                    SimpleNamespace(returncode=1), SimpleNamespace(returncode=0)]) as run:
                self.assertEqual(c64.overnight(args), 1)
                self.assertEqual([x.args[0][4] for x in run.call_args_list], ["agentx", "static"])
                self.assertIn("longswe-32k", run.call_args_list[1].args[0])

    def test_failed_point_restarts_service(self):
        jobs = [dict(dataset=name) for name in ("first", "second")]
        with tempfile.TemporaryDirectory() as root, patch.object(night, "BASE", Path(root)):
            with patch.object(c64, "server", side_effect=[nullcontext(1), nullcontext(2)]):
                with patch.object(c64, "measure", side_effect=[ValueError("test"), None]) as measure:
                    with patch.object(c64.traceback, "print_exc"):
                        c64.run_batch(night, "0123", "short", "mtp3", jobs)
                    self.assertEqual([c.args[2] for c in measure.call_args_list], [1, 2])
            for name, status in (("first","failed"), ("second","passed")):
                self.assertEqual(c64.read(Path(root)/"status"/name/"mtp3.json")["status"], status)

    def test_failed_agentx_arm_does_not_skip_other(self):
        with tempfile.TemporaryDirectory() as root, patch.object(night, "BASE", Path(root)):
            with patch.object(c64, "server", side_effect=[nullcontext((Path(root)/a, None, "url")) for a in c64.ARMS]):
                for a in c64.ARMS:
                    (Path(root)/a).mkdir()
                with patch.object(night, "run_profile", side_effect=[ValueError("test"), dict(tok_s=1)]):
                    with patch.object(c64.traceback, "print_exc"):
                        c64.agentx(night, "0123")
            self.assertTrue((Path(root)/"0123/done/orthrus/agentx-1800.json").exists())
            self.assertFalse((Path(root)/"paired/agentx-1800.json").exists())

    def test_long_warmup_is_capped_but_measurement_is_not(self):
        rows = [dict(id=str(i), tokens=[1] * (i+1), fixed_output_tokens=7 if i == 0 else 2000)
                for i in range(89)]
        point = dict(dataset="longswe-128k", name="longswe-128k/c64", profile="long", rows=rows)
        server = (Path("/tmp"), "container", "url")
        outputs = [(dict(namespace="warm", output_tokens=7+63*32, prefix_cache_hits_tokens=0), []),
                   (dict(namespace="formal", output_tokens=7+88*2000, tok_s=1,
                         first_batch_ttft_ms_mean=3600, remaining_ttft_ms_mean=900), [])]
        with patch.object(night, "save") as save, patch.object(night, "sha256", return_value="fixture"):
            with patch.object(c64, "send", side_effect=outputs) as send:
                c64.measure(night, "4567", server, point, "mtp3")
                warm, formal = [call.args[4] for call in send.call_args_list]
                self.assertEqual([len(r["tokens"]) for r in warm], list(range(1,65)))
                self.assertEqual([r["fixed_output_tokens"] for r in warm], [7]+[32]*63)
                self.assertEqual(formal, rows)
                self.assertEqual([call.args[-1] for call in send.call_args_list], [64,64])
                self.assertTrue(save.call_args.args[1]["first_batch_spike"])
        self.assertEqual(c64.synthetic(point), warm)
