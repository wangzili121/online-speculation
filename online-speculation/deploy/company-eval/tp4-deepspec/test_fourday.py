import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import fourday as run
import fourday_static as static
import pace_pair as pair


def stream(*choices):
    events = [{"choices": [choice]} for choice in choices]
    events.append({"choices": [], "usage": {"prompt_tokens": 64, "completion_tokens": 32}})
    return io.BytesIO(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n"
                              for event in events) + b"data: [DONE]\n\n")


class FourdayTests(unittest.TestCase):
    def test_cpu_profiles_are_device_free(self):
        profiles = run.profiles()
        self.assertEqual(len(set(profiles)), 11)
        with patch.object(run, "jit_dir", side_effect=AssertionError):
            for job in profiles:
                args = run.service(job, Path("/tmp/case"), None, Path("/model"), Path("/head"))
                self.assertIn("--network=none", args)
                self.assertIn("--runtime=runc", args)
                self.assertNotIn("--device", args)
                self.assertNotIn("--privileged", args)
                self.assertEqual(args[-1], "--check-config")
                if job.startswith("static-"):
                    self.assertEqual(args[-3:-1], ["--static", job.split("-")[-1]])

    def test_cpu_checks_skip_topology_and_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            client = root / "client"
            (client / "bin").mkdir(parents=True)
            (client / "bin/aiperf").touch()
            (client / "packages.txt").touch()
            (root / "client-pr28").write_text(str(client))
            cmds = []

            def execute(*args, **kwargs):
                cmds.append(args)
                if "--verify" in args:
                    return "offline tokenizer OK, AgentX 393 roots"
                return "0.13.0 /aiperf"

            with patch.object(pair, "AIP", root), patch.object(pair, "ROOT", root), \
                    patch.object(pair, "sha", return_value=pair.TRACE_SHA), \
                    patch.object(pair, "verify_image"), patch.object(pair.sp, "run"), \
                    patch.object(pair, "out", side_effect=execute), \
                    patch.object(pair, "topology", side_effect=AssertionError), \
                    patch.object(run.fcntl, "flock", side_effect=AssertionError):
                _, _, capacity = pair.check(engines=(), cpu_only=True,
                                            verified_assets=(root, root, {}))
            self.assertEqual(capacity, {})
            self.assertEqual(len(cmds), 2)
            for cmd in cmds:
                self.assertIn("--network=none", cmd)
                self.assertIn("--runtime=runc", cmd)
                self.assertNotIn("--device", cmd)
            self.assertIn("--verify", cmds[-1])

    def test_fallback_after_preflight_and_first_exit(self):
        head = "a"*40
        with patch.object(run, "release_head", return_value=head), \
                patch.object(run, "both_idle", return_value=True), \
                patch.object(run, "stage") as stage, \
                patch.object(run, "checks", side_effect=[ValueError("bad config"), "4567", "4567"]), \
                patch.object(run, "archive") as archive, patch.object(run, "compare"), \
                patch.object(run, "launch", side_effect=[{run.FIRST: 1}, {run.FIRST: 0}]) as launch:
            self.assertEqual(run.start_campaign(float("inf")), "4567")
            self.assertEqual(stage.call_args_list, [call(head), *map(call, run.FALLBACKS)])
            self.assertEqual(launch.call_args_list, [call(run.plan()[0], "4567", float("inf")),
                                                   call((None, run.FIRST), "4567", float("inf"))])
            self.assertEqual(archive.call_count, 2)
            self.assertTrue(archive.call_args.kwargs["first"])

    def test_candidate_deduplication(self):
        with patch.object(run, "release_head", return_value=run.FALLBACKS[0]):
            self.assertEqual(run.candidates(), list(run.FALLBACKS))
        with patch.object(run, "release_head", side_effect=OSError):
            self.assertEqual(run.candidates(), list(run.FALLBACKS))

    def test_vllm_comparison_does_not_overwrite_greedy_scan(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "D", Path(tmp)):
            for job, rate in (("sample-orthrus-short", 120), ("sample-vllm-short", 100),
                              ("scan-orthrus-short", 110), ("scan-mtp3-short", 100)):
                row = dict(fixture="same", tokens=1000, tok_s=rate)
                pair.save(run.D/(job+".results.json"), {"exit": 0, "points": {"gsm8k-c1-t0": row}})
            run.compare()
            self.assertEqual(pair.read(run.D/"comparison.json"),
                             {"sample-vllm/gsm8k-c1-t0": 20.0, "gsm8k-c1-t0": 10.0})

    @patch.object(static, "build_opener")
    def test_text_only_sampling(self, opener):
        opener.return_value.open.side_effect = [
            stream({"text": "测试"}, {"text": str(i)}) for i in range(3)
        ]
        static.probe_sampling(False)
        self.assertEqual(opener.return_value.open.call_count, 3)

    @patch.object(static, "build_opener")
    def test_sampling_rejects_identical_text_with_different_chunking(self, opener):
        opener.return_value.open.side_effect = [
            stream({"text": "测试"}), stream({"text": "测"}, {"text": "试"}),
            stream({"text": "测试"}, {"text": ""}),
        ]
        with self.assertRaisesRegex(ValueError, "temperature appears inactive"):
            static.probe_sampling(False)

    @patch.object(static, "build_opener")
    def test_token_ids_take_priority(self, opener):
        opener.return_value.open.return_value = stream({"text": "测试", "token_ids": [1, 2]})
        result = static.request(dict(tokens=[1]*64, limit=32), 1.0, "probe", 1)
        self.assertEqual(result["digest"], hashlib.sha256(json.dumps([1, 2]).encode()).hexdigest())

    def test_revision_refresh_removes_obsolete_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "orthrus"
            dest.mkdir()
            (dest / ".revision").write_text("old")
            (dest / "obsolete.py").touch()
            with patch.object(pair, "ROOT", root), patch.object(pair.sp, "run"), \
                    patch.object(pair, "out", return_value="new"):
                with self.assertRaisesRegex(ValueError, "existing revision"):
                    pair.fetch("orthrus", "new", "repo", "new")
                with self.assertRaises(FileNotFoundError):
                    pair.fetch("orthrus", "new", "repo", "new", refresh=True)
                self.assertTrue((dest / "obsolete.py").exists())

                def checkout(args, **kwargs):
                    if "checkout" in args:
                        source = Path(args[2]) / "pypto-serving-qwen3.8-27B-tp4"
                        (source / "serving/orthrus").mkdir(parents=True)
                        (source / "pypto.pin").write_text(pair.PIN)
                        for name in ("config.py", "checkpoint.py"):
                            (source / "serving/orthrus" / name).write_text("TRAINED_BLOCK_SIZES")

                pair.sp.run.side_effect = checkout
                pair.fetch("orthrus", "new", "repo", "new", refresh=True)
                self.assertEqual((dest / ".revision").read_text().strip(), "new")
                self.assertFalse((dest / "obsolete.py").exists())


if __name__ == "__main__":
    unittest.main()
