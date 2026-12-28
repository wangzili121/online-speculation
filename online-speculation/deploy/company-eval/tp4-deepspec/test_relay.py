import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import article_night as article
import clean_v2
import stop_legacy
with patch.dict(os.environ), patch.dict(sys.modules):
    sys.modules.pop("blueprint", None)
    import night
    import relay
    import v3_status
    import s4_repair

REV = "a" * 40


class Relay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.prior = self.root / "prior"
        self.prior.mkdir()
        self.result = self.root / "eval-step200-v2-test"
        self.old = self.root / "old"
        self.old.mkdir()
        for name in (".night.lock", ".campaign.lock"):
            (self.old / name).write_text("preserve")
        for p in (patch.dict(os.environ), patch.multiple(relay.initial, RUN=self.old, RESULTS=self.root,
                                                         HEAD=self.root / "head"),
                  patch.multiple(relay.node, ROOT=self.old, SOURCE=self.old, CANDIDATE=self.old),
                  patch.multiple(night, R=self.old, PH=self.old, BASE=self.old, STEP=None,
                                 SUPPLEMENT=False, PLAN=copy.deepcopy(night.PLAN))):
            p.start()
            self.addCleanup(p.stop)

    def complete(self):
        events = [dict(stage=0, name="wait-phase1", group="all", status="running")]
        events.extend(dict(stage=s, name="stage", group="all", status="partial") for s in (3, 4))
        events.extend(dict(stage=0, name="release", group=g, status="passed") for g in night.GROUPS)
        (self.prior / "summary.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (self.prior / "final-summary.txt").write_text("done")

    def test_wait_for_release_and_idle_without_writes(self):
        lock = self.old / ".campaign.lock"
        with lock.open("rb") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            def advance(_):
                if sleep.call_count == 1:
                    fcntl.flock(held, fcntl.LOCK_UN)
                if sleep.call_count == 2:
                    self.complete()
                self.assertLessEqual(sleep.call_count, 3)
            with patch.object(relay.time, "sleep", side_effect=advance) as sleep, \
                 patch.object(relay.initial, "idle", side_effect=[RuntimeError("busy"), {}]) as idle:
                with relay.handoff(self.prior):
                    self.assertEqual(sleep.call_count, 3)
                    self.assertEqual(idle.call_count, 2)
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(lock.read_text(), "preserve")
        self.assertFalse((self.prior / ".campaign.lock").exists())

    def test_no_reuse_or_mutation(self):
        self.result.mkdir()
        args = SimpleNamespace(step=200, results_dir=self.result, orthrus_rev=REV)
        with patch.object(relay, "handoff") as wait, self.assertRaisesRegex(RuntimeError, "fresh"):
            relay.node7(args)
        wait.assert_not_called()
        for bad in ("a" * 39, "HEAD", "a" * 40 + " ", "../" + REV):
            with self.assertRaises(ValueError):
                clean_v2.revision(bad)

    def test_scan_and_child_select_same_fresh_pairs(self):
        point = night.PLAN["static"][0]
        fixed = night.PLAN["fixed"][0]
        for item, arm in ((point, "mtp3"), (fixed, "orthrus")):
            slot = self.prior / "night" / item["group"] / "done" / arm / (item["name"] + ".json")
            data = dict(revision=night.PLAN[arm], training_step=200)
            if item == point:
                data.update(first_batch_ttft_ms_mean=2000, remaining_ttft_ms_mean=500)
            else:
                data["directory"] = str(self.prior / "out")
                case = fixed["case"]
                rows = [dict(metadata=dict(request_start_ns=i, benchmark_phase="profiling"),
                             metrics=dict(time_to_first_token=dict(value=4000 if i < case["concurrency"] else 250)))
                        for i in range(case["requests"])]
                rows.append(dict(metadata=dict(benchmark_phase="warmup")))
                path = self.prior / "out/aiperf/profile_export.jsonl"
                path.parent.mkdir(parents=True)
                path.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
            night.save(slot, data)
        report = relay.scan(self.prior, night.PLAN)
        self.assertEqual(report["static"], [point["name"]])
        self.assertEqual(report["fixed"], [fixed["name"]])
        self.assertEqual(len(report["points"]), 178)
        self.assertEqual(sum("unavailable" in r for r in report["points"]), 176)
        selected = relay.scan(self.prior, night.PLAN, relay.ANCHORS)
        for key, names in relay.ANCHORS.items():
            self.assertEqual(set(selected[key]), set(names) | set(report[key]))
            self.assertEqual(len(selected[key]), len(set(selected[key])))
        night.save(self.result / "retest.json", report)
        night.save(self.result / "manifest.json", dict(orthrus=REV))
        os.environ["NIGHT_CLEAN_REV"] = REV
        night.configure("v2", 200, self.result)
        self.assertEqual(night.PLAN["orthrus"], REV)
        for stage, row in ((3, point), (4, fixed)):
            self.assertEqual([a for _, a, _ in night.batches(stage, row["group"])], ["mtp3", "orthrus"])
        for group, duration in zip(night.GROUPS, (1800, 3600)):
            batches = list(night.batches(2, group))
            self.assertEqual([a for _, a, _ in batches], ["mtp3", "orthrus"])
            self.assertEqual(batches[0][2][0]["duration_s"], duration)
        self.assertEqual(night.env_for("long", "orthrus")["TP4_ORTHRUS_PREWARM"], "1")
        self.assertNotIn("CLEAN_V2", night.env_for("long", "mtp3"))
        for profile in ("short", "long"):
            self.assertFalse(set(night.env_for(profile, "orthrus")) & set(clean_v2.SCHEDULE_OVERRIDES))
        self.assertFalse((self.result / "night").exists())

    def build_head(self, step, prior):
        head = self.root / f"head-{step}"
        cache = self.root / f"tp2-{step}"
        shards = []
        for i in range(4):
            path = head / ("rank%d.pt" % i)
            night.save(path, i)
            shards.append(dict(name=path.name, rank=i, step=step, tp=4, block=32,
                               sha256=night.sha256(path)))
        hashes = {s["name"]: s["sha256"] for s in shards}
        raw = dict(shards=shards, input_rank_sha256=hashes, training_step=step, image_id="image",
                   path=str(head))
        night.save(prior / "manifest.json", dict(host="node7", head=raw, **{
            k: night.PLAN[k] for k in ("orthrus", "mtp3", "blueprint")}))
        night.save(prior / "service-identity.json",
                   dict(image="image", source=night.PLAN["orthrus"], head=str(cache)))
        night.save(cache / "manifest.json", dict(block_size=32, tp_size=2))
        ranks = {}
        for i in range(2):
            path = cache / ("rank%d.safetensors" % i)
            night.save(path, i)
            ranks[path.name] = night.sha256(path)
        meta = dict(training_step=step, input_tp=4, input_rank_sha256=hashes, rank_sha256=ranks)
        night.save(cache / "conversion.json", meta)
        night.save(prior / "head-conversion.json", meta)
        return raw, head, cache

    def test_handoff_to_real_preflight_and_child_overview(self):
        self.complete()
        raw, head, cache = self.build_head(200, self.prior)
        args = SimpleNamespace(step=200, results_dir=self.result, orthrus_rev=REV, head_dir=head)

        def fetch(rev, dest):
            self.assertEqual(rev, REV)
            night.save(dest / "source.json", dict(rev=rev))

        def greedy(head_path, image):
            self.assertEqual((head_path, image), (cache, "image"))
            for group, tokens in zip(night.GROUPS, (256, 128)):
                night.save(night.PH / group / "greedy.json", dict(tokens=tokens, mismatches=[], text_errors=[]))

        with patch.object(relay, "PRIOR", self.prior), patch.object(relay.initial, "idle"), \
             patch.object(night, "check_ports"), patch.object(relay.initial, "head_identity", return_value=raw), \
             patch.object(relay.node, "verify_blueprint"), patch.object(relay, "fetch", side_effect=fetch), \
             patch.object(clean_v2, "prepare", return_value={}), patch.object(relay.node, "run_phase1", side_effect=greedy), \
             patch.object(night, "cmd", return_value="image"), patch.object(night, "stage_run", return_value="passed") as stage:
            with patch.object(subprocess, "run") as runtime:
                relay.node7(args)
                self.assertIn("--check-runtime", runtime.call_args.args[0])
            self.assertEqual([x.args[0] for x in stage.call_args_list], [2, 3, 4])
            for window in night.PLAN["windows"]:
                for path in night.paired(window["group"], window):
                    night.save(path, dict(tok_s=400, ttft=dict(avg=120, p50=100, p95=240)))
            # The child also needs a test-only results root in place of the node7 mount.
            command = ("import runpy, sys, newtpf_phase0 as p; "
                       "p.RESULTS = p.Path(sys.argv[1]); sys.argv = ['night.py', 'overview']; "
                       "runpy.run_path('night.py', run_name='__main__')")
            output = subprocess.check_output([sys.executable, "-B", "-c", command, str(self.root)],
                                             cwd=night.HERE, text=True)
            self.assertIn("S0 384/384", output)
            self.assertIn("static 配对 0/5", output)
            command = ("import sys, newtpf_phase0 as p; p.RESULTS = p.Path(sys.argv[1]); "
                       "import night; night.configure('v2', 200, p.Path(sys.argv[2])); "
                       "print([x['name'] for x in night.PLAN['static'] if x['group'] == '4567'])")
            child = subprocess.check_output([sys.executable, "-B", "-c", command, str(self.root), str(self.result)],
                                            cwd=night.HERE, text=True)
            self.assertIn("throughput_100k-high_entropy/c16", child)
            self.assertNotIn("throughput_32k-high_entropy/c4", child)
            self.assertNotIn("strict_fifo", output)
            self.assertIn("1800s tok/s", output)
            self.assertIn("3600s tok/s", output)
            self.assertIn("TTFT avg/p50/p95 ms mtp3=120.0/100.0/240.0", output)
        self.assertEqual(night.read(self.result / "service-identity.json")["source"], REV)
        self.assertFalse((self.prior / "night").exists())

    def test_dual_node7_isolation_and_step500_fallback(self):
        self.complete()
        old200, _, cache200 = self.build_head(200, self.prior)
        old500, _, cache500 = self.build_head(500, self.old)
        args = SimpleNamespace(orthrus_rev=REV, steps=(200, 500), head_dir=None, results_dir=None)
        for step in args.steps:
            shutil.copytree(self.root / f"head-{step}", self.root / f"best_tpf_draft_step_{step}")
        def fetch(rev, dest):
            night.save(dest / "source.json", dict(rev=rev))
        calls = []
        def greedy(head, image):
            calls.append((night.STEP, head))
            for group, tokens in zip(night.GROUPS, (256, 128)):
                night.save(night.PH / group / "greedy.json", dict(tokens=tokens, mismatches=[], text_errors=[]))
        with patch.object(relay, "PRIOR", self.prior), patch.object(relay.initial, "WORK", self.root / "work"), \
             patch.object(relay.initial, "idle"), patch.object(night, "check_ports"), \
             patch.object(relay.initial, "head_identity", side_effect=[old200, old500]) as identity, \
             patch.object(relay.node, "verify_blueprint"), patch.object(relay, "fetch", side_effect=fetch), \
             patch.object(clean_v2, "prepare", return_value={}), patch.object(relay.node, "run_phase1", side_effect=greedy), \
             patch.object(night, "cmd", return_value="image"), patch.object(subprocess, "run"), \
             patch.object(night, "stage_run", return_value="passed") as stage:
            relay.node7(args)
        self.assertEqual([c.kwargs["head_dir"].name for c in identity.call_args_list],
                         ["best_tpf_draft_step_200", "best_tpf_draft_step_500"])
        self.assertEqual(calls, [(200, cache200), (500, cache500)])
        self.assertEqual([c.args[0] for c in stage.call_args_list], [2, 3, 4, 2])
        for step in args.steps:
            folder = self.root / f"eval-step{step}-v2-20261228"
            self.assertEqual(night.read(folder / "service-identity.json")["training_step"], step)
            matrix = night.read(folder / "night/matrix.json")
            self.assertEqual((len(matrix["static"]), len(matrix["fixed"])), (5, 1) if step == 200 else (0, 0))
            if step == 200:
                points = {p["name"]: p for p in matrix["static"]}
                for name, group in (("throughput_32k-high_entropy/c4", "0123"),
                                    ("throughput_100k-high_entropy/c16", "4567")):
                    self.assertEqual(points[name]["group"], group)
                    self.assertEqual(points[name]["cards"], matrix["groups"][group])
                    self.assertEqual(points[name]["arms"], ["mtp3", "orthrus"])
                self.assertEqual(matrix["fixed"][0]["name"], "cold-prefill-131072-c32")
            self.assertEqual([w["arms"] for w in matrix["windows"]], [["mtp3", "orthrus"]] * 2)
        night.PLAN["orthrus"] = relay.initial.ORTHRUS
        with patch.object(subprocess, "check_output", return_value=str(cache500)) as convert:
            head, meta = relay.checkpoint(self.root / "missing", old500, 500)
            self.assertEqual((head, meta["training_step"]), (cache500, 500))
            self.assertIn("prepare-head.sh", convert.call_args.args[0])
            with self.assertRaises(RuntimeError):
                relay.checkpoint(self.old, old200, 500)

    def test_s0_gate_then_agentx_and_only_selected_retests(self):
        self.result.mkdir()
        night.configure("v2", 200, self.result)
        night.PLAN["static"] = []
        with patch.object(relay.node, "run_phase1"), patch.object(night, "preflight") as gate, \
             patch.object(night, "stage_run", return_value="passed") as stage:
            gate.side_effect = RuntimeError("bad precision")
            with self.assertRaisesRegex(RuntimeError, "bad precision"):
                relay.run_stages(self.root, "image")
            stage.assert_not_called()
            gate.side_effect = None
            relay.run_stages(self.root, "image")
            self.assertEqual([x.args[0] for x in stage.call_args_list], [2, 4])

    def test_direct_v3_without_prior_summary_and_with_live_child_filters(self):
        raw, head, cache = self.build_head(200, self.prior)
        args = SimpleNamespace(steps=(200,), orthrus_rev=relay.FINAL_REV, head_dir=head,
                               results_dir=None, full_v3=True)
        def fetch(rev, dest):
            self.assertEqual(rev, relay.FINAL_REV)
            night.save(dest / "source.json", dict(rev=rev))

        def greedy(head_path, image):
            self.assertEqual((head_path, image), (cache, "image"))
            for group, tokens in zip(night.GROUPS, (256, 128)):
                night.save(night.PH / group / "greedy.json", dict(tokens=tokens, mismatches=[], text_errors=[]))

        scheduled = []
        def step(s, g, task, args, limit):
            phase = os.environ["NIGHT_PHASE"]
            profile, arm = args[-2:]
            rows = next(rows for p, a, rows in night.batches(s, g) if (p, a) == (profile, arm))
            scheduled.extend((phase, s, arm, x["name"]) for x in rows)
            return "partial" if phase == "quick" and s == 3 and arm == "orthrus" else "passed"

        with patch.object(relay, "PRIOR", self.prior), patch.object(relay.initial, "idle"), \
             patch.object(night, "check_ports"), patch.object(night, "wait_bind") as bind, \
             patch.object(relay.initial, "head_identity", return_value=raw), \
             patch.object(relay.node, "verify_blueprint"), patch.object(relay, "fetch", side_effect=fetch), \
             patch.object(clean_v2, "prepare", return_value={}), patch.object(relay.node, "run_phase1", side_effect=greedy), \
             patch.object(night, "cmd", return_value="image"), patch.object(subprocess, "run"), \
             patch.object(night, "reuse_lengths") as lengths, patch.object(night, "step", side_effect=step), \
             patch.object(night, "cleanup"), patch.object(relay, "completed") as completed:
            with self.assertRaisesRegex(RuntimeError, "incomplete pairs"):
                relay.node7(args)
            completed.assert_not_called()
            self.assertEqual([x.args[0] for x in bind.call_args_list], [18070, 19070])
            lengths.assert_called_once()
        self.assertEqual(night.R, self.root / "eval-step200-v3-20261228")
        self.assertFalse((self.prior / "final-summary.txt").exists())
        self.assertEqual(len(scheduled), 182)
        self.assertEqual(len({(stage, arm, name) for _, stage, arm, name in scheduled}), 182)
        for phase, s, count in (("quick", 3, 22), ("quick", 4, 4), ("agentx", 2, 2),
                                ("remaining", 3, 52), ("remaining", 4, 11)):
            rows = [(arm, name) for p, stage, arm, name in scheduled if p == phase and stage == s]
            self.assertEqual(len(rows), count * 2)
            self.assertEqual({a for a, _ in rows}, {"mtp3", "orthrus"})
            if phase == "quick":
                self.assertEqual({n for _, n in rows}, set(relay.QUICK["static" if s == 3 else "fixed"]))
        self.assertEqual([x["stage"] for x in night.read(night.R / "progress.json")["results"]], [3, 4, 2, 3, 4])
        self.assertTrue((night.R / "final-summary.txt").is_file())
        self.assertEqual(len(night.read(night.BASE / "matrix.json")["static"]), 74)
        self.assertEqual(len(night.read(night.BASE / "matrix.json")["fixed"]), 15)
        command = ("import sys, newtpf_phase0 as p; p.RESULTS=p.Path(sys.argv[1]); "
                   "import night; night.configure('v3',200,p.Path(sys.argv[2])); "
                   "print(len(night.phase_points('static')),len(night.phase_points('fixed')))")
        for phase, expected in (("quick", "22 4"), ("remaining", "52 11")):
            out = subprocess.check_output([sys.executable, "-B", "-c", command, str(self.root), str(night.R)],
                                          cwd=night.HERE, env=dict(os.environ, NIGHT_PHASE=phase), text=True)
            self.assertEqual(out.strip(), expected)
        with patch("builtins.print") as output:
            v3_status.progress(night.R)
        self.assertLessEqual(output.call_count, 9)

    def test_plan_b_only_imports_valid_mtp3_and_skips_remeasurement(self):
        night.configure("v3", 200, self.result)
        night.save(night.R / "manifest.json", dict(orthrus=relay.FINAL_REV))
        night.save(night.R / "retest.json", relay.full_plan(self.prior))
        cases = {x["name"]: x for key in ("static", "fixed", "windows") for x in night.PLAN[key]}

        def source(name, **kw):
            x = cases[name]
            g = x["group"]
            src = self.prior / "night" / g / "done/mtp3" / (name + ".json")
            data = dict(group=g, arm="mtp3", training_step=200, revision=relay.initial.MTP3, tok_s=50)
            if "dataset" in x:
                vec = night.BASE / "lengths" / (x["dataset"] + ".json")
                night.save(vec, dict(origin="frozen"))
                data.update(lengths=night.sha256(vec), origin="frozen", output_len_diff=0,
                            requests=64, first_batch_ttft_ms_mean=500, remaining_ttft_ms_mean=300)
            elif "case" in x:
                folder = self.prior / "night" / g / "out" / name
                data["directory"] = str(folder)
                night.save(folder / "validation.json", dict(passed=kw.pop("passed", True), metrics={}))
            data.update(kw)
            night.save(src, data)
            return src

        source("gsm8k/c1")
        source("gsm8k/c4", first_batch_ttft_ms_mean=18700)
        source("gsm8k/c8", first_batch_ttft_ms_mean=1500, remaining_ttft_ms_mean=500)
        source("gsm8k/c16", first_batch_ttft_ms_mean=1499, remaining_ttft_ms_mean=500)
        source("gsm8k/c32", revision=REV)
        source("math500/c1", tok_s=0)
        source("math500/c4", group="bad")
        source("math500/c8", lengths="different")
        source("longswe-32k/c32", requests=32, remaining_ttft_ms_mean=None)
        source("initial-concurrency1-isl128")
        source("cold-prefill-131072-c32", passed=False)
        source("agentx-1800")
        before = {p: p.read_bytes() for p in self.prior.rglob("*.json")}
        relay.import_mtp3(self.prior)
        self.assertEqual(before, {p: p.read_bytes() for p in self.prior.rglob("*.json")})
        manifest = night.read(night.R / "manifest.json")
        self.assertEqual(manifest["reused_mtp3_from"], str(self.prior))
        imported = {x["name"] for x in manifest["reused_mtp3"]}
        self.assertEqual(imported, {"gsm8k/c1", "gsm8k/c16", "longswe-32k/c32", "initial-concurrency1-isl128"})
        self.assertEqual(len(manifest["rerun_mtp3"]), 85)
        for item in manifest["reused_mtp3"]:
            self.assertEqual(night.sha256(Path(item["source"])), item["sha256"])
            self.assertFalse(night.paired(item["group"], cases[item["name"]])[1].exists())
        self.assertFalse(night.paired("0123", cases["agentx-1800"])[0].exists())
        for name in ("gsm8k/c4", "gsm8k/c8", "cold-prefill-131072-c32"):
            self.assertFalse(night.paired(cases[name]["group"], cases[name])[0].exists())
        with patch.object(night, "boot") as boot:
            for name in imported:
                row = cases[name]
                stage = 3 if "dataset" in row else 4
                self.assertEqual(night.unit(stage, row["group"], "long", "mtp3", [row]), 0)
            boot.assert_not_called()

    def test_direct_rejects_busy_lock_or_cards(self):
        with (self.old / ".campaign.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "holds the lock"), relay.handoff(self.prior, direct=True):
                self.fail()
        with patch.object(relay.initial, "idle", side_effect=RuntimeError("busy")), \
             self.assertRaisesRegex(RuntimeError, "busy"), relay.handoff(self.prior, direct=True):
            self.fail()

    def test_stop_legacy_scope(self):
        expected = {"newtpf.overnight=" + str(self.prior / "night" / g) for g in night.GROUPS}
        expected.update("qwen38.deepspec.run=" + str(self.prior / "phase1" / g) for g in night.GROUPS)
        self.assertEqual(set(stop_legacy.labels([self.prior])), expected)
        with patch.object(stop_legacy, "argv", return_value=["python3", "unrelated.py"]):
            with self.assertRaisesRegex(RuntimeError, "identity"):
                stop_legacy.supervisor(123, self.root / "night.py", ["run"])
        with patch.object(stop_legacy, "containers", side_effect=[["old"], [], []] + [[]]*6), \
             patch.object(subprocess, "run", return_value=Mock(returncode=0)) as docker:
            stop_legacy.stop_containers([self.prior])
            self.assertEqual(docker.call_args.args[0], ["docker", "stop", "-t", "45", "old"])

    def test_stop_auto_remove_race_requires_empty_label(self):
        with patch.object(stop_legacy, "labels", return_value=["newtpf.overnight=old"]):
            for remaining in ([], ["old"]):
                with self.subTest(remaining=remaining), \
                     patch.object(stop_legacy, "containers", side_effect=[["old"], ["old"], remaining]), \
                     patch.object(subprocess, "run", side_effect=[Mock(returncode=0), Mock(returncode=1)]) as docker:
                    if remaining:
                        with self.assertRaisesRegex(RuntimeError, "still present"):
                            stop_legacy.stop_containers([self.prior])
                    else:
                        stop_legacy.stop_containers([self.prior])
                    self.assertEqual(docker.call_args.args[0], ["docker", "rm", "old"])
                    self.assertFalse(docker.call_args.kwargs.get("check", False))

    def test_repair_isolated_validated_pairs_only(self):
        night.configure("v3", 200, self.result)
        work = night.R / "s4-repair"
        manifest = dict(mtp3=relay.initial.MTP3, orthrus=relay.FINAL_REV, reused_mtp3=[])
        point = night.PLAN["fixed"][0]
        group, name = point["group"], point["name"]
        night.save(night.R / "service-identity.json", dict(image="image"))
        for arm, path in zip(point["arms"], night.paired(group, point)):
            directory = night.BASE / group / arm / name
            night.save(directory / "validation.json", dict(passed=True, metrics={}))
            night.save(path, dict(revision=manifest[arm], arm=arm, group=group, training_step=200,
                                  tok_s=1, directory=str(directory)))
        results, errors = {}, {}
        def fake_docker(args, **kwargs):
            self.assertIn(str(work / "candidate") + ":/candidate:ro", args)
            self.assertIn("qwen38.deepspec.recheck=" + str(work / "comparison" / group / name), args)
            self.assertFalse(any(arg.startswith("newtpf.overnight=") for arg in args))
            self.assertNotIn("--device", args)
            night.save(work / "comparison" / group / name / "comparison.json", dict(passed=False))
            return Mock(returncode=2)
        with patch.object(subprocess, "run", side_effect=fake_docker) as run:
            s4_repair.recheck(night.R, work, manifest, results, errors)
            s4_repair.recheck(night.R, work, manifest, results, errors)
            run.assert_called_once()
        self.assertEqual(results, {name: "regression"})
        self.assertFalse(errors)
        self.assertFalse((night.BASE / group / "comparison").exists())
        self.assertEqual(night.read(work / "summary.json")["comparisons"], results)

    def test_repair_rejects_changed_measured_source(self):
        work = self.root / "repair"
        work.mkdir()
        def fetch(rev, dest):
            self.assertEqual(rev, relay.FINAL_REV)
            dest.mkdir()
            for file in ("README.md", "requirements.txt", "run.sh"):
                (dest / file).write_text(file)
        info = dict(head=str(self.root), files={"run.sh": "wrong"})
        with patch.object(relay, "fetch", side_effect=fetch), patch.object(clean_v2, "prepare"):
            with self.assertRaisesRegex(RuntimeError, "measured code"):
                s4_repair.candidate(work, info)
            self.assertFalse((work / "candidate").exists())
            info["files"]["run.sh"] = hashlib.sha256(b"run.sh").hexdigest()
            s4_repair.candidate(work, info)
            self.assertEqual(set(night.read(work / "identity.json")["added"]), s4_repair.EXTRA)
            (work / "candidate/run.sh").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "package changed"):
                s4_repair.candidate(work, info)

    def test_metrics_without_legacy_fields(self):
        cfg = dict(tp=4, dp=1, ep=1, max_model_len=262144, max_num_seqs=32, max_num_batched_tokens=4096,
                   kv_page_tokens=128, kv_pool_tokens=1835008, kv_admission_budget_tokens=1835008,
                   mtp_draft_count=0, prefix_cache=True, prefix_cache_entries=64, prefix_cache_policy="lru")
        spec = dict(method="orthrus", block_size=16, draft_block_rows=16, candidates=15,
                    dynamic_width=dict(widths=[4, 8, 16]), capacity_fallbacks=0, nonfinite_fallbacks=0,
                    rounds=10, accepted=30, proposed=50, closed_loop_calls=10, closed_loop_hits=7)
        cache = dict(admission_budget_pages=14336, host_snapshot_spills=0, host_snapshot_restores=0,
                     prefix_cache_hits_tokens=1024, prefix_cache_queries_tokens=4096)
        snapshot = dict(config=cfg.copy(), prefix_cache_enabled=True, requests=dict(errors=0, cancelled=0),
                        scheduler=dict(active=0, queued=0),
                        tp4=dict(state_slots=32, memory=[{}] * 4, speculative=spec, cache=cache))
        clean_v2.check_metrics(snapshot, cfg)
        for key in ("host_snapshot_spills", "host_snapshot_restores"):
            cache[key] = 1
            with self.assertRaises(RuntimeError):
                clean_v2.check_metrics(snapshot, cfg)
            cache[key] = 0
        del spec["closed_loop_calls"]
        with self.assertRaises(KeyError):
            clean_v2.check_metrics(snapshot, cfg)

    def test_node8_package_and_stage_a_pointer(self):
        def fake_fetch(rev, dest):
            self.assertEqual(rev, REV)
            dest.mkdir()
            (dest / "run.sh").write_text("stub")
        with patch.object(relay, "fetch", side_effect=fake_fetch):
            archive = relay.package(REV, self.root)
        with tarfile.open(archive) as pkg:
            names = set(pkg.getnames())
            self.assertIn("device_probe.py", names)
            self.assertIn("eval/clean_v2.py", names)
            self.assertEqual(pkg.extractfile("revision.txt").read().decode().strip(), REV)
            self.assertFalse(any("head" in name or "input" in name for name in names))
        base = self.root / "bundle"
        anchor = base / "tools-3f8396f/night-old"
        anchor.mkdir(parents=True)
        pointer = anchor.parent / "latest.txt"
        pointer.write_text(str(anchor))
        tools = base / ("tools-clean-v2-" + REV)
        tools.mkdir()
        (tools / "revision.txt").write_text(REV)
        def freeze(source, run):
            self.assertEqual(source, anchor)
            (run / "frozen-article-requests.jsonl").touch()
        def pair(run, group, job, image):
            night.save(run / job / "pair.json", dict(job=job, group=group, arms={}, status="passed"))
        with patch.multiple(article, ROOT=tools, BUNDLE=base, REV=article.REV, CLEAN=False), \
             patch.object(relay.initial, "command", return_value="node8"), patch.object(relay.initial, "idle"), \
             patch.object(article, "check_ports"), patch.object(article, "stage", return_value="image"), \
             patch.object(article, "freeze_anchor", side_effect=freeze), patch.object(article, "paired", side_effect=pair), \
             patch.object(article, "report", side_effect=lambda run: article.save(run / "summary.json", [])):
            self.assertEqual(article.main(True, REV), 0)
        self.assertEqual(pointer.read_text(), str(anchor))
        self.assertFalse((tools / "latest.txt").exists())
        self.assertTrue((tools / "latest-replay-v2.txt").exists())

    def test_dual_node8_replay_uses_one_anchor_and_lock(self):
        base = self.root / "bundle"
        anchor = base / "tools-3f8396f/night-old"
        anchor.mkdir(parents=True)
        pointer = anchor.parent / "latest.txt"
        pointer.write_text(str(anchor))
        night.save(anchor / "identity.json", dict(mtp3=relay.initial.MTP3))
        record = dict(code=200, ids=[1], usage=dict(completion_tokens=1),
                      body=dict(messages=[dict(role="user", content="test")]))
        (anchor / "A/mtp3/0123").mkdir(parents=True)
        article.write_lines(anchor / "A/mtp3/0123/http.jsonl", [record] * 220)
        roots = [base / f"tools-clean-v2-{REV}-step{s}" for s in (500, 200)]
        for root in roots:
            root.mkdir()
            (root / "revision.txt").write_text(REV)
        calls = []
        def pair(run, group, job, image):
            calls.append((article.head_dir(), job))
            with (base / ".campaign.lock").open("rb") as lock:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            night.save(run / job / "pair.json", dict(job=job, group=group, arms={}, status="passed"))
        with patch.multiple(article, ROOT=roots[0], BUNDLE=base, REV=article.REV, CLEAN=False), \
             patch.object(relay.initial, "command", return_value="node8"), patch.object(relay.initial, "idle"), \
             patch.object(article, "check_ports"), patch.object(article, "stage", return_value="image"), \
             patch.object(article, "freeze_anchor", wraps=article.freeze_anchor) as freeze, \
             patch.object(article, "paired", side_effect=pair):
            self.assertEqual(article.main(True, REV, (500, 200)), 0)
            freeze.assert_called_once()
        self.assertEqual(pointer.read_text(), str(anchor))
        self.assertEqual([h for h, _ in calls], [base / "head"] * 5 + [roots[1] / "head"] * 5)
        for batch in (calls[:5], calls[5:]):
            self.assertEqual({job for _, job in batch}, {"C1", "C4", "C8", "C16", "C32"})
        runs = [Path((r / "latest-replay-v2.txt").read_text().strip()) for r in roots]
        for name in ("anchor.json", "frozen-article-requests.jsonl"):
            self.assertEqual((runs[0] / name).read_bytes(), (runs[1] / name).read_bytes())

    def test_step200_only_replay_never_uses_step500_head(self):
        base = self.root / "bundle"
        anchor = base / "tools-3f8396f/night-old"
        anchor.mkdir(parents=True)
        (anchor.parent / "latest.txt").write_text(str(anchor))
        root = base / f"tools-clean-v2-{relay.FINAL_REV}-step200"
        root.mkdir()
        (root / "revision.txt").write_text(relay.FINAL_REV)
        calls = []

        def freeze(source, run):
            self.assertEqual(source, anchor)
            (run / "frozen-article-requests.jsonl").touch()

        def pair(run, group, job, image):
            calls.append((article.head_dir(), job))
            night.save(run / job / "pair.json", dict(job=job, group=group, arms={}, status="passed"))

        with patch.multiple(article, ROOT=root, BUNDLE=base, REV=article.REV, CLEAN=False), \
             patch.object(relay.initial, "command", return_value="node8"), patch.object(relay.initial, "idle"), \
             patch.object(article, "check_ports"), patch.object(article, "stage", return_value="image"), \
             patch.object(article, "freeze_anchor", side_effect=freeze), patch.object(article, "paired", side_effect=pair):
            self.assertEqual(article.main(True, relay.FINAL_REV, (200,)), 0)
        self.assertEqual({p for p, _ in calls}, {root / "head"})
        self.assertEqual({job for _, job in calls}, {"C1", "C4", "C8", "C16", "C32"})
        self.assertEqual(len(calls), 5)
        self.assertFalse((base / f"tools-clean-v2-{relay.FINAL_REV}-step500").exists())

    def test_step200_transfer_checks_hashes_and_remote_command(self):
        raw, _, head = self.build_head(200, self.prior)
        work = self.root / "work"
        work.mkdir()
        stage = self.root / ".clean-v2.abc123"
        def fetch(rev, dest):
            night.save(dest / "source.json", dict(rev=rev))
        with patch.object(relay, "PRIOR", self.prior), patch.object(relay, "BUNDLE", self.root), \
             patch.object(relay.initial, "WORK", work), patch.object(relay.initial, "command", return_value=str(stage)), \
             patch.object(relay, "fetch", side_effect=fetch), patch.object(subprocess, "run") as run:
            relay.node8(REV, (500, 200))
            scp, remote = run.call_args_list
            self.assertEqual(scp.args[0][0], "scp")
            self.assertEqual({Path(p).name for p in scp.args[0][-7:-1]},
                             {"package.tgz", "manifest.json", "conversion.json", "tp4.json",
                              "rank0.safetensors", "rank1.safetensors"})
            script = remote.kwargs["input"]
            self.assertIn("500,200", remote.args[0])
            self.assertIn(night.sha256(head / "rank0.safetensors"), script)
            self.assertLess(script.index("sha256sum -c"), script.index("nohup"))
            self.assertNotIn("github.com", script)
            relay.node8(relay.FINAL_REV, (200,))
            solo = run.call_args
            self.assertEqual(solo.args[0][-3:-1], ["200", relay.FINAL_REV])
            self.assertIn('cd "$4-step$first"', solo.kwargs["input"])
            self.assertIn('first=${2%%,*}', solo.kwargs["input"])
            (head / "rank1.safetensors").write_text("bad")
            with self.assertRaisesRegex(RuntimeError, "Converted shard mismatch"):
                relay.node8(REV, (500, 200))
            self.assertEqual(run.call_count, 4)

    @unittest.skipUnless(os.getenv("TP4_CLEAN_V2"), "Set TP4_CLEAN_V2 to the local clean-v2 checkout")
    def test_real_check_config(self):
        source = Path(os.environ["TP4_CLEAN_V2"])
        private = self.root / "source"
        private.mkdir()
        for name in ("serving", "configs"):
            shutil.copytree(source / name, private / name)
        for name in ("run.sh", "pypto.pin", "launch_config.py"):
            shutil.copy2(source / name, private)
        head = self.root / "head"
        night.save(head / "manifest.json", dict(block_size=32))
        edits = clean_v2.prepare(private, head)
        self.assertLessEqual(set(edits), {"serving/orthrus/checkpoint.py", "serving/orthrus/config.py"})
        self.assertEqual(clean_v2.prepare(private, head), {})
        modules = {"scripts.evidence": Mock(), "validation.serving.service_process": Mock()}
        # Service Python is from the runtime image, independent of the Python 3.9 host.
        service_python = os.getenv("TP4_CLEAN_PYTHON", sys.executable)
        with patch.dict(sys.modules, modules), patch.dict(os.environ, CLEAN_V2="1", PYTHON=service_python):
            sys.modules.pop("newtpf_phase1", None)
            import newtpf_phase1 as phase
            with patch.object(phase, "MODEL", self.root):
                for long in (False, True):
                    for orth in (False, True):
                        args = phase.launch(long, 18070, orth)
                        if orth:
                            args[args.index("/head")] = str(head)
                        output = subprocess.check_output(["bash", *args, "--check-config"], cwd=private)
                        cfg = json.loads(output)
                        if orth:
                            clean_v2.check_config(cfg)
                            cfg["orthrus"].update(decode_quota_min=0.75, schedule_mode="strict_fifo")
                            clean_v2.check_config(cfg)
                            for key, invalid in (("decode_quota_min", -0.1), ("decode_quota_min", 1.1),
                                                 ("schedule_mode", "unknown")):
                                with self.assertRaises(RuntimeError):
                                    clean_v2.check_config(dict(cfg, orthrus=dict(cfg["orthrus"], **{key: invalid})))
                        self.assertEqual(cfg["prefix_cache"], long)
