import asyncio
import http.client
from types import SimpleNamespace
import night_client
import contextlib
import io
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

import os

with patch.dict(os.environ), patch.dict(sys.modules):
    sys.modules.pop("blueprint", None)
    import night as t


class DryRun(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        p = patch.multiple(t, R=self.root, BASE=self.root / "night", PH=self.root / "phase1")
        p.start()
        self.addCleanup(p.stop)
        for g in t.GROUPS:
            (t.BASE / g).mkdir(parents=True)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(t.n, "check_ports"))
        self.stack.enter_context(patch.object(t.n, "wait_bind"))
        self.stack.enter_context(patch.object(t, "warmup"))
        self.stack.enter_context(patch.object(t, "get", return_value={"pid": 100}))
        self.stack.enter_context(patch.object(t, "cmd", return_value="200"))
        self.stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def test_matrix(self):
        for g in t.GROUPS:
            u = list(t.batches(3, g))
            self.assertEqual(
                [(a, b) for a, b, _ in u],
                [(p, a) for p in ("long", "short") for a in ("mtp3", "orthrus")],
            )
            self.assertEqual(sum(len(rows) for _, _, rows in u), 74)
            for m, o in ((0, 1), (2, 3)):
                self.assertEqual(u[m][2], u[o][2])
                self.assertTrue(all(x["group"] == g for x in u[m][2]))
        self.assertEqual([len(list(t.batches(2, g))) for g in t.GROUPS], [3, 2])
        self.assertEqual(len(t.PLAN["fixed"]), 15)
        self.assertEqual(
            {
                s: sum(x["suite"] == s for x in t.PLAN["static"])
                for s in t.n.plan.SUITES
            },
            dict(speed=18, longswe=12, deepspec=44),
        )

    def test_commands_from_real_phase1_builder(self):
        folder = self.root / "src"
        folder.mkdir()
        (folder / "run.sh").touch()
        t.save(self.root / "head/conversion.json", dict(training_step=500))
        t.save(t.R / "service-identity.json", dict(head=str(self.root / "head")))
        with (
            patch.multiple(
                t.n, SOURCE=folder, CANDIDATE=folder, LOCK_DIR=self.root / "locks"
            ),
            patch.object(t.n.initial, "command", return_value="0-47"),
            patch.object(t.n.subprocess, "run", return_value=Mock(returncode=0)),
        ):
            for g in t.GROUPS:
                t.PH.mkdir(exist_ok=True)
                t.n.group(g, self.root / "head", "image", self.root / "fixture", t.PH)
                for s in (2, 3, 4):
                    for profile, arm, rows in t.batches(s, g):
                        args = t.options(
                            g,
                            profile,
                            arm,
                            self.root / "run",
                            "image",
                            t.template(g)["argv"],
                        )
                        self.assertTrue("--init" in args and "--rm" in args)
                        self.assertIn(str(self.root / "run") + ":/work:rw", args)
                        self.assertEqual(args.count("-w"), 1)
                        self.assertEqual(args[-3:], [str(t.PORT[g]), profile, arm])
                        self.assertIn(
                            "HCCL_IF_BASE_PORT="
                            + ("41000" if g == "0123" else "42000"),
                            args,
                        )
                        if arm == "mtp3":
                            self.assertIn(
                                "TP4_MTP_INTERLEAVE=" + str(int(profile == "long")),
                                args,
                            )
                            self.assertFalse(
                                any(v.startswith("TP4_ORTHRUS_") for v in args)
                            )
                        else:
                            self.assertIn("ORTHRUS_DYNAMIC_BLOCK=1", args)
                            self.assertIn("TP4_ORTHRUS_HOST_PREFIX_MIRROR=0", args)
                        for i, d in enumerate(g):
                            self.assertIn(
                                "/dev/davinci" + d + ":/dev/davinci" + str(i), args
                            )
                        if s != 3:
                            opts = t.client_args(
                                g,
                                arm,
                                "http://localhost",
                                self.root,
                                rows[0].get("duration_s"),
                                self.root,
                                "0-47",
                            )
                            self.assertIn("--init", opts)
                            self.assertNotIn("--unsafe-override", opts)
                            self.assertIn("AGENTX_FIXED32=0", opts)

    def test_timeout_and_scope(self):
        with self.assertRaises(sp.TimeoutExpired):
            t.run_child(
                [sys.executable, "-c", "import time;time.sleep(60)"],
                0.05,
                self.root / "log",
            )
        with (
            patch.object(t, "cmd", side_effect=["abc", ""]) as cmd,
            patch.object(t.sp, "run") as rm,
            patch.object(t, "wait_idle") as idle,
        ):
            t.cleanup("4567")
            self.assertIn("label=" + t.LABEL + str(t.BASE / "4567"), cmd.call_args.args)
            rm.assert_called_once_with(["docker", "rm", "-f", "abc"], timeout=50)
            idle.assert_called_once_with("4567")

    def test_stage_failure_does_not_block(self):
        with (
            patch.object(
                t, "run_child", side_effect=[sp.TimeoutExpired("bad", 1), 1, 0]
            ) as child,
            patch.object(t, "cleanup") as cleanup,
            patch.object(
                t, "reserve", side_effect=lambda g, **kw: contextlib.nullcontext()
            ),
        ):
            self.assertEqual(t.lane(2, "0123"), "partial")
            self.assertEqual(child.call_count, 3)
            self.assertEqual(cleanup.call_count, 3)

    def test_resume_and_reboot(self):
        g = "0123"
        p, a, rows = next(t.batches(3, g))
        server = Mock()
        server.poll.return_value = None

        def boot(*argv):
            return server, "docker", "url"

        with (
            patch.object(t, "boot", side_effect=boot) as start,
            patch.object(t, "cleanup") as stop,
            patch.object(
                t,
                "run_static",
                side_effect=[ValueError("injected"), dict(tok_s=1), dict(tok_s=2)],
            ) as client,
        ):
            self.assertEqual(t.unit(3, g, p, a, rows[:2]), 1)
            self.assertEqual(t.unit(3, g, p, a, rows[:2]), 0)
            self.assertEqual(client.call_count, 3)
            self.assertEqual(start.call_count, 3)
            self.assertEqual(stop.call_count, 1)
            self.assertLessEqual(len(t.overview().splitlines()), 15)

    def test_occupied_port_is_not_cleanup_failure(self):
        with (
            patch.object(t.n, "LOCK_DIR", self.root / "locks"),
            patch.object(t, "wait_idle"),
            patch.object(t, "check_ports"),
            patch.object(t.socket, "socket") as sock,
        ):
            with t.reserve("4567", bind=False):
                pass
            sock.assert_not_called()

    def test_ports_below_ephemeral_range(self):
        self.assertEqual(t.PORT, {"0123": 18070, "4567": 19070})
        with (patch.object(Path, "read_text", return_value="32768 60999"),):
            t.check_ports()
        with (patch.object(Path, "read_text", return_value="19070 60999"),):
            with self.assertRaises(RuntimeError):
                t.check_ports()

    def test_boot_bad_status_line(self):
        from http.client import BadStatusLine
        import newtpf_articles, native_mtp

        src = self.root / "src"
        src.mkdir()
        folder = self.root / "server"
        folder.mkdir()
        t.save(t.R / "service-identity.json", dict(image="image"))
        proc = Mock()
        proc.poll.return_value = None
        with (
            patch.object(newtpf_articles, "mtp3_source", return_value=src),
            patch.object(t, "template", return_value={"argv": []}),
            patch.object(
                t, "options", return_value=["--name", "trial", "--entrypoint", "bash"]
            ),
            patch.object(t.sp, "Popen", return_value=proc),
            patch.object(t.time, "sleep") as sleep,
            patch.object(native_mtp, "counters"),
            patch.object(
                t,
                "get",
                side_effect=[
                    BadStatusLine("GET /health HTTP/1.1"),
                    {"status": "ready"},
                    {"tp4": {}},
                ],
            ),
        ):
            _, _, url = t.boot("4567", "long", "mtp3", folder)
            self.assertEqual(url, "http://127.0.0.1:19070")
            self.assertEqual(proc.poll.call_count, 2)
            sleep.assert_called_once_with(5)

    def test_reserve_retries_eaddrinuse(self):
        import errno

        busy = OSError(errno.EADDRINUSE, "in use")
        with (
            patch.object(t.n, "LOCK_DIR", self.root / "locks"),
            patch.object(t, "wait_idle"),
            patch.object(t, "check_ports"),
            patch.object(t.socket, "socket") as sock,
            patch.object(t.time, "sleep") as sleep,
        ):
            bind = sock.return_value.__enter__.return_value.bind
            bind.side_effect = [busy, None]
            with t.reserve("4567"):
                pass
            self.assertEqual(bind.call_count, 2)
            sleep.assert_called_once_with(3)
            bind.side_effect = busy
            with patch.object(t.time, "monotonic", side_effect=[0, 0, 0, 0, 0, 0, 75]):
                with self.assertRaises(OSError):
                    with t.reserve("4567"):
                        pass

    def test_hot_retry_only_when_lane_finished(self):
        with (
            patch.object(
                t, "reserve", side_effect=lambda g, **kw: contextlib.nullcontext()
            ),
            patch.object(t, "lane", return_value="passed") as lane,
        ):
            t.record(2, "4567", "long-orthrus-s2", "running")
            t.fast_retry("4567")
            lane.assert_not_called()
            t.record(2, "4567", "long-orthrus-s2", "failed")
            t.fast_retry("4567")
            lane.assert_called_once_with(2, "4567")
            t.record(3, "all", "stage", "running")
            t.fast_retry("4567")
            self.assertEqual(lane.call_count, 1)

    def test_warm_each_concurrency_and_restart_cold(self):
        g = "0123"
        calls = []

        def boot(group, profile, arm, folder):
            calls.append("boot")
            return Mock(poll=lambda: None), folder.name, "url"

        def warm(url, c, ns):
            calls.append(("warm", c, ns))

        def run(*args):
            calls.append("measure")
            return dict(tok_s=1)

        with (
            patch.object(t, "boot", side_effect=boot),
            patch.object(t, "warmup", side_effect=warm),
            patch.object(t, "cleanup", side_effect=lambda group: calls.append("stop")),
            patch.object(t, "run_static", side_effect=run),
            patch.object(t, "run_profile", side_effect=run),
        ):
            profile, arm, rows = next(t.batches(3, g))
            picked = [next(x for x in rows if x["concurrency"] == c) for c in (1, 8)]
            picked.append(next(x for x in rows if x["concurrency"] == 1 and x != picked[0]))
            self.assertEqual(t.unit(3, g, profile, arm, picked), 0)
            self.assertEqual([x[1] for x in calls if isinstance(x, tuple)], [1, 8])
            self.assertTrue(all(x[2].startswith("warmup-") for x in calls if isinstance(x, tuple)))
            calls.clear()
            g = "4567"
            profile, arm, rows = next(t.batches(4, g))
            cold = next(x for x in rows if x["restart_before"])
            prev = next(x for x in rows if x["case"]["concurrency"] == 32 and x != cold)
            self.assertEqual(t.unit(4, g, profile, arm, [prev, cold]), 0)
            self.assertEqual(
                [x[0] if isinstance(x, tuple) else x for x in calls],
                ["boot", "warm", "measure", "stop", "boot", "warm", "measure"],
            )
            a, b = [t.read(t.paired(g, x)[0]) for x in (prev, cold)]
            self.assertNotEqual(a["container_name"], b["container_name"])
            self.assertNotEqual(a["warmup_namespace"], b["warmup_namespace"])
            self.assertEqual(b["server_pid"], 100)

    def test_cold_cache_baseline_and_in_point_hits(self):
        import blueprint

        x = next(row for row in t.PLAN["fixed"] if row["restart_before"])
        client = self.root / "client"
        (client / "bin").mkdir(parents=True)
        (client / ".ready").touch()
        (client / "bin/aiperf").touch()
        (self.root / "client-pr28").write_text(str(client))

        def aiperf(args, **kwargs):
            profile = Path(args[args.index("--artifact-dir") + 1]) / "profile_export_aiperf.json"
            t.save(
                profile,
                dict(
                    request_count=dict(avg=x["case"]["requests"]),
                    total_usage_completion_tokens=dict(avg=x["case"]["requests"]),
                    total_usage_prompt_tokens=dict(avg=1024),
                    total_usage_prompt_cache_read_tokens=dict(avg=128),
                    output_token_throughput=dict(avg=1),
                    error_summary=[],
                ),
            )
            return Mock(returncode=0)

        def run_client(args, **kwargs):
            with patch.object(blueprint.subprocess, "run", side_effect=aiperf):
                night_client.fixed(folder, "aiperf", "url")
            return Mock(returncode=0)

        with (
            patch.object(t, "AIP", self.root),
            patch.object(t, "template", return_value={"cpus": "0"}),
            patch.object(t.sp, "run", side_effect=run_client),
            patch.object(blueprint, "snapshot") as snapshot,
        ):
            for before, after in ((0, 128), (128, 128), (0, -1)):
                folder = self.root / f"cold-{before}-{after}"
                folder.mkdir()
                counters = iter([before, after])
                snapshot.side_effect = lambda url, path: t.save(
                    path, dict(tp4=dict(cache=dict(prefix_cache_hits_tokens=next(counters))))
                )
                if before or after < 0:
                    with self.assertRaises(RuntimeError):
                        t.run_profile("4567", "mtp3", x, folder, "url")
                else:
                    result = t.run_profile("4567", "mtp3", x, folder, "url")
                    self.assertEqual(result["prefix_cache_hits_tokens_before"], 0)
                    self.assertEqual(result["prefix_cache_hits_tokens"], 128)

    def test_static_namespace_per_measurement(self):
        g = "0123"
        x = next(z for z in t.PLAN["static"] if z["group"] == g)
        ds = x["dataset"]
        row = dict(id=1, tokens=[1])
        fixtures = {x["suite"]: (dict(rows={ds: [row]}, eos=[], max_tokens=16), "digest")}
        t.save(
            t.BASE / "lengths" / (ds + ".json"),
            dict(digest="digest", rows=[[1, 1, 2]], origin="frozen"),
        )
        seen = []

        def run(args, **kwargs):
            folder = self.root / Path(args[-1]).relative_to("/work")
            seen.append(t.read(folder / "case.json")["namespace"])
            t.save(folder / "output.json", dict(summary=dict(tok_s=1)))

        with patch.object(t.sp, "run", side_effect=run):
            for i, arm in enumerate(("mtp3", "orthrus", "mtp3")):
                t.run_static(g, arm, x, self.root, self.root / str(i), "container", "url", fixtures)
        self.assertEqual(len(set(seen)), 3)
        for ns, arm in zip(seen, ("mtp3", "orthrus", "mtp3")):
            self.assertTrue(ns.startswith(f"static-{ds}-c{x['concurrency']}-{arm}-"))
            self.assertLessEqual(len(ns), 64)

    def test_static_wire_and_counter_delta(self):
        sent = []

        class Stream:
            is_success = True
            headers = {"content-type": "text/event-stream"}

            async def aiter_lines(self):
                yield 'data: {"choices":[{"token_ids":[5],"finish_reason":"length"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}'
                yield "data: [DONE]"

        class Client:
            def __init__(self, **options):
                self.hits = 7

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                pass

            async def get(self, url):
                self.hits += 3
                data = dict(
                    tp4=dict(
                        cache=dict(prefix_cache_hits_tokens=self.hits),
                        speculative=dict(method="orthrus", block_size=16),
                    )
                )
                return Mock(json=lambda: data)

            @contextlib.asynccontextmanager
            async def stream(self, method, path, json, headers):
                sent.append((method, path, headers))
                yield Stream()

        ns = "static-gsm8k-c2-orthrus-test"
        rows = [dict(id=i, tokens=[2], fixed_output_tokens=1) for i in range(3)]
        t.save(
            self.root / "case.json",
            dict(
                arm="orthrus",
                url="url",
                namespace=ns,
                rows=rows,
                concurrency=2,
                max_tokens=1,
                eos=[],
            ),
        )
        with patch.dict(sys.modules, httpx=SimpleNamespace(AsyncClient=Client)):
            asyncio.run(night_client.static(self.root))
        self.assertEqual(sent, [("POST", "/v1/completions", {"x-pypto-cache-namespace": ns})] * 3)
        output = t.read(self.root / "output.json")
        summary = output["summary"]
        times = [r["ttft_ms"] for r in output["requests"]]
        self.assertEqual(summary["first_batch_ttft_ms_mean"], sum(times[:2]) / 2)
        self.assertEqual(summary["remaining_ttft_ms_mean"], times[2])
        self.assertEqual(summary["prefix_cache_hits_tokens"], 3)
        self.assertEqual(summary["namespace"], ns)

    def test_compare_failure_and_regression(self):
        evidence = SimpleNamespace(
            sha256=lambda path: "0" * 64, package_digest=lambda path: "1" * 64
        )
        case = next(x["case"] for x in t.PLAN["fixed"] if x["case"]["osl"] > 1)
        metrics = dict(
            time_to_first_token=dict(p50=1, p95=2), inter_token_latency=dict(p50=1, p95=2)
        )
        t.save(self.root / "input.json", dict(case=case, mtp3=metrics, orthrus=metrics))
        with (
            patch.dict(sys.modules, {"scripts.evidence": evidence}),
            patch.object(sp, "run") as run,
        ):
            run.return_value = Mock(stdout="", stderr="invalid numeric value None", returncode=2)
            with io.StringIO() as out, contextlib.redirect_stdout(out):
                self.assertEqual(night_client.compare_main(self.root), 1)
                self.assertIn("invalid numeric value None", json.loads(out.getvalue())["error"])
            run.return_value = Mock(stdout='{"passed":false}', stderr="", returncode=2)
            with io.StringIO() as out, contextlib.redirect_stdout(out):
                self.assertEqual(night_client.compare_main(self.root), 2)
                self.assertFalse(json.loads(out.getvalue())["passed"])

    def test_cold_one_token_ttft(self):
        evidence = SimpleNamespace(
            sha256=lambda path: "0" * 64,
            package_digest=lambda path: "1" * 64,
            check_identity=Mock(),
        )
        case = next(x["case"] for x in t.PLAN["fixed"] if x["restart_before"])
        metrics = dict(time_to_first_token=dict(p50=1, p95=2), inter_token_latency=None)
        t.save(self.root / "input.json", dict(case=case, mtp3=metrics, orthrus=metrics))

        def summarize(data, spec, keys):
            sample = data["cases"][0]["rounds"][0]
            self.assertIsNone(sample["tpot"])
            return {(case["label"], 32): {key: sample["ttft"][key[1]] for key in keys}}

        modules = {
            "scripts.evidence": evidence,
            "validation.performance.compare_performance": SimpleNamespace(summarize=summarize),
        }
        with patch.dict(sys.modules, modules):
            self.assertEqual(night_client.compare(self.root), 0)
        report = t.read(self.root / "comparison.json")
        self.assertEqual(report["scope"], "ttft_only")
        self.assertEqual(report["tpot_status"], "not_applicable")

    def test_reuse_only_validated_inputs(self):
        original = t.BASE
        t.save(original / "matrix.json", t.PLAN)
        for path in ("4567/static.json", "separate/4567/runtime.json"):
            t.save(t.PH / path, dict(status="passed", checks=[dict(status="passed")]))
        for path in (
            t.R / "manifest.json",
            t.R / "service-identity.json",
            t.PH / "0123/greedy.json",
            t.PH / "4567/greedy.json",
        ):
            t.save(path, {})
        for window in t.PLAN["windows"]:
            for arm, slot in zip(window["arms"], t.paired(window["group"], window)):
                cell = original / window["group"] / arm / "c32"
                t.save(
                    slot,
                    dict(
                        group=window["group"],
                        arm=arm,
                        valid=True,
                        tok_s=1,
                        directory=str(cell),
                        revision=t.PLAN["mtp3" if arm == "mtp3" else "orthrus"],
                    ),
                )
                t.save(
                    cell / "validation.json",
                    dict(valid=True, submission_valid=True, completed=1, returncode=0),
                )
                t.save(
                    cell / "command.json",
                    [
                        "--scenario",
                        window["scenario"],
                        "--public-dataset",
                        window["dataset"],
                        "--concurrency",
                        "32",
                        "--cache-bust",
                        "first_turn_prefix",
                        "--random-seed",
                        "20260707",
                        "--benchmark-duration",
                        str(window["duration_s"]),
                        "--extra-inputs",
                        '{"ignore_eos": true}',
                    ],
                )
        for suite, datasets in t.n.plan.SUITES.items():
            path = t.R / (suite + ".json")
            t.save(
                path, dict(max_tokens=3, rows={ds: [dict(id=ds, tokens=[1])] for ds in datasets})
            )
            for ds in datasets:
                t.save(
                    original / "lengths" / (ds + ".json"),
                    dict(origin="frozen", digest=t.sha256(path), rows=[[ds, 1, 3]]),
                )
        before = {p: p.read_bytes() for p in t.R.rglob("*.json")}
        with (
            patch.multiple(t, SUPPLEMENT=True, BASE=t.R / "night-v2"),
            patch.object(t, "fixture", side_effect=lambda suite: t.R / (suite + ".json")),
        ):
            t.reuse_evidence()
            self.assertEqual(len(list((t.BASE / "lengths").glob("*.json"))), 16)
            self.assertTrue((t.BASE / "reused.json").exists())
            self.assertEqual({p: p.read_bytes() for p in before}, before)
            receipt = original / "0123/mtp3/c32/validation.json"
            t.save(receipt, dict(valid=True, submission_valid=False))
            with self.assertRaises(RuntimeError):
                t.reuse_evidence()

    def test_full_run_calls_fresh_phase1(self):
        old = self.root / "original"
        old.mkdir()
        root = self.root / "eval-step200-clean-20261227"
        weights = self.root / "best_tpf_draft_step_200"
        weights.mkdir()
        with (
            patch.multiple(t, STEP=500, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=old, CANDIDATE=old),
            patch.multiple(t.n.initial, RUN=old, RESULTS=self.root, HEAD=weights),
            patch.dict(os.environ),
            patch.object(t.socket, "gethostname", return_value="node7"),
            patch.object(t, "check_ports"),
            patch.object(t.n.initial, "idle"),
            patch.object(t.n.initial, "head_identity", return_value={"training_step": 200}) as head,
            patch.object(t.n, "stage", return_value=(self.root / "head", "image")) as stage,
            patch.object(t.n, "fixture", return_value=self.root / "fixture"),
            patch.object(t.n, "group", return_value=0) as group,
            patch.object(t, "preflight"),
            patch.object(t, "stage_run", return_value="passed") as run,
            patch.object(t, "cleanup"),
            patch.object(t, "reserve", return_value=contextlib.nullcontext()),
        ):
            t.main(["--head-dir", str(weights), "--results-dir", str(root)])
            head.assert_called_once_with(expected_step=None, head_dir=weights)
            self.assertEqual(t.read(root / "manifest.json")["head"]["training_step"], 200)
            self.assertEqual(os.environ["NIGHT_RESULTS_DIR"], str(root))
            self.assertEqual(os.environ["NIGHT_HEAD_DIR"], str(weights))
            stage.assert_called_once_with(expected_step=200)
            self.assertEqual(group.call_count, 2)
            self.assertTrue((root / "phase1").is_dir())
            self.assertEqual([call.args[0] for call in run.call_args_list], [1, 2, 3, 4])
            self.assertFalse((old / "phase1").exists())

    def test_fresh_phase1_runtime_precheck(self):
        # Import the container worker without a local Blueprint installation.
        modules = {
            "scripts.evidence": Mock(),
            "validation.serving.service_process": Mock(),
        }
        with patch.dict(sys.modules, modules):
            sys.modules.pop("newtpf_phase1", None)
            import newtpf_phase1 as phase

        old = self.root / "original"
        weights = self.root / "weights"
        weights.mkdir()
        cases = [dict(id=i, ids=[i] * 64, text="synthetic") for i in range(2)]

        def validate(args, **kwargs):
            static = "--static-only" in args
            status = "passed" if static else "partial"
            checks = [dict(id="static", status="passed")]
            if not static:
                checks.append(dict(id="behavior.mixed-prefill-decode", status=outcome))
            t.save(Path(args[args.index("--output") + 1]), dict(status=status, checks=checks))
            return Mock(returncode=0 if static else 2)

        def group(name, head, image, fixture, directory):
            target = directory / name
            target.mkdir()
            if name == "0123":
                t.save(target / "greedy.json", dict(tokens=256, mismatches=[], text_errors=[]))
            else:
                with (
                    patch.object(phase, "ROOT", target),
                    patch.object(sys, "argv", ["phase", name]),
                ):
                    phase.main()
            return 0

        with (
            patch.multiple(t, STEP=None, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=old, CANDIDATE=old),
            patch.multiple(t.n.initial, RUN=old, RESULTS=self.root, HEAD=weights),
            patch.dict(os.environ),
            patch.object(t.socket, "gethostname", return_value="node7"),
            patch.object(t, "check_ports"),
            patch.object(t.n.initial, "idle"),
            patch.object(t.n.initial, "head_identity", return_value={"training_step": 200}),
            patch.object(t.n, "stage", return_value=(weights, "image")),
            patch.object(t.n, "fixture", return_value=self.root / "fixture"),
            patch.object(t.n, "group", side_effect=group),
            patch.object(t, "preflight", side_effect=lambda: self.assertTrue(t.greedy_passed())),
            patch.object(t, "stage_run", return_value="passed") as run,
            patch.object(t, "cleanup"),
            patch.object(t, "reserve", return_value=contextlib.nullcontext()),
            patch.multiple(
                phase,
                preflight=Mock(
                    return_value=dict.fromkeys(
                        (
                            "tp",
                            "dp",
                            "ep",
                            "max_model_len",
                            "max_num_batched_tokens",
                            "kv_page_tokens",
                            "kv_pool_tokens",
                            "kv_admission_budget_tokens",
                            "max_num_seqs",
                            "prefix_cache",
                            "prefix_cache_entries",
                        ),
                        1,
                    )
                ),
                contract=Mock(),
                inputs=Mock(return_value=cases),
                run_arm=Mock(return_value=(cases, {})),
                evidence=Mock(side_effect=lambda metrics: phase.save("behavior.json", {})),
            ),
            patch.object(phase.subprocess, "run", side_effect=validate),
        ):
            outcome = "inconclusive"
            t.main(["--head-dir", str(weights), "--results-dir", str(self.root / "partial")])
            self.assertEqual([call.args[0] for call in run.call_args_list], [1, 2, 3, 4])
            with patch.object(phase, "ROOT", t.PH / "4567"):
                with self.assertRaises(ValueError):
                    phase.official(False)
                with patch.object(phase.subprocess, "run", return_value=Mock(returncode=2)):
                    with self.assertRaises(ValueError):
                        phase.official(True)
                (phase.ROOT / "behavior.json").unlink()
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    phase.official(False, runtime_precheck=True)
            run.reset_mock()
            outcome = "failed"
            with self.assertRaisesRegex(ValueError, "runtime precheck"):
                t.main(["--head-dir", str(weights), "--results-dir", str(self.root / "failed")])
            run.assert_not_called()

    def test_full_resume_and_nonblocking_stage1(self):
        old = self.root / "original"
        root = self.root / "eval-step200-clean-20261227"
        weights = self.root / "weights"
        rows, _ = self.checkpoint(root, weights, 200)
        head = dict(
            path=str(weights),
            shards=rows,
            training_step=200,
            image_id="image",
            input_rank_sha256={r["name"]: r["sha256"] for r in rows},
        )
        manifest = root / "manifest.json"
        t.save(
            manifest,
            dict(
                host="node7",
                head=head,
                **{key: t.PLAN[key] for key in ("orthrus", "mtp3", "blueprint")},
            ),
        )
        manifest_bytes = manifest.read_bytes()
        argv = ["--stages", "0,1,2,3,4", "--head-dir", str(weights), "--results-dir", str(root)]
        with (
            patch.multiple(t, STEP=None, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=old, CANDIDATE=old),
            patch.multiple(t.n.initial, RUN=old, RESULTS=self.root, HEAD=weights),
            patch.dict(os.environ),
            patch.object(t.socket, "gethostname", return_value="node7"),
            patch.object(t, "check_ports"),
            patch.object(t.n.initial, "idle"),
            patch.object(t.n.initial, "head_identity", return_value=head),
            patch.object(t.n, "verify_blueprint"),
            patch.object(t, "cmd", return_value="image"),
            patch.object(t, "fresh_phase1") as phase1,
            patch.object(t, "step") as step,
            patch.object(t, "lane", return_value="passed") as lane,
            patch.object(t, "reuse_lengths"),
            patch.object(t, "cleanup"),
            patch.object(t, "reserve", return_value=contextlib.nullcontext()),
        ):
            for status in ("partial", "failed", "timeout", "passed"):
                step.return_value = status
                lane.reset_mock()
                t.main(argv)
                phase1.assert_not_called()
                step.assert_called_with(1, "4567", "separate", ["separate"], 1800)
                self.assertEqual([call.args[0] for call in lane.call_args_list], [2, 2, 3, 3, 4, 4])
                self.assertIn("S1 " + status, (root / "final-summary.txt").read_text())
                self.assertEqual(manifest.read_bytes(), manifest_bytes)
            profile, arm, cells = next(t.batches(2, "0123"))
            slot = t.paired("0123", cells[0])[0]
            t.save(slot, dict(revision=t.PLAN["mtp3"], tok_s=1))
            with patch.object(t, "boot") as boot:
                self.assertEqual(t.timed(2, "0123", profile, arm), 0)
                boot.assert_not_called()
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            head["input_rank_sha256"][rows[0]["name"]] = "0" * 64
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                t.main(argv)
            self.assertEqual({p: p.read_bytes() for p in before}, before)

    def test_isolated_entry_points(self):
        with (
            patch.multiple(t, STEP=500, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=t.R, CANDIDATE=t.R),
            patch.multiple(t.n.initial, RUN=t.R, RESULTS=t.R.parent),
        ):
            t.configure("v2-clean", 500, supplement=True)
            self.assertEqual(t.BASE, self.root / "night-v2")
            self.assertEqual(t.control(), t.BASE)
            with self.assertRaises(RuntimeError):
                t.configure("../night", 500, supplement=True)
            with self.assertRaises(RuntimeError):
                t.configure("fresh", 200, t.n.initial.RUN)
            with self.assertRaises(RuntimeError):
                t.configure("fresh", 200, t.n.initial.RUN / "night")
            t.configure("fresh", 200)
            self.assertEqual(t.R, self.root.parent / "eval-step200-fresh")
            self.assertEqual(t.n.CANDIDATE, t.R / "orth-serving")
            self.assertEqual(t.PH, t.R / "phase1")

    def checkpoint(self, root, weights, step):
        cache = self.root / "heads" / "cache"
        t.save(cache / "manifest.json", dict(tp_size=2))
        rows = []
        for i in range(4):
            path = weights / f"deployment_rank{i}.pt"
            t.save(path, dict(rank=i))
            rows.append(
                dict(
                    name=path.name,
                    sha256=t.sha256(path),
                    rank=i,
                    tp=4,
                    step=step,
                    format="goal-plus-orthrus-draft-deployment-v1",
                    role="deployment",
                    block=32,
                    frozen=True,
                    config_sha256="cfg",
                    source_sha256="source",
                )
            )
        ranks = {}
        for i in range(2):
            path = cache / f"rank{i}.safetensors"
            t.save(path, dict(rank=i))
            ranks[path.name] = t.sha256(path)
        meta = dict(
            input_tp=4,
            training_step=step,
            input_rank_sha256={r["name"]: r["sha256"] for r in rows},
            rank_sha256=ranks,
        )
        t.save(cache / "conversion.json", meta)
        t.save(root / "head-conversion.json", meta)
        t.save(
            root / "service-identity.json",
            dict(source=t.PLAN["orthrus"], head=str(cache), image="image", files={}),
        )
        for group, count in zip(t.GROUPS, (256, 128)):
            t.save(
                root / "phase1" / group / "greedy.json",
                dict(tokens=count, mismatches=[], text_errors=[]),
            )
        return rows, cache

    def test_checkpoint_and_export_identity(self):
        weights = self.root / "weights"
        rows, cache = self.checkpoint(t.R, weights, 200)
        state = self.root / "state"
        t.save(state / "pypto-image", "image")
        with (
            patch.object(t.n.initial, "STATE", state),
            patch.object(t.n.initial, "command", side_effect=["image", json.dumps(rows)]) as docker,
        ):
            raw = t.n.initial.head_identity(head_dir=weights)
        self.assertIn(str(weights) + ":/checkpoint:ro", docker.call_args.args)
        self.assertEqual(raw["training_step"], 200)
        self.assertEqual(raw["input_rank_sha256"], {r["name"]: r["sha256"] for r in rows})
        t.save(
            t.R / "manifest.json",
            dict(
                host="node7",
                head=raw,
                **{key: t.PLAN[key] for key in ("orthrus", "mtp3", "blueprint")},
            ),
        )
        with (
            patch.object(t.n.initial, "HEAD", weights),
            patch.object(t, "STEP", 200),
            patch.object(t, "cmd", return_value="image"),
            patch.object(t.n, "verify_blueprint"),
        ):
            t.preflight()
            summary = t.read(t.R / "head-identity.json")
            self.assertEqual(summary["tp2_cache_dir"], str(cache))
            self.assertEqual(summary["training_step"], 200)
            self.assertEqual(summary["input_rank_sha256"], raw["input_rank_sha256"])
            with self.assertRaises(RuntimeError):
                t.n.verify_head(cache, raw, expected_step=500)
            (cache / "rank1.safetensors").write_text("wrong")
            with self.assertRaises(RuntimeError):
                t.preflight()
            t.save(cache / "rank1.safetensors", dict(rank=1))
            (weights / "deployment_rank1.pt").write_text("wrong")
            with self.assertRaises(RuntimeError):
                t.preflight()

    def test_relocated_step500_supplement(self):
        old = self.root / "eval-newtpf-20261226"
        old.mkdir()
        weights = self.root / "best_tpf_draft_step_500"
        weights.mkdir()
        shards, _ = self.checkpoint(old, weights, 500)
        receipt = dict(path=str(self.root / "best_tpf_draft"), shards=shards, image_id="image")
        t.save(
            old / "manifest.json",
            dict(
                host="node7",
                head=receipt,
                **{key: t.PLAN[key] for key in ("orthrus", "mtp3", "blueprint")},
            ),
        )
        identity = dict(
            training_step=500, input_rank_sha256={r["name"]: r["sha256"] for r in shards}
        )
        before = {p: p.read_bytes() for p in old.rglob("*.json")}
        with (
            patch.multiple(t, STEP=None, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=old, CANDIDATE=old),
            patch.multiple(t.n.initial, RUN=old, RESULTS=self.root, HEAD=weights),
            patch.dict(os.environ),
            patch.object(t.socket, "gethostname", return_value="node7"),
            patch.object(t, "check_ports"),
            patch.object(t.n.initial, "idle"),
            patch.object(t.n.initial, "head_identity", return_value=identity),
            patch.object(t.n, "verify_blueprint"),
            patch.object(t, "cmd", return_value="image"),
            patch.object(t, "reuse_evidence"),
            patch.object(t, "stage_run", return_value="passed") as run,
            patch.object(t, "cleanup"),
            patch.object(t, "reserve", return_value=contextlib.nullcontext()),
        ):
            t.main(["--stages", "3,4", "--head-dir", str(weights), "--results-dir", str(old)])
            self.assertEqual([call.args[0] for call in run.call_args_list], [3, 4])
            recorded = t.read(old / "night-v2/head-identity.json")
            self.assertEqual(recorded["head_dir"], str(weights))
            self.assertEqual(recorded["manifest_head_dir"], receipt["path"])
            self.assertEqual(recorded["training_step"], 500)
            self.assertEqual({p: p.read_bytes() for p in before}, before)
            identity["input_rank_sha256"] = {}
            with self.assertRaisesRegex(RuntimeError, "original campaign"):
                t.main(["--stages", "3,4", "--run-tag", "mismatch"])
            self.assertFalse((old / "night-mismatch").exists())

    def test_mixed_steps_rejected(self):
        rows = [dict(rank=i, step=200 if i else 500, tp=4) for i in range(4)]
        with (
            patch.object(t.n.initial, "STATE", self.root),
            patch.object(t.n.initial, "command", side_effect=["image", json.dumps(rows)]),
        ):
            (self.root / "pypto-image").write_text("image")
            with self.assertRaisesRegex(RuntimeError, "step"):
                t.n.initial.head_identity(head_dir=self.root)

    def test_local_lengths_preferred_and_remote_only_for_gaps(self):
        old = self.root / "eval-newtpf-20261226"
        for suite, datasets in t.n.plan.SUITES.items():
            path = self.root / (suite + ".json")
            t.save(
                path, dict(max_tokens=3, rows={ds: [dict(id=ds, tokens=[1])] for ds in datasets})
            )
            for ds in datasets:
                t.save(
                    old / "night/lengths" / (ds + ".json"),
                    dict(origin="frozen", digest=t.sha256(path), rows=[[ds, 1, 3]]),
                )
        with (
            patch.object(t.n.initial, "RUN", old),
            patch.object(t, "refs") as remote,
            patch.object(t, "fixture", side_effect=lambda suite: self.root / (suite + ".json")),
        ):
            t.reuse_lengths()
            remote.assert_not_called()
            ds = "gsm8k"
            path = old / "night/lengths" / (ds + ".json")
            remote.return_value = {ds: t.read(path)}
            path.unlink()
            t.reuse_lengths()
            self.assertEqual(set(remote.call_args.args[0]), {ds})
            self.assertEqual(t.read(t.BASE / "lengths/gsm8k.json"), remote.return_value[ds])
            path.write_text("broken")
            t.reuse_lengths()
            self.assertEqual(set(remote.call_args.args[0]), {ds})
            remote.return_value = {}
            with self.assertRaisesRegex(RuntimeError, "gsm8k"):
                t.reuse_lengths()

    def test_dry_all_cells(self):
        with (
            patch.object(t, "cleanup"),
            patch.object(t, "boot", return_value=(Mock(poll=lambda: None), "container", "url")),
            patch.object(t, "run_static", return_value=dict(tok_s=3, lengths="a")),
            patch.object(t, "run_profile", return_value=dict(tok_s=2)),
        ):
            for stage in (2, 3, 4):
                for g in t.GROUPS:
                    for p, a, rows in t.batches(stage, g):
                        self.assertEqual(t.unit(stage, g, p, a, rows), 0)
            self.assertIn("74/74", t.overview())
            self.assertIn("15/15", t.overview())
            self.assertEqual(len(list(t.BASE.glob("*/done/**/*.json"))), 183)


if __name__ == "__main__":
    unittest.main()
