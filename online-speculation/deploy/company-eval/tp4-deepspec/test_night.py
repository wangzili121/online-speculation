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
        self.root = Path(tmp.name)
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
        root = self.root / "eval-step200-fresh"
        with (
            patch.multiple(t, STEP=500, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=old, CANDIDATE=old),
            patch.multiple(t.n.initial, RUN=old, RESULTS=self.root),
            patch.dict(os.environ),
            patch.object(t.socket, "gethostname", return_value="node7"),
            patch.object(t, "check_ports"),
            patch.object(t.n.initial, "idle"),
            patch.object(t.n.initial, "head_identity", return_value={}) as head,
            patch.object(t.n, "stage", return_value=(self.root / "head", "image")) as stage,
            patch.object(t.n, "fixture", return_value=self.root / "fixture"),
            patch.object(t.n, "group", return_value=0) as group,
            patch.object(t, "preflight"),
            patch.object(t, "stage_run", return_value="passed") as run,
            patch.object(t, "cleanup"),
            patch.object(t, "reserve", return_value=contextlib.nullcontext()),
        ):
            t.main(["--stages", "0,1,2,3,4", "--step", "200", "--run-tag", "fresh"])
            head.assert_called_once_with(expected_step=200)
            stage.assert_called_once_with(expected_step=200)
            self.assertEqual(group.call_count, 2)
            self.assertTrue((root / "phase1").is_dir())
            self.assertEqual([call.args[0] for call in run.call_args_list], [1, 2, 3, 4])
            self.assertFalse((old / "phase1").exists())

    def test_isolated_entry_points(self):
        with (
            patch.multiple(t, STEP=500, SUPPLEMENT=False),
            patch.multiple(t.n, ROOT=t.R, CANDIDATE=t.R),
            patch.multiple(t.n.initial, RUN=t.R, RESULTS=t.R.parent),
        ):
            t.configure("v2-clean")
            self.assertEqual(t.BASE, self.root / "night-v2")
            self.assertEqual(t.control(), t.BASE)
            with self.assertRaises(RuntimeError):
                t.configure("../night")
            t.configure("fresh", 200)
            self.assertEqual(t.R, self.root.parent / "eval-step200-fresh")
            self.assertEqual(t.n.CANDIDATE, t.R / "orth-serving")
            self.assertEqual(t.PH, t.R / "phase1")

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
