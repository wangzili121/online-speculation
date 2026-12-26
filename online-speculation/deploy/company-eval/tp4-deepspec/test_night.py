import http.client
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
        p = patch.multiple(
            t, R=self.root, BASE=self.root / "night", PH=self.root / "phase1"
        )
        p.start()
        self.addCleanup(p.stop)
        for g in t.GROUPS:
            (t.BASE / g).mkdir(parents=True)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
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
            patch.object(t.socket, "socket") as sock,
        ):
            with t.reserve("4567", bind=False):
                pass
            sock.assert_not_called()

    def test_ports_below_ephemeral_range(self):
        self.assertEqual(t.PORT, {"0123": 18070, "4567": 19070})
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "read_text", return_value="32768 60999"),
        ):
            t.check_ports()
        with (
            patch.object(Path, "is_file", return_value=True),
            patch.object(Path, "read_text", return_value="19070 60999"),
        ):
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

    def test_dry_all_cells(self):
        with (
            patch.object(
                t, "boot", return_value=(Mock(poll=lambda: None), "container", "url")
            ),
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
