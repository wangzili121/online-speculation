"""Offline coverage of the Stage A anchor and both Stage B workers."""

import errno
import hashlib
import http.client
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import article_night as article
import eval_runtime as runtime


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "old"
        self.path = self.source / "A/mtp3/0123/http.jsonl"
        self.path.parent.mkdir(parents=True)
        self.run_dir = self.root / "replay"
        self.run_dir.mkdir()
        self.identity = self.source / "identity.json"
        article.save(self.identity, dict(mtp3=article.node.initial.MTP3))
        self.rows = []
        for i in range(220):
            body = dict(
                messages=[dict(role="user", content="合成摘要" + str(i))],
                max_completion_tokens=40,
                temperature=0.7,
            )
            if i < 144:
                body.update(
                    tools=[{"type": "function", "function": {"name": "test"}}], tool_choice="auto"
                )
            self.rows.append(dict(code=200, ids=[1, 2], usage=dict(completion_tokens=2), body=body))
        article.write_lines(self.path, self.rows)
        self.frozen = self.run_dir / "frozen-article-requests.jsonl"

    def test_anchor_and_all_concurrencies(self):
        raw = self.path.read_bytes()
        article.freeze_anchor(self.source, self.run_dir)
        receipt = article.read(self.run_dir / "anchor.json")
        self.assertEqual(receipt["sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(receipt["path"], str(self.path.resolve()))
        self.assertEqual(self.path.read_bytes(), raw)
        self.assertEqual(article.GROUPS, {"0123": (1, 4, 16), "4567": (8, 32)})
        for group, levels in article.GROUPS.items():
            for c in levels:
                for arm in article.ARMS:
                    received = {}

                    def send(req, timeout):
                        payload = json.loads(req.data)
                        index = int(payload["messages"][0]["content"][4:])
                        received[index] = (payload, req.get_header("X-pypto-cache-namespace"))
                        tools = payload.get("tools")
                        size = 1 if tools and index == 0 and arm == "orthrus" else 2
                        choice = dict(
                            token_ids=[1] * size,
                            finish_reason="tool_calls" if tools else "length",
                            message=dict(tool_calls=[{}] if tools else []),
                        )
                        response = io.BytesIO(
                            json.dumps(
                                dict(
                                    choices=[choice],
                                    usage=dict(completion_tokens=size),
                                    metrics=None,
                                )
                            ).encode()
                        )
                        response.status = 200
                        return response

                    with patch.object(article, "build_opener", return_value=Mock(open=send)):
                        result = article.replay("http://localhost", self.frozen, c, arm)
                    self.assertEqual(len(received), 220)
                    self.assertEqual([r["index"] for r in result], list(range(220)))
                    for i, row in enumerate(result):
                        payload, header = received[i]
                        expected = dict(
                            self.rows[i]["body"], ignore_eos=True, temperature=0, max_tokens=2
                        )
                        del expected["max_completion_tokens"]
                        self.assertEqual(payload, expected)
                        self.assertEqual(header, f"article-C{c}-{arm}")
                        self.assertEqual(row["code"], 200)
                        self.assertEqual(row["limit"], 2)
                        self.assertEqual(row["completion_tokens"], len(row["ids"]))
                        self.assertEqual(row["tool_calls_count"], int(i < 144))
                        self.assertEqual(
                            row["finish_reason"], "tool_calls" if i < 144 else "length"
                        )
                    self.assertEqual(
                        sum(r["limit"] == r["completion_tokens"] for r in result),
                        219 if arm == "orthrus" else 220,
                    )

    def test_reject_bad_anchor(self):
        self.identity.write_text(json.dumps(dict(mtp3="wrong")))
        with self.assertRaises(RuntimeError):
            article.freeze_anchor(self.source, self.run_dir)
        self.identity.write_text(json.dumps(dict(mtp3=article.node.initial.MTP3)))
        for rows in (
            self.rows[:-1],
            [dict(self.rows[0], code=500)] + self.rows[1:],
            [dict(self.rows[0], ids=[])] + self.rows[1:],
        ):
            self.path.unlink()
            article.write_lines(self.path, rows)
            with self.assertRaises(RuntimeError):
                article.freeze_anchor(self.source, self.run_dir)
        self.assertFalse(self.frozen.exists())

    def test_delta_and_counter_gates(self):
        baseline = dict(
            status="PASS",
            tokens=1000,
            completed=220,
            requests=220,
            errors=0,
            cancelled=0,
            server_errors=0,
            failures={"fallback": 0},
            rounds=10,
        )
        for delta in (-21, -20, 0, 20, 21):
            values = dict(mtp3=baseline, orthrus=dict(baseline, tokens=1000 + delta))
            result = article.replay_verdict(values)
            self.assertEqual(result["token_delta_pct"], delta / 1000)
            self.assertEqual(result["status"], "review" if abs(delta) > 20 else "passed")
        for field, value in dict(
            errors=1,
            cancelled=1,
            server_errors=1,
            failures={"fallback": 1},
            rounds=0,
            completed=219,
            requests=219,
        ).items():
            values = dict(mtp3=baseline, orthrus=dict(baseline, **{field: value}))
            self.assertEqual(article.replay_verdict(values)["status"], "FAIL")

    def test_report_non_exact(self):
        rows = [
            dict(
                code=200,
                ids=[1, 2],
                limit=2,
                metrics=None,
                usage=dict(
                    completion_tokens=2,
                    prompt_tokens=3,
                    prompt_tokens_details=dict(cached_tokens=0),
                ),
            )
            for _ in range(220)
        ]
        rows[0].update(
            ids=[1],
            usage=dict(
                completion_tokens=1, prompt_tokens=3, prompt_tokens_details=dict(cached_tokens=0)
            ),
        )

        def snapshot(n):
            return dict(
                requests=dict(errors=0, cancelled=0),
                tp4=dict(
                    speculative=dict(
                        rounds=n, accepted=n, capacity_fallbacks=0, nonfinite_fallbacks=0
                    )
                ),
            )

        result = article.metrics(rows, snapshot(0), snapshot(1), 1, "orthrus")
        self.assertEqual((result["exact_len_match"], result["length_diff"]), (219, 1))
        dest = self.run_dir / "C1"
        dest.mkdir()
        article.save(
            dest / "pair.json",
            dict(
                job="C1",
                group="0123",
                status="passed",
                arms=dict(orthrus=result),
                token_delta_pct=-1 / 440,
            ),
        )
        article.report(self.run_dir)
        self.assertIn("219 | 1 | " + str(-1 / 440), (self.run_dir / "summary.md").read_text())

    def test_replay_schedule_preserves_stage_a(self):
        pointer = self.root / "latest.txt"
        pointer.write_text(str(self.source))
        jobs = []

        def pair(run, group, job, image):
            jobs.append((group, job))
            (run / job).mkdir()
            article.save(
                run / job / "pair.json", dict(group=group, job=job, arms={}, status="review")
            )

        with (
            patch.multiple(article, ROOT=self.root, BUNDLE=self.root),
            patch.object(article.node.initial, "command", return_value="node8"),
            patch.object(article.node.initial, "idle"),
            patch.object(article, "check_ports"),
            patch.object(article, "stage", return_value="image"),
            patch.object(article, "paired", side_effect=pair),
            patch.dict("os.environ"),
            patch("builtins.print"),
        ):
            self.assertEqual(article.main(replay_only=True), 0)
        self.assertEqual(pointer.read_text(), str(self.source))
        self.assertEqual(len(jobs), 5)
        for group, levels in article.GROUPS.items():
            self.assertEqual([job for g, job in jobs if g == group], ["C" + str(c) for c in levels])
        replay = Path((self.root / "latest-replay-v2.txt").read_text().strip())
        self.assertEqual(article.read(replay / "anchor.json")["requests"], 220)
        self.assertRegex(replay.name, r"^replay-v2-\d{8}-\d{6}$")

    def test_same_second_replay_preserves_old_results(self):
        with patch.object(article, "ROOT", self.root), patch.object(
            article.time, "strftime", return_value="20261227-203040"
        ):
            first = article.replay_directory()
            (first / "summary.json").write_text("prior")
            second = article.replay_directory()
            self.assertEqual(first.name, "replay-v2-20261227-203040")
            self.assertEqual(second.name, "replay-v2-20261227-203040-02")
            self.assertEqual((first / "summary.json").read_text(), "prior")

    def test_ports_and_http_retry(self):
        self.assertEqual(article.PORT, {"0123": 18070, "4567": 19070})
        for low in (18070, 19070):
            with patch.object(Path, "read_text", return_value=str(low) + " 60999"):
                with self.assertRaises(RuntimeError):
                    article.check_ports()
        with patch.object(Path, "read_text", return_value="32768 60999"):
            article.check_ports()
        with (
            patch.object(runtime.socket, "socket") as sock,
            patch.object(runtime.time, "sleep") as delay,
        ):
            bind = sock.return_value.__enter__.return_value.bind
            bind.side_effect = [OSError(errno.EADDRINUSE, "busy"), None]
            runtime.wait_bind(18070)
            delay.assert_called_once_with(3)
            probe = Mock(
                side_effect=[http.client.BadStatusLine("busy"), {"status": "ready"}, {"pid": 1}]
            )
            self.assertEqual(article.ready(Mock(poll=lambda: None), "url", 30, probe), {"pid": 1})
            self.assertEqual(probe.call_count, 3)

    def test_jit_shared_only_within_group_and_arm(self):
        node = article.node
        head = self.root / "head"
        head.mkdir()
        article.save(head / "conversion.json", dict(training_step=500))
        source = self.root / "source"
        source.mkdir()
        with (
            patch.object(article, "BUNDLE", self.root),
            patch.object(article, "CLEAN", True),
            patch.multiple(node, LOCK_DIR=self.root / "locks", CANDIDATE=source),
            patch.object(
                node.initial, "command", side_effect=lambda *a: "0-47" if a[0] != "docker" else ""
            ),
            patch.object(node, "check_ports"),
            patch.object(node, "wait_bind"),
            patch.object(node.subprocess, "run", return_value=Mock(returncode=0)),
            patch.object(article, "wait_idle"),
            patch.object(article, "sample", return_value=(True, {i: 1 for i in range(8)})),
            patch.object(article.time, "sleep"),
            patch("builtins.print"),
        ):
            (self.root / "mtp3").mkdir()
            (self.run_dir / "frozen-article-requests.jsonl").touch()
            for group, levels in article.GROUPS.items():
                for arm in article.ARMS:
                    cache = self.run_dir / "jit" / f"{group}-{arm}"
                    for c in levels:
                        job = f"C{c}"
                        article.run_arm(self.run_dir, group, job, arm, "image")
                        path = self.run_dir / job / arm / group
                        argv = article.read(path / "launch.json")["argv"]
                        self.assertEqual(
                            [a for a in argv if a.endswith(":/work/jit:rw")],
                            [str(cache) + ":/work/jit:rw"],
                        )
                        self.assertLess(
                            argv.index(str(path) + ":/work"),
                            argv.index(str(cache) + ":/work/jit:rw"),
                        )
                        self.assertIn("PYPTO_CACHE_DIR=/work/jit", argv)
                        self.assertFalse(any(arg.startswith(("TP4_ORTHRUS_RESERVE_PREFILL=",
                                                             "TP4_ORTHRUS_SCHEDULE_MODE=",
                                                             "TP4_ORTHRUS_DECODE_QUOTA_MIN=")) for arg in argv))
                        self.assertEqual("CLEAN_V2=1" in argv, arm == "orthrus")
                        self.assertTrue(cache.is_dir())
            self.assertEqual(len(list((self.run_dir / "jit").iterdir())), 4)

    def test_long_warmup_uses_identical_aligned_tokens_and_checks_restore(self):
        requests = []

        def send(req, timeout):
            requests.append(req)
            hit = 0 if len(requests) == 1 else 4608
            return io.BytesIO(
                json.dumps(
                    dict(
                        usage=dict(
                            prompt_tokens=4608,
                            completion_tokens=16,
                            prompt_tokens_details=dict(cached_tokens=hit),
                        )
                    )
                ).encode()
            )

        with patch.object(article, "build_opener", return_value=Mock(open=send)):
            result = article.warmup_long("http://localhost", "warmup-C8")
            self.assertEqual(result["cached_tokens"], [0, 4608])
            self.assertEqual(len(requests), 2)
            self.assertEqual(requests[0].data, requests[1].data)
            for req in requests:
                self.assertEqual(req.full_url, "http://localhost/v1/completions")
                self.assertEqual(req.get_header("X-pypto-cache-namespace"), "warmup-C8")
            payload = json.loads(requests[0].data)
            self.assertEqual(len(payload["prompt"]), 4608)
            self.assertTrue(all(type(token) is int for token in payload["prompt"]))
            self.assertEqual(payload["max_tokens"], 16)
            self.assertIs(payload["stream"], False)
            self.assertIs(payload["ignore_eos"], True)
        miss = dict(
            usage=dict(
                prompt_tokens=4608,
                completion_tokens=16,
                prompt_tokens_details=dict(cached_tokens=0),
            )
        )
        with patch.object(
            article,
            "build_opener",
            return_value=Mock(open=lambda req, timeout: io.BytesIO(json.dumps(miss).encode())),
        ):
            with self.assertRaisesRegex(RuntimeError, "prefix restore"):
                article.warmup_long("http://localhost", "warmup-C8")

    def test_worker_warmup_precedes_before_metrics_and_clock(self):
        trace = []
        proc = Mock(
            base_url="url",
            forced_stop=False,
            stop=Mock(return_value=0),
            port_open=Mock(return_value=False),
        )
        api = SimpleNamespace(
            launch=Mock(
                side_effect=lambda *a: ["--speculative-method", "none", "--mtp-draft-count", "0"]
            ),
            request=Mock(
                side_effect=lambda *args: trace.append("metrics")
                or dict(
                    tp4=dict(
                        speculative=dict(
                            dynamic_width=dict(widths=[4, 8, 16]),
                            entropy_wave_packing=True,
                            effective_prefix_entries=64,
                            host_prefix_mirror_active=False,
                            sharded_embedding=True,
                        )
                    ),
                    scheduler=dict(decode_quota_min=0.4),
                )
            ),
            STARTUP=30,
            ServiceProcess=Mock(return_value=proc),
        )
        cfg = dict(
            mtp_draft_count=3,
            max_model_len=262144,
            kv_pool_tokens=1835008,
            kv_admission_budget_tokens=1835008,
            max_num_seqs=32,
            prefix_cache_entries=64,
            prefix_cache_policy="lru",
            max_num_batched_tokens=4096,
        )
        summary = dict(
            errors=0, cancelled=0, server_errors=0, failures={}, completed=220, length_diff=1
        )
        for group, c, arm in (("0123", 4, "mtp3"), ("4567", 8, "orthrus")):
            trace.clear()
            cfg["mtp_draft_count"] = 3 if arm == "mtp3" else 0
            summary["rounds"] = 1
            root = self.root / group
            root.mkdir()
            env = dict(
                ARTICLE_JOB="C" + str(c), ARTICLE_ARM=arm, SOURCE_REV=article.node.initial.MTP3
            )
            with (
                patch.dict(sys.modules, newtpf_phase1=api),
                patch.dict("os.environ", env),
                patch.object(article.subprocess, "check_output", return_value=json.dumps(cfg)),
                patch.object(article, "ready", side_effect=lambda *a: trace.append("ready")),
                patch.object(article, "warmup", side_effect=lambda *a: trace.append(a)),
                patch.object(article, "warmup_long", side_effect=lambda *a: trace.append(a) or {}),
                patch.object(
                    article, "replay", side_effect=lambda *a: trace.append("replay") or []
                ),
                patch.object(article, "metrics", return_value=summary),
                patch.object(article.native_mtp, "counters"),
                patch.object(
                    article.time, "monotonic", side_effect=lambda: trace.append("clock") or 1
                ),
                patch("builtins.print"),
            ):
                article.worker(group, root, root)
            self.assertEqual(api.launch.call_args.args[1], runtime.PORT[group])
            self.assertEqual(
                trace,
                [
                    "ready",
                    ("url", c, "warmup-C" + str(c)),
                    ("url", "warmup-C" + str(c)),
                    "metrics",
                    "clock",
                    "replay",
                    "clock",
                    "metrics",
                ],
            )

    def test_synthetic_warmup_batch(self):
        requests = []

        def send(req, timeout):
            requests.append(req)
            return io.BytesIO(b'{"usage":{"completion_tokens":16}}')

        with patch.object(runtime, "build_opener", return_value=Mock(open=send)):
            article.warmup("http://localhost", 32, "warmup-C32")
        self.assertEqual(len(requests), 32)
        for req in requests:
            self.assertEqual(req.get_header("X-pypto-cache-namespace"), "warmup-C32")
            payload = json.loads(req.data)
            self.assertEqual(payload["max_tokens"], 16)
            self.assertEqual(len(payload["prompt"]), 32)
            self.assertNotIn("messages", payload)
