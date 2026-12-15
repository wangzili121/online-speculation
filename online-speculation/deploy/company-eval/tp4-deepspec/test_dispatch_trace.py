import io
from pathlib import Path
from types import SimpleNamespace
import unittest

import dispatch_trace


class TraceTest(unittest.TestCase):
    def test_forward_and_error(self):
        class Worker:
            def _submit_compiled(self, program, x, config):
                return config, x

        def submit(orch, cid, args, config, worker):
            if worker == 3:
                raise RuntimeError("chip failure")
            return args

        runner = SimpleNamespace(DistributedWorker=Worker, _submit_chip=submit)
        out = io.StringIO()
        dispatch_trace.install(runner, out)
        secret = "no tensor values"
        p = SimpleNamespace(output_dir=Path("/tmp/test"))
        self.assertEqual(Worker()._submit_compiled(p, secret, config=1), (1, secret))
        callables = {"copy_checkpoint_rank": object()}

        def chip(i, callables):
            return runner._submit_chip(None, callables["copy_checkpoint_rank"], secret, None, i)

        for _ in range(2):
            self.assertEqual(chip(0, callables), secret)
        with self.assertRaisesRegex(RuntimeError, "chip failure"):
            chip(3, callables)
        lines = out.getvalue()
        self.assertIn("program 1 test", lines)
        self.assertIn("chip 0 2 chip copy_checkpoint_rank", lines)
        self.assertIn("chip 3 1 chip copy_checkpoint_rank", lines)
        self.assertNotIn(secret, lines)
