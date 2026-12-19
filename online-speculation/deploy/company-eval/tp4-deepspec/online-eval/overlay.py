"""Apply a checked evaluation-control overlay to a private copy of the pinned tree."""
from pathlib import Path
import shutil
import sys


def replace(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'Expected exactly one anchor in {path}: {old!r}')
    path.write_text(text.replace(old, new))


def apply(root):
    online = root/'serving/orthrus/online'
    service = online/'service.py'
    runtime = root/'serving/orthrus/runtime.py'
    shutil.copyfile(Path(__file__).with_name('eval_control.py'), online/'eval_control.py')
    replace(service, '        self.stopped = False\n', '''        self.stopped = False
        import os
        self.evaluation_control = None
        if os.environ.get("ORTHRUS_EVAL_CONTROL"):
            from .eval_control import EvaluationControl
            self.evaluation_control = EvaluationControl(self, os.environ["ORTHRUS_EVAL_CONTROL"])
''')
    replace(service, 'if self.policy.stop_loss is not None else None)', 'if self.policy.stop_loss is not None or self.evaluation_control is not None else None)')
    replace(service, '        self.snapshot_ms = (monotonic_ns()-started)/1e6\n', """        self.snapshot_ms = (monotonic_ns()-started)/1e6
        if getattr(self, "evaluation_control", None) is not None:
            self.evaluation_control.captured_windows += 1
            self.evaluation_control.total_snapshot_ms += self.snapshot_ms
""")
    replace(service, '                    self.skipped_high_accept_windows += 1\n', '''                    self.skipped_high_accept_windows += 1
                    if getattr(self, "evaluation_control", None) is not None:
                        self.evaluation_control.skipped_snapshot_ms += getattr(self, "snapshot_ms", 0.)
''')
    replace(service, '                                            accumulation_ms=(end-mid)/1e6, total_ms=(end-start)/1e6))', '                                            accumulation_ms=(end-mid)/1e6, total_ms=(end-start)/1e6, snapshot_ms=getattr(self, "snapshot_ms", 0.)))')
    replace(service, 'publication_ms=(end-adam)/1e6,\n                                        total_ms=(end-start)/1e6))', 'publication_ms=(end-adam)/1e6,\n                                        total_ms=(end-start)/1e6, snapshot_ms=getattr(self, "snapshot_ms", 0.)))')
    replace(service, '            self.close()\n\n    def stats(self):', '''            self.close()
        if getattr(self, "evaluation_control", None) is not None:
            self.evaluation_control.after_update()

    def stats(self):''')
    replace(service, '                    memory_budget=self.memory_budget)', '                    memory_budget=self.memory_budget, **(self.evaluation_control.metrics() if getattr(self, "evaluation_control", None) is not None else {}))')
    replace(runtime, '    def decode_batch(self, slots):\n', '''    def decode_batch(self, slots):
        if self.online is not None and not self.online.stopped and getattr(self.online, "evaluation_control", None) is not None:
            self.online.evaluation_control.poll()
''')


if __name__ == '__main__':
    apply(Path(sys.argv[1]))
