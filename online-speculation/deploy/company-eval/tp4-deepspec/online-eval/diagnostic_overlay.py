"""Extend only the private diagnostic overlay with a no-optimizer loss probe."""
from pathlib import Path
import shutil
import sys
from overlay import replace


def apply(root):
    online=root/"serving/orthrus/online"
    service=online/"service.py"
    shutil.copyfile(Path(__file__).with_name("diagnostic_control.py"),online/"diagnostic_control.py")
    replace(service,"from .eval_control import EvaluationControl",
            "from .diagnostic_control import DiagnosticControl as EvaluationControl")
    replace(service,"                    self.window.commit(target.position,decision[1])",
            """                    if self.evaluation_control is not None:
                        self.evaluation_control.teacher_rows(answers[index], rows)
                    self.window.commit(target.position,decision[1])""")
    replace(service,"                self._snapshot(loop,lane,target,decision,index)\n                break",
            """                self._snapshot(loop,lane,target,decision,index)
                if self.evaluation_control is not None:
                    self.evaluation_control.begin_window(self.request, answer, self.window.anchor_position)
                break""")
    replace(service,"        mid = monotonic_ns()\n        completed = self.optimizer.collect",
            """        mid = monotonic_ns()
        if self.evaluation_control is not None and self.evaluation_control.probing:
            self.evaluation_control.record_loss(loss, self.window.collected)
            self.next_round = self.rounds + self.policy.interval(self.updates)
            return
        completed = self.optimizer.collect""")


if __name__=="__main__":
    apply(Path(sys.argv[1]))
