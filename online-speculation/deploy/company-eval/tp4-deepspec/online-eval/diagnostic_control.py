"""Read-only loss probes on the resident training graph, used only for diagnosis."""
import hashlib
import json
import math

from .eval_control import EvaluationControl


def token_digest(ids):
    return hashlib.sha256(json.dumps(list(ids),separators=(",",":")).encode()).hexdigest()


class DiagnosticControl(EvaluationControl):
    def __init__(self, service, path):
        self.probing = False
        self.probe_records = []
        self.probe_key = None
        self.probe_teacher = []
        super().__init__(service,path)

    def poll(self):
        s = self.service
        if s.stopped:
            return
        stat = self.path.stat()
        if stat.st_mtime_ns == self.stamp:
            if self.paused and not self.probing:
                s.runtime.closed.online = None
            return
        command = json.loads(self.path.read_text())
        if command.get("probe") is True or command.get("pause") is True:
            if s.updates != s.published or s.window is not None:
                raise RuntimeError("Probe/pause requires a drained cohort and published weights")
            self.stamp = stat.st_mtime_ns
            self.paused = True
            self.probing = command.get("probe") is True
            if self.probing:
                self.probe_records = []
                self.probe_key = None
                self.probe_teacher = []
                s.next_round = s.rounds
            s.runtime.closed.online = s if self.probing else None
            return
        self.probing = False
        super().poll()

    def begin_window(self, request, answer, anchor):
        if self.probing:
            self.probe_key = (token_digest(request.prompt_ids), anchor,
                              token_digest([*request.prompt_ids,*request.generated,*answer]))
            self.probe_teacher = []

    def teacher_rows(self, answers, rows):
        if self.probing:
            self.probe_teacher.extend(answers[i] for i in rows)

    def record_loss(self, loss, valid):
        if not self.probing or self.probe_key is None or len(self.probe_teacher) != valid:
            raise RuntimeError("Invalid frozen loss probe teacher window")
        if loss is None or not math.isfinite(loss):
            raise RuntimeError("Missing/nonfinite frozen probe loss")
        s = self.service
        if s.updates != s.published:
            raise RuntimeError("Frozen probe observed unpublished weights")
        self.probe_records.append(dict(prompt=self.probe_key[0],anchor=self.probe_key[1],
            prefix=self.probe_key[2],teacher=token_digest(self.probe_teacher),valid=valid,loss=loss))
        self.probe_key = None
        self.probe_teacher = []

    def metrics(self):
        return dict(super().metrics(),diagnostic_probing=self.probing,
                    diagnostic_probe_records=self.probe_records)
