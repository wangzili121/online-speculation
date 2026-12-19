"""Evaluation-only scheduler-thread control for exact published step boundaries."""
import json
from pathlib import Path


class EvaluationControl:
    def __init__(self, service, path):
        self.service = service
        self.path = Path(path)
        self.target = 0
        self.paused = False
        self.stamp = None
        self.skipped_snapshot_ms = 0.0
        self.captured_windows = 0
        self.total_snapshot_ms = 0.0
        self.poll()

    def poll(self):
        s = self.service
        if s.stopped:
            return
        stat = self.path.stat()
        if stat.st_mtime_ns == self.stamp:
            return
        command = json.loads(self.path.read_text())
        self.stamp = stat.st_mtime_ns
        if command.get('detach') is True:
            # Publications occur every optimizer step. Discard unfinished
            # accumulation and teacher windows, preserving published banks.
            if s.updates != s.published:
                raise RuntimeError('cannot detach unpublished optimizer state')
            s.stopped = True
            self.paused = True
            s.runtime.closed.online = None
            s.close()
            return
        target = command.get('target')
        if type(target) is not int or not s.updates < target <= s.policy.max_updates:
            raise ValueError('invalid online evaluation checkpoint')
        if self.target and not self.paused:
            raise RuntimeError('target change requires a paused checkpoint')
        self.target = target
        if self.paused:
            self.paused = False
            s.runtime.closed.online = s

    def after_update(self):
        s = self.service
        if s.updates == self.target:
            if s.published != s.updates:
                raise RuntimeError('checkpoint must be published')
            self.paused = True
            s.runtime.closed.online = None
        elif s.updates > self.target:
            raise RuntimeError('online optimizer overshot checkpoint')

    def metrics(self):
        return dict(evaluation_target=self.target, evaluation_paused=self.paused,
                    skipped_snapshot_ms=self.skipped_snapshot_ms, captured_windows=self.captured_windows,
                    total_snapshot_ms=self.total_snapshot_ms)
