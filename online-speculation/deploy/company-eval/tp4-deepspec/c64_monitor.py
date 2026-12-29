"""C64 queue and KV sampling, without adding requests to the measured cohort."""
import json
import threading
import time
from contextlib import contextmanager
from eval_runtime import get


def validate(before, after):
    for snapshot in (before, after):
        cfg = snapshot["config"]
        if (cfg["max_num_seqs"], cfg["max_queued_requests"], cfg["queue_timeout_s"]) != (32, 128, 0):
            raise ValueError("C64 runtime mismatch")
    for key in ("queue_full", "queue_timeout", "execution_timeout", "device_timeout", "runtime_error", "kv_capacity"):
        if after["request_counters"][key] != before["request_counters"][key]:
            raise ValueError("C64 " + key)
    for key in ("errors", "cancelled"):
        if after["requests"][key] != before["requests"][key]:
            raise ValueError("C64 server " + key)


def summarize(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    samples = [r for r in rows if "queued" in r]
    if not samples:
        raise ValueError("No queue samples")
    result = dict(queue_samples=len(samples), sample_errors=len(rows)-len(samples),
                  queued_peak=max(r["queued"] for r in samples),
                  active_peak=max(r["active"] for r in samples),
                  kv_peak=max(r["kv_admitted_tokens"] for r in samples))
    if result["active_peak"] > 32 or result["queued_peak"] > 128:
        raise ValueError("C64 scheduler capacity")
    return result


@contextmanager
def sample(folder, url):
    path = folder / "runtime-samples.jsonl"
    stop, result = threading.Event(), {}
    def poll():
        with path.open("x", buffering=1) as log:
            while not stop.wait(1):
                try:
                    m = get(url + "/metrics")
                    s = m["scheduler"]
                    cache = m["tp4"]["cache"]
                    row = dict(time=time.time(), active=s["active"], queued=s["queued"],
                               kv_admitted_tokens=cache["admitted_pages"] * 128,
                               completed=m["requests"]["completed"])
                except Exception as exc:
                    row = dict(sample_error=type(exc).__name__)
                print(json.dumps(row), file=log)
    worker = threading.Thread(target=poll)
    worker.start()
    try:
        yield result
    finally:
        stop.set()
        worker.join()
    result.update(summarize(path))
