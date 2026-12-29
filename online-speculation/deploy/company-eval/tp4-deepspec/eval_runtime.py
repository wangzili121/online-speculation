"""Shared TP4 host and container checks. Only the standard library is required."""

from concurrent.futures import ThreadPoolExecutor
import errno
import http.client
import json
from pathlib import Path
import socket
import threading
import time
from urllib.request import Request, ProxyHandler, build_opener

PORT = {"0123": 18070, "4567": 19070}
HEADER = "x-pypto-cache-namespace"


def check_ports():
    low = int(Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0])
    if max(PORT.values()) >= low:
        raise RuntimeError(f"HTTP ports {PORT} must be below ip_local_port_range {low}")


def wait_bind(port):
    until = time.monotonic() + 75
    while True:
        try:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", port))
                sock.listen(1)
            return
        except OSError as exc:
            left = until - time.monotonic()
            if exc.errno != errno.EADDRINUSE or left <= 0:
                raise
            time.sleep(min(3, left))


def get(url):
    with build_opener(ProxyHandler({})).open(url, timeout=6) as response:
        return json.load(response)


def ready(proc, url, timeout, probe=get):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError("Service exited during startup")
        try:
            if probe(url + "/health").get("status") == "ready":
                return probe(url + "/metrics")
        except (OSError, ValueError, http.client.HTTPException):
            pass
        time.sleep(5)
    raise TimeoutError("Service startup timeout")


def warmup(url, concurrency, namespace):
    """Submit a single synchronized batch, independent of any evaluation fixture."""
    barrier = threading.Barrier(concurrency, timeout=30)

    def send(index):
        payload = dict(
            model="qwen38-tp4",
            prompt=[1000 + index] * 32,
            temperature=0,
            ignore_eos=True,
            max_tokens=16,
            stream=False,
        )
        req = Request(
            url + "/v1/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", HEADER: namespace},
        )
        barrier.wait()
        with build_opener(ProxyHandler({})).open(req, timeout=7200 if concurrency == 64 else 600) as response:
            if json.load(response)["usage"]["completion_tokens"] != 16:
                raise RuntimeError("Incomplete warmup")

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        list(pool.map(send, range(concurrency)))
