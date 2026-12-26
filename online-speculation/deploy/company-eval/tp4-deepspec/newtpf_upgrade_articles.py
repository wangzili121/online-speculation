"""Upgrade the article worker in an already verified node8 bundle, preserving the earlier run."""
import fcntl
from pathlib import Path
import sys
import tempfile

import newtpf_node8 as n

OLD = "1da63dfcc94ce79f1423f132d40c083c6c894e6206e117eecfa2c2676f13d8f8"
NEW = "d9db5cc145ab1b9c11632c1ab70d6ab90cbac429a3cf64a80072b4b29dd1f544"
WORKER = "eval/newtpf_articles.py"


def upgrade(root, incoming):
    n.host("node8")
    n.require(root == n.node.HERE.parent and root.parent == n.WORK and root.name.startswith(n.BASENAME),
              "Wrong bundle")
    with (root/".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = n.read(root/"verified.json")
        manifest = n.read(root/"bundle.json")
        n.require(receipt == dict(image=manifest["image"], bundle=n.sha(root/"bundle.json")), "Invalid receipt")
        n.require(n.sha(incoming) == NEW, "Unexpected new worker")
        old = manifest["files"][WORKER]
        n.require(old in (OLD, NEW) and n.sha(root/WORKER) == old, "Unexpected worker revision")
        if old == NEW:
            print("Worker already upgraded")
            return
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            staging = Path(tmp)
            worker = staging/"newtpf_articles.py"
            worker.write_bytes(incoming.read_bytes())
            compile(worker.read_bytes(), str(worker), "exec")
            manifest["files"][WORKER] = NEW
            updated = staging/"bundle.json"
            n.node.freeze(updated, manifest)
            verified = staging/"verified.json"
            n.node.freeze(verified, dict(image=manifest["image"], bundle=n.sha(updated)))
            worker.replace(root/WORKER)
            updated.replace(root/"bundle.json")
            verified.replace(root/"verified.json")
        print("Worker upgraded; existing inputs and results retained")


if __name__ == "__main__":
    upgrade(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
