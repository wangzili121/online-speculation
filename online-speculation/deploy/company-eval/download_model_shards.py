"""Download the same Qwen BF16 shards from the pinned ModelScope mirror."""

import argparse
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def report_progress(root, shards):
    total = sum(spec["size"] for spec in shards.values())
    saved, complete = 0, 0
    for name, spec in shards.items():
        try:
            size = (root / name).stat().st_size
        except FileNotFoundError:
            try:
                size = (root / f".{name}.modelscope.part").stat().st_size
            except FileNotFoundError:
                continue
        else:
            complete += int(size == spec["size"])
        saved += min(size, spec["size"])
    print(f"ModelScope: {saved / 2**30:.2f}/{total / 2**30:.2f} GiB saved "
          f"({saved / total:.1%}), {complete}/{len(shards)} complete files", flush=True)


def download(root, url, name, spec):
    final = root / name
    partial = root / f".{name}.modelscope.part"

    def matches(path):
        return path.stat().st_size == spec["size"] and sha256(path) == spec["sha256"]

    if final.exists():
        if not matches(final):
            raise ValueError(f"{final} differs from the pinned weight. Choose another MODEL_ROOT.")
        print(f"Verified existing {name}", flush=True)
        return
    if partial.exists() and partial.stat().st_size >= spec["size"]:
        if matches(partial):
            partial.replace(final)
            return
        partial.unlink()

    print(f"Downloading {name} from ModelScope", flush=True)
    subprocess.run([
        "curl", "--fail", "--silent", "--show-error", "--location",
        "--retry", "2", "--connect-timeout", "15", "--speed-time", "45", "--speed-limit", "1024",
        "--continue-at", "-", "--output", str(partial), f"{url}/{name}",
    ], check=True)
    if not matches(partial):
        partial.unlink()
        raise ValueError(f"ModelScope checksum mismatch for {name}")
    partial.replace(final)
    print(f"Verified {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("hf_revision")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    manifest = json.loads(Path(__file__).with_name("modelscope-shards.json").read_text())
    if args.hf_revision != manifest["huggingface_revision"]:
        raise ValueError("ModelScope shard manifest is for a different Hugging Face revision")
    url = (f"https://www.modelscope.cn/models/{manifest['repo']}"
           f"/resolve/{manifest['modelscope_revision']}")
    with (args.directory / ".modelscope-download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            shards = manifest["shards"]
            print(f"ModelScope weights directory: {args.directory.resolve()}", flush=True)
            pending = {pool.submit(download, args.directory, url, name, spec)
                       for name, spec in shards.items()}
            while pending:
                finished, pending = wait(pending, timeout=15, return_when=FIRST_EXCEPTION)
                for task in finished:
                    task.result()
                report_progress(args.directory, shards)


if __name__ == "__main__":
    main()
