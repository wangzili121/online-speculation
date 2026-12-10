"""Verify the BF16 files and provide the pinned runtime with a read-only model view."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


METADATA = {
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "model.safetensors.index.json": "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
}


def digest(path):
    hasher = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "manifest", "view"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.manifest.read_text())
    revision = reference["huggingface_revision"]
    shards = reference["shards"]
    for name, value in METADATA.items():
        if digest(args.model / name) != value:
            raise ValueError(f"Base model metadata checksum mismatch: {name}")
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(shards):
        raise ValueError("Base model index does not match the pinned BF16 shards")
    for name, spec in shards.items():
        path = args.model / name
        if path.stat().st_size != spec["size"] or digest(path) != spec["sha256"]:
            raise ValueError(f"Base model shard checksum mismatch: {name}")
    args.view.mkdir()
    for path in args.model.iterdir():
        if not path.name.startswith(".") and path.is_file():
            (args.view / path.name).symlink_to(Path("/model-assets") / path.name)
    cache = args.view / ".cache/huggingface/download"
    cache.mkdir(parents=True)
    (cache / "config.json.metadata").write_text(revision + "\n")
    (args.view.parent / "base-verification.json").write_text(
        json.dumps(dict(revision=revision, metadata=METADATA, shards=shards), indent=2) + "\n")
    print(f"Verified {len(shards)} base model shards")


if __name__ == "__main__":
    main()
