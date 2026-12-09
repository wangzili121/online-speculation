"""Pick the converted draft weights used by a saved K16 evaluation."""

import json
from pathlib import Path
import sys

from prepare_data import digest


def resolve_head(reference, cache):
    expected = reference["head_hashes"]
    files = ("manifest.json", "rank0.safetensors", "rank1.safetensors")
    for manifest in sorted(cache.glob("*/*/manifest.json")):
        if all((manifest.parent / name).is_file() and digest(manifest.parent / name) == expected[name]
               for name in files):
            return manifest.parent
    raise SystemExit(f"No converted head under {cache} matches all three saved SHA-256 hashes. "
                     "Set HEAD_ROOT to the exact converted head used by the saved K16 run.")


if __name__ == "__main__":
    report, cache, override = sys.argv[1:]
    reference = json.loads(Path(report).read_text())
    if not reference["complete"] or reference["config"]["width"] != 16:
        raise SystemExit("UBTree requires a completed K16 report")
    print(Path(override) if override else resolve_head(reference, Path(cache)))
    print(reference.get("image_id") or "")
