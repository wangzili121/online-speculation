"""Pick the converted draft weights used by a saved K16 evaluation."""

import json
from pathlib import Path
import sys

from prepare_data import digest


def resolve_head(reference, cache, override=None):
    expected = reference["head_hashes"]
    files = ("manifest.json", "rank0.safetensors", "rank1.safetensors")
    candidates = [override] if override else sorted(p.parent for p in cache.glob("*/*/manifest.json"))
    for candidate in candidates:
        if all((candidate / name).is_file() and digest(candidate / name) == expected[name]
               for name in files):
            return candidate
    if override:
        raise SystemExit(f"HEAD_ROOT {override} does not match the converted head in the saved K16 report")
    raise SystemExit(f"No converted head under {cache} matches all three saved SHA-256 hashes. "
                     "Set HEAD_ROOT to the exact converted head used by the saved K16 run.")


if __name__ == "__main__":
    report, cache, override = sys.argv[1:]
    reference = json.loads(Path(report).read_text())
    if not reference["complete"] or reference["config"]["width"] != 16:
        raise SystemExit("A completed K16 report is required")
    print(resolve_head(reference, Path(cache), Path(override) if override else None))
    print(reference.get("image_id") or "")
