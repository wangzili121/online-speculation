"""Select the overnight buckets while preserving every frozen request."""
import json
from pathlib import Path
import sys

from prepare import digest, write_json

source, output = map(Path, sys.argv[1:])
buckets = {
    "speed": [f"throughput_{length}-{entropy}_entropy" for length in ("8k", "32k", "100k")
              for entropy in ("low", "high")],
    "longswe": [f"longswe-{length}" for length in ("32k", "64k", "128k")],
}
for suite, names in buckets.items():
    data = (source / f"{suite}.json").read_bytes()
    fixture = json.loads(data)
    if fixture["suite"] != suite:
        raise ValueError(f"Unexpected suite in {suite}.json")
    selected = {name: fixture["rows"][name] for name in names}
    if any(len(rows) != 32 for rows in selected.values()):
        raise ValueError(f"{suite}: every selected bucket must contain exactly 32 requests")
    fixture.update(rows=selected, sampling={name: fixture["sampling"][name] for name in names},
                   parent_fixture_sha256=digest(data))
    path = output / f"{suite}.json"
    if path.is_file():
        if json.loads(path.read_bytes()) != fixture:
            raise ValueError(f"Frozen fixture changed at {path}. Choose a new run directory.")
    else:
        write_json(path, fixture)
