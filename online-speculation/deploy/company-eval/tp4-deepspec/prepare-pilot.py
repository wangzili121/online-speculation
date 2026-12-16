"""Select the fixed four-hour pilot from existing Wave 2 fixtures."""

import argparse
import json
from pathlib import Path

from prepare import digest, write_json

BUCKETS = {
    "speed": ("throughput_32k-low_entropy", "throughput_32k-high_entropy",
              "throughput_100k-low_entropy", "throughput_100k-high_entropy"),
    "longswe": ("longswe-64k", "longswe-128k"),
}
LIMIT = 12


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    for suite, buckets in BUCKETS.items():
        source = (args.source / f"{suite}.json").read_bytes()
        fixture = json.loads(source)
        if fixture["suite"] != suite:
            raise ValueError(f"Unexpected suite in {suite}.json")
        rows = {bucket: fixture["rows"][bucket][:LIMIT] for bucket in buckets}
        if any(len(prompts) != LIMIT for prompts in rows.values()):
            raise ValueError(f"{suite}: pilot needs {LIMIT} frozen requests per bucket")
        sampling = {name: dict(fixture["sampling"][name], chosen=len(prompts),
                               input_min=min(len(row["tokens"]) for row in prompts),
                               input_max=max(len(row["tokens"]) for row in prompts))
                    for name, prompts in rows.items()}
        fixture.update(rows=rows, sampling=sampling, limit=LIMIT, parent_fixture_sha256=digest(source))
        path = args.output / f"{suite}.json"
        if path.exists():
            if json.loads(path.read_bytes()) != fixture:
                raise ValueError(f"Pilot source changed for {path}. Use a new RUN_DIR.")
        else:
            write_json(path, fixture)


if __name__ == "__main__":
    main()
