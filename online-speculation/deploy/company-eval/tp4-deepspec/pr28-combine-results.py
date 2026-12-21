"""Merge completed new-head priority and repaired remaining result rows without overwriting either run."""
import csv
from pathlib import Path
import sys

SUITES = ("deepspec", "speed", "longswe")
REVISIONS = ("373dcafaf527f77e8af1cbb2a216c7bc36d83a91", "de2fd45cd5fd32b4d3c26e525f8407d5d0cfc585")


def combine(prior, remaining):
    rows = []
    columns = None
    seen = set()
    for root, revision in zip((prior, remaining), REVISIONS):
        for suite in SUITES:
            path = root / f"{suite}-summary.tsv"
            if not path.is_file():
                continue
            with path.open() as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                if columns is None:
                    columns = reader.fieldnames
                elif reader.fieldnames != columns:
                    raise ValueError(f"Inconsistent report columns: {path}")
                for row in reader:
                    key = (suite, row["dataset"], row["C"])
                    if key in seen:
                        raise ValueError(f"Duplicated measurement: {key}")
                    seen.add(key)
                    rows.append(dict(suite=suite, orthrus_revision=revision, source_run=str(root), **row))
    if not columns:
        raise ValueError("Missing priority/remaining summary files")
    target = remaining / "combined-summary.tsv"
    pending = target.with_suffix(".tmp")
    with pending.open("w") as stream:
        writer = csv.DictWriter(stream, ["suite", "orthrus_revision", "source_run", *columns],
                                delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(target)


if __name__ == "__main__":
    combine(*map(Path, sys.argv[1:]))
