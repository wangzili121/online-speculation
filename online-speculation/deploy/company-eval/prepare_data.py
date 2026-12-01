"""Download public workload sources and construct reproducible, separate request pools."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile

GSM = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data"
GSM_CDN = "https://cdn.jsdelivr.net/gh/openai/grade-school-math@3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data"
SOURCES = {
    "gsm8k-train.jsonl": GSM + "/train.jsonl",
    "gsm8k-test.jsonl": GSM + "/test.jsonl",
    "spoc.zip": "https://sumith1896.github.io/spoc/data/spoc.zip",
    "ifeval.jsonl": "https://raw.githubusercontent.com/google-research/google-research/26d8ccdab6fec61b5c83ad6327ea8bda9e580288/instruction_following_eval/data/input_data.jsonl",
    "cfbench.json": "https://cdn.jsdelivr.net/gh/PKU-Baichuan-MLSystemLab/CFBench@0bcbf9b0bcf21113a9813f86ed51a2135b328e41/data/cfbench_data.json",
    "bird-sqlite.jsonl": "https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/5b256b5/baseline_inference/mini_dev_sqlite.jsonl",
}
EXPECTED = {
    "gsm8k-train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "gsm8k-test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "spoc.zip": "9a4439f7c61ee948a6522f93bcfa5495ac6cdfa6ffcd9b2807a093ed7130e7d1",
    "ifeval.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    "cfbench.json": "f28bfe94420ff61063183712179988718c6caedcdd3d0635cc6d0383289796fc",
    "bird-sqlite.jsonl": "b060ee9cb69be62a052f5e40367afeb2cf08f345f15ca318fd9a0f9bf52d53ef",
}
DOMAIN_FILES = {
    "gsm8k": ("gsm8k-train.jsonl", "gsm8k-test.jsonl"),
    "spoc": ("spoc.zip",),
    "ifeval": ("ifeval.jsonl",),
    "cfbench": ("cfbench.json",),
    "bird": ("bird-sqlite.jsonl",),
    "business": (),
}


def data_files(domain):
    return tuple(SOURCES) if domain == "mixed" else DOMAIN_FILES[domain]


def download(directory, domains=None):
    directory.mkdir(parents=True, exist_ok=True)
    names = tuple(SOURCES) if not domains else dict.fromkeys(name for domain in domains for name in data_files(domain))
    for name in names:
        url = SOURCES[name]
        target = directory / name
        if not target.is_file():
            temporary = target.with_suffix(".part")
            command = ["curl", "-fsSL", "--retry", "1", "--connect-timeout", "10", "--max-time", "90", "-o", temporary]
            if url.startswith(GSM):
                result = subprocess.run([*command, url.replace(GSM, GSM_CDN)], check=False)
                if result.returncode != 0 or digest(temporary) != EXPECTED[name]:
                    subprocess.run([*command, url], check=True)
            else:
                subprocess.run([*command, url], check=True)
            if digest(temporary) != EXPECTED[name]:
                raise ValueError(f"Downloaded bytes for {name} failed SHA256 validation")
            temporary.replace(target)
        if digest(target) != EXPECTED[name]:
            raise ValueError(f"Cached {target} differs from the pinned public file")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else digest_stream(stream)


def digest_stream(stream):
    h = hashlib.sha256()
    for data in iter(lambda: stream.read(8 << 20), b""):
        h.update(data)
    return h.hexdigest()


def validate_spoc(path):
    if digest(path) != EXPECTED["spoc.zip"]:
        raise ValueError("SPoC ZIP differs from the checked 1.1 archive")


def json_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def prompt_text(row):
    value = row.get("prompt", row.get("question"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty prompt or question string")
    return value.strip()


def key(value):
    return " ".join(value.casefold().split())


def from_spoc(path, member):
    groups = {}
    with zipfile.ZipFile(path) as archive, archive.open(member) as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"), delimiter="\t"):
            problem, submission, worker = row["probid"], row["subid"], row["workerid"]
            groups.setdefault((problem, submission, worker), []).append(row)
    unique = {}
    for (problem, submission, worker), rows in sorted(groups.items()):
        lines = ["  " * int(row["indent"]) + row["text"].strip()
                 for row in sorted(rows, key=lambda value: int(value["line"])) if row["text"].strip()]
        if len(lines) < 5:
            continue
        prompt = "Translate this pseudocode into C++17. Output code only.\n\n" + "\n".join(lines)
        order = (len(prompt), submission, worker)
        if problem not in unique or order < unique[problem][0]:
            unique[problem] = (order, prompt)
    return [{"id": "spoc:" + problem, "prompt": prompt} for problem, (_, prompt) in sorted(unique.items())]


def bird_prompt(row):
    official = row["prompt"]
    _, marker, schema = official.partition("Database Schema:\n")
    if not marker:
        raise ValueError("Unknown BIRD prompt schema section")
    ddl, marker, _ = schema.partition("\nThis schema describes")
    if not marker or "CREATE TABLE" not in ddl:
        raise ValueError("Unknown BIRD DDL layout")
    compact = "\n".join(line.split(" -- ", 1)[0].strip() for line in ddl.splitlines() if line.strip())
    prompt = "Write one SQLite query to answer the question. Output only SQL.\n\n" + compact
    if row.get("evidence"):
        prompt += "\n\nEvidence: " + row["evidence"].strip()
    return prompt + "\n\nQuestion: " + row["question"].strip()


def public_sources(directory, domain="mixed"):
    sources = {}
    if domain in ("mixed", "gsm8k"):
        sources["gsm8k"] = tuple(
            [{"id": f"gsm8k:{split}:{i}", "prompt": prompt_text(row)}
             for i, row in enumerate(json_rows(directory / f"gsm8k-{split}.jsonl"))]
            for split in ("train", "test"))
    if domain in ("mixed", "spoc"):
        archive = directory / "spoc.zip"
        validate_spoc(archive)
        train = from_spoc(archive, "train/split/spoc-train-train.tsv")
        test = from_spoc(archive, "test/spoc-testp.tsv")
        held_ids = {row["id"] for row in test}
        sources["spoc"] = ([row for row in train if row["id"] not in held_ids], test)
    if domain in ("mixed", "ifeval"):
        instruction = [{"id": f"ifeval:{row['key']}", "prompt": prompt_text(row)}
                       for row in json_rows(directory / "ifeval.jsonl")]
        sources["ifeval"] = (instruction, instruction)
    if domain in ("mixed", "bird"):
        rows = [{"id": f"bird:{row['question_id']}", "group": row["db_id"], "prompt": bird_prompt(row)}
                for row in json_rows(directory / "bird-sqlite.jsonl")]
        sources["bird"] = (rows, rows)
    if domain in ("mixed", "cfbench"):
        rows = [{"id": f"cfbench:{row['idx']}", "group": row["doamin"], "prompt": prompt_text(row)}
                for row in json.loads((directory / "cfbench.json").read_text(encoding="utf-8"))
                if row["source"] == "tob"]
        sources["cfbench"] = (rows, rows)
    return sources


def tokenize_workload(args, tokenizer):
    sources = public_sources(args.data, args.domain)
    if args.business:
        business = [{**row, "id": f"business:{row.get('id', index)}", "prompt": prompt_text(row)}
                    for index, row in enumerate(json_rows(args.business))]
        if any(row.get("split") not in ("stream", "holdout") for row in business):
            raise ValueError("Business JSONL rows require split=stream or holdout")
        sources["business"] = tuple([row for row in business if row["split"] == split]
                                    for split in ("stream", "holdout"))
    wanted = tuple(sources) if args.domain == "mixed" else (args.domain,)
    excluded = {key(prompt_text(row)) for row in json_rows(args.exclude)} if args.exclude else set()
    # Exact normalized prompt de-duplication. Near duplicates and source-level
    # contamination require the training team's provenance or a separate audit.
    used_prompts, used_ids = set(excluded), set()
    pools = {}
    max_input = args.context - args.max_tokens
    for split, count in (("holdout", args.holdout), ("stream", args.stream)):
        for domain in wanted:
            rows = sources[domain][split == "holdout"]
            ranked = sorted(rows, key=lambda row: hashlib.sha256(
                f"{args.seed}:{split}:{row['id']}".encode()).digest())
            kept = []
            for row in ranked:
                normalized = key(row["prompt"])
                if normalized in used_prompts or row["id"] in used_ids:
                    continue
                enc = tokenizer.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}], tokenize=True,
                    add_generation_prompt=True, enable_thinking=False)
                ids = list(enc["input_ids"] if hasattr(enc, "keys") else enc)
                if not 0 < len(ids) <= max_input:
                    continue
                kept.append({"id": row["id"], "domain": domain, "tokens": ids, "group": row.get("group", "")})
                used_prompts.add(normalized)
                used_ids.add(row["id"])
                if len(kept) >= count:
                    break
            if len(kept) < count:
                raise ValueError(f"{domain}/{split}: only {len(kept)} eligible prompts of {count}; "
                                 "reduce counts or output budget, or use context 1024")
            pools[split, domain] = sorted(kept, key=lambda row: row["group"])
    # Round-robin homogeneous batches, with identical order for each experiment arm.
    return {split: [batch for start in range(0, count, args.concurrency) for domain in wanted
                    if (batch := pools[split, domain][start:start + args.concurrency])]
            for split, count in (("stream", args.stream), ("holdout", args.holdout))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("domains", nargs="*", choices=tuple(DOMAIN_FILES) + ("mixed",))
    args = parser.parse_args()
    download(args.data, args.domains)
    for source in dict.fromkeys(name for domain in args.domains or ["mixed"] for name in data_files(domain)):
        print(source, digest(args.data / source))
