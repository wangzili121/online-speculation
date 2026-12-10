"""Download public workload sources and construct reproducible, separate request pools."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tarfile
import tempfile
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
DEEPSPEC_REV = "005e03b81cec38b7da6399833d609ee89a2587f2"
DEEPSPEC_SEED = 980406
DEEPSPEC_COUNTS = {
    "gsm8k": 500, "math500": 500, "aime25": 30, "mbpp": 256, "humaneval": 164,
    "livecodebench": 500, "mt-bench": 80, "alpaca": 500, "arena-hard-v2": 500,
}
DEEPSPEC_URL = f"https://codeload.github.com/deepseek-ai/DeepSpec/tar.gz/{DEEPSPEC_REV}"
ARENA_TAGGED_FILE = "arena-hard-v2-tagged.jsonl"
ARENA_TAGGED_SHA = "6cfe75abb0e09cd39e7f9b0b18ea96d41be2d4d9ddf76dc1d07d78b6accb2039"
ARENA_TAGGED_PATH = "/datasets/lmarena-ai/arena-hard-auto/resolve/97c449b/data/arena-hard-v2.0/question.jsonl"
DEEPSPEC_HASHES = {
    "gsm8k": "63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f",
    "math500": "4f530d9d3126dca41c12a96e78ec0dd460b7202052ba86101c4da159cea33aac",
    "aime25": "b8835996839caa1d982c5bb9ecaeca636424f0b8ed9f33a40b084feb1c1766d0",
    "mbpp": "019b981f7122e39ce58866cf93f4206511c72532cb537bbaf298753a0f128ba7",
    "humaneval": "7aaed6a3987007ecee4851ee4572fde214aa2a36ae83fa21be9c5f443aa71675",
    "livecodebench": "40ed536492f331ac27b3b68506072366ca1d3a304b92c31d822574e778c87318",
    "mt-bench": "df05defbcea350dff39f7d2996a7cba8a029e6e06069dfcdab11ceb998d743b0",
    "alpaca": "c1f1623ac08e4c4f024604bb2689a024963eb7eb9dbbc29e57dda5a11d87e07b",
    "arena-hard-v2": "e5fcce94ffb1a2ef2082b5c63ac36608f2b7faf00da13ecb94ce2adc649b7b91",
}
DOMAIN_FILES["dspark"] = tuple(f"deepspec-{name}.jsonl" for name in DEEPSPEC_HASHES)


def download_deepspec(directory):
    missing = [name for name in DEEPSPEC_HASHES if not (directory / f"deepspec-{name}.jsonl").is_file()]
    if missing:
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            bundle = Path(scratch) / "deepspec.tar.gz"
            subprocess.run(["curl", "-fsSL", "--retry", "2", "--connect-timeout", "10",
                            "--max-time", "120", "-o", bundle, DEEPSPEC_URL], check=True)
            with tarfile.open(bundle, "r:gz") as archive:
                for name in missing:
                    member = archive.getmember(f"DeepSpec-{DEEPSPEC_REV}/eval_datasets/{name}.jsonl")
                    if not member.isfile():
                        raise ValueError(f"DeepSpec {name} is not a regular archive file")
                    target = directory / f"deepspec-{name}.jsonl"
                    with archive.extractfile(member) as stream:
                        raw = stream.read()
                    if hashlib.sha256(raw).hexdigest() != DEEPSPEC_HASHES[name]:
                        raise ValueError(f"DeepSpec {name} differs from the published bundle")
                    temporary = Path(scratch) / target.name
                    temporary.write_bytes(raw)
                    temporary.replace(target)
    for name, expected in DEEPSPEC_HASHES.items():
        if digest(directory / f"deepspec-{name}.jsonl") != expected:
            raise ValueError(f"Cached DeepSpec {name} differs from the published bundle")


def data_files(domain):
    return tuple(SOURCES) if domain == "mixed" else DOMAIN_FILES[domain]


def download(directory, domains=None):
    directory.mkdir(parents=True, exist_ok=True)
    names = tuple(SOURCES) if not domains else dict.fromkeys(name for domain in domains for name in data_files(domain))
    if domains and "dspark" in domains:
        download_deepspec(directory)
    for name in names:
        if name not in SOURCES:
            continue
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


def download_tagged_arena(directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ARENA_TAGGED_FILE
    if not target.exists():
        endpoint = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"
        with tempfile.TemporaryDirectory(dir=directory) as scratch:
            temporary = Path(scratch) / target.name
            subprocess.run(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "12", "--max-time", "90",
                            "-o", temporary, endpoint.rstrip("/") + ARENA_TAGGED_PATH + "?download=true"], check=True)
            if digest(temporary) != ARENA_TAGGED_SHA:
                raise ValueError("Arena question file differs from the pinned official release")
            temporary.replace(target)
    if digest(target) != ARENA_TAGGED_SHA:
        raise ValueError(f"Cached {target} differs from the pinned official release")
    print(target, ARENA_TAGGED_SHA)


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
    if domain == "dspark":
        return {
            name: ([
                {"id": f"deepspec:{name}:{i}", "prompt": row["turns"][0]}
                for i, row in enumerate(json_rows(directory / f"deepspec-{name}.jsonl"))
            ], [])
            for name in DEEPSPEC_HASHES
        }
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


def prompt_tokens(tokenizer, prompt):
    encoded = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False)
    return list(encoded["input_ids"] if hasattr(encoded, "keys") else encoded)


def request_waves(pools, concurrency):
    return [wave for start in range(0, max(map(len, pools.values()), default=0), concurrency)
            for rows in pools.values() if (wave := rows[start:start + concurrency])]


def official_deepspec_workload(sources, tokenizer, concurrency, max_input, limit, domains=None):
    pools, coverage = {}, {}
    for domain in domains or DEEPSPEC_COUNTS:
        count = DEEPSPEC_COUNTS[domain]
        rows = list(sources[domain][0])
        if len(rows) < count:
            raise ValueError(f"{domain} contains only {len(rows)} of {count} official samples")
        if len(rows) > count:
            random.Random(DEEPSPEC_SEED).shuffle(rows)
        selected = rows[:count]
        if limit and len(selected) > limit:
            indices = sorted(random.Random(DEEPSPEC_SEED).sample(range(len(selected)), limit))
            selected = [selected[index] for index in indices]
        kept, skipped = [], []
        for row in selected:
            ids = prompt_tokens(tokenizer, row["prompt"])
            if not ids:
                raise ValueError(f"Selected DeepSpec prompt {row['id']} produced no tokens")
            if len(ids) > max_input:
                skipped.append({"id": row["id"], "input_tokens": len(ids)})
            else:
                kept.append({"id": row["id"], "domain": domain, "tokens": ids, "group": ""})
        if not kept:
            raise ValueError(f"No official {domain} prompts fit the {max_input}-token input budget")
        pools[domain] = kept
        coverage[domain] = {"official": count, "selected": len(selected),
                            "eligible": len(kept), "over_context": skipped}
    return {
        "stream": request_waves(pools, concurrency), "holdout": [],
        "sampling": {"profile": "official", "seed": DEEPSPEC_SEED, "limit": limit,
                     "max_input_tokens": max_input, "coverage": coverage},
    }


def arena_writing_workload(args, tokenizer, sources, max_input):
    name = "arena-hard-v2"
    source = args.data / ARENA_TAGGED_FILE
    if digest(source) != ARENA_TAGGED_SHA:
        raise ValueError("Arena question file differs from the pinned official release")
    previous = official_deepspec_workload(sources, tokenizer, 1, max_input, 64, [name])
    used = {tuple(wave[0]["tokens"]) for wave in previous["stream"]}
    pools = {"creative_writing": [], "hard_prompt": []}
    for row in json_rows(source):
        category = row["category"]
        if row["language"] != "English" or category not in pools:
            continue
        ids = prompt_tokens(tokenizer, row["prompt"])
        tokens = tuple(ids)
        if 0 < len(ids) <= max_input and tokens not in used:
            used.add(tokens)
            pools[category].append(dict(id=f"arena-tagged:{row['uid']}", domain=name, tokens=ids, group=category))
    for rows in pools.values():
        random.Random(args.seed).shuffle(rows)
    creative, hard = (pools[group] for group in ("creative_writing", "hard_prompt"))
    stream_count = args.official_limit - args.holdout
    if len(creative) < args.official_limit or len(hard) < stream_count // 2:
        raise ValueError("Too few distinct Arena prompts fit the input budget")
    holdout, stream = creative[:args.holdout], creative[args.holdout:args.official_limit]
    if args.arena_cohort == "mixed":
        for index in range(1, len(stream), 2):
            target = len(stream[index]["tokens"])
            match = min(range(len(hard)), key=lambda i: abs(len(hard[i]["tokens"]) - target))
            stream[index] = hard.pop(match)
    return dict(stream=[[row] for row in stream], holdout=[[row] for row in holdout],
                sampling=dict(profile="arena_tagged_english", seed=args.seed, cohort=args.arena_cohort,
                              source_sha256=ARENA_TAGGED_SHA, prior_prompts_excluded=len(previous["stream"]),
                              eligible_creative=len(creative), max_input_tokens=max_input))


def tokenize_workload(args, tokenizer):
    sources = public_sources(args.data, args.domain)
    max_input = args.max_input_tokens or args.context - args.max_tokens
    if getattr(args, "arena_cohort", None):
        return arena_writing_workload(args, tokenizer, sources, max_input)
    if args.domain == "dspark" and args.stream == "official":
        workload = official_deepspec_workload(sources, tokenizer, args.concurrency, max_input,
                                               args.official_limit, args.deepspec_datasets)
        if getattr(args, "deepspec_online", False):
            # With a single request per wave, split the sampled order after
            # de-duplicating exact tokenized prompts across the two partitions.
            unique = {}
            for wave in workload["stream"]:
                unique.setdefault(tuple(wave[0]["tokens"]), wave)
            waves = list(unique.values())
            if len(waves) <= args.holdout:
                raise ValueError("Too few distinct prompts fit the online context and holdout")
            workload["stream"], workload["holdout"] = waves[:-args.holdout], waves[-args.holdout:]
        return workload
    if args.business:
        business = [{**row, "id": f"business:{row.get('id', index)}", "prompt": prompt_text(row)}
                    for index, row in enumerate(json_rows(args.business))]
        if any(row.get("split") not in ("stream", "holdout") for row in business):
            raise ValueError("Business JSONL rows require split=stream or holdout")
        sources["business"] = tuple([row for row in business if row["split"] == split]
                                    for split in ("stream", "holdout"))
    wanted = tuple(sources) if args.domain in ("mixed", "dspark") else (args.domain,)
    excluded = {key(prompt_text(row)) for row in json_rows(args.exclude)} if args.exclude else set()
    # Exact normalized prompt de-duplication. Near duplicates and source-level
    # contamination require the training team's provenance or a separate audit.
    used_prompts, used_ids = set(excluded), set()
    pools = {}
    for split, count in (("holdout", args.holdout), ("stream", args.stream)):
        for domain in wanted:
            if not count:
                pools[split, domain] = []
                continue
            rows = sources[domain][split == "holdout"]
            ranked = sorted(rows, key=lambda row: hashlib.sha256(
                f"{args.seed}:{split}:{row['id']}".encode()).digest())
            kept = []
            for row in ranked:
                normalized = key(row["prompt"])
                if normalized in used_prompts or row["id"] in used_ids:
                    continue
                ids = prompt_tokens(tokenizer, row["prompt"])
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
    return {split: request_waves({domain: pools[split, domain] for domain in wanted}, args.concurrency)
            for split in ("stream", "holdout")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("domains", nargs="*", choices=tuple(DOMAIN_FILES) + ("mixed",))
    parser.add_argument("--arena-tagged", action="store_true")
    args = parser.parse_args()
    download(args.data, args.domains)
    for source in dict.fromkeys(name for domain in args.domains or ["mixed"] for name in data_files(domain)):
        print(source, digest(args.data / source))
    if args.arena_tagged:
        download_tagged_arena(args.data)
