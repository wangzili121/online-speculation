"""Freeze an explicitly sampled, natural-EOS long-context workload."""

import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path

from prepare import SEED, digest, write_json

CONTEXT = 262144
PLACEHOLDER = "FULL BENCHMARK DATA SHOULD BE FETCHED"
SWE_BUCKETS = ("32K", "64K", "128K", "256K")


def sources(root):
    for line in (Path(__file__).parent / "long-sources.tsv").read_text().splitlines():
        repo, revision, name, size, sha = line.split("\t")
        path = root / repo / revision / name
        if path.stat().st_size != int(size) or digest(path.read_bytes()) != sha:
            raise ValueError(f"Pinned source differs from manifest: {path}")
        yield repo, revision, name, sha, path


def speed_rows(path):
    import pyarrow.parquet as parquet

    for batch in parquet.ParquetFile(path).iter_batches(columns=["category", "question_id", "turns"]):
        for row in batch.to_pylist():
            bucket = f"{path.parent.name}-{row['category']}"
            turns = row["turns"]
            prompt = turns[0] if len(turns) == 1 else None
            if prompt and PLACEHOLDER in prompt:
                prompt = None
            yield bucket, row["question_id"], prompt


def swe_rows(path):
    import pyarrow as arrow

    with zipfile.ZipFile(path) as archive:
        for bucket in SWE_BUCKETS:
            member = f"LongSWE_Bench/{bucket}/test/data-00000-of-00001.arrow"
            with archive.open(member) as stream, arrow.ipc.open_stream(stream) as reader:
                for batch in reader:
                    for ident, prompt in zip(batch["instance_id"].to_pylist(), batch["text"].to_pylist()):
                        yield f"longswe-{bucket.lower()}", ident, prompt


def freeze(model, root, dest, limit, tokenizer, eos):
    files = ("config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer.json")
    model_files = {name: digest((model / name).read_bytes()) for name in files}
    for suite, cap in (("speed", 2048), ("longswe", 4096)):
        candidates = defaultdict(list)
        revisions, hashes = set(), {}
        for repo, rev, name, sha, path in sources(root):
            if (suite == "speed") != (repo == "nvidia/SPEED-Bench"):
                continue
            revisions.add(rev)
            hashes[name] = sha
            read = speed_rows if suite == "speed" else swe_rows
            for bucket, ident, prompt in read(path):
                candidates[bucket].append((ident, prompt))
        if len(revisions) != 1 or not candidates:
            raise ValueError(f"Missing pinned {suite} sources")
        rows, sampling = {}, {}
        for bucket, source in sorted(candidates.items()):
            available = sorted((i, prompt) for i, prompt in source if prompt)
            random.Random(SEED).shuffle(available)
            selected, rejected, seen = [], 0, set()
            for ident, prompt in available:
                if ident in seen:
                    continue
                seen.add(ident)
                chat = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer(chat, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
                if not ids or len(ids) + cap > CONTEXT:
                    rejected += 1
                    continue
                selected.append({"id": f"{bucket}:{ident}", "tokens": ids})
                if len(selected) == limit:
                    break
            sampling[bucket] = dict(source=len(source), available=len(available), chosen=len(selected),
                                    over_window_examined=rejected)
            if selected:
                rows[bucket] = selected
                sizes = [len(x["tokens"]) for x in selected]
                sampling[bucket].update(input_min=min(sizes), input_max=max(sizes))
            print(suite, bucket, sampling[bucket], flush=True)
        if not rows:
            raise ValueError(f"No prompts fit for {suite}")
        path = dest / f"{suite}.json"
        fixture = dict(suite=suite, revision=revisions.pop(), seed=SEED, source_sha256=hashes,
                       context=CONTEXT, max_tokens=cap, model_files=model_files, eos=eos,
                       rows=rows, limit=limit, sampling=sampling)
        if path.exists():
            if json.loads(path.read_bytes()) != fixture:
                raise ValueError(f"Frozen fixture differs: {path}. Choose another output directory.")
        else:
            write_json(path, fixture)
