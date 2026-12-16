"""Build a common tokenized fixture from the pinned DeepSpec evaluator inputs."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

REVISION = "005e03b81cec38b7da6399833d609ee89a2587f2"
SEED = 980406
CONTEXT = 4096
OUTPUT = 2048
DATASETS = {
    "gsm8k": (500, "63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f"),
    "math500": (500, "4f530d9d3126dca41c12a96e78ec0dd460b7202052ba86101c4da159cea33aac"),
    "aime25": (30, "b8835996839caa1d982c5bb9ecaeca636424f0b8ed9f33a40b084feb1c1766d0"),
    "humaneval": (164, "7aaed6a3987007ecee4851ee4572fde214aa2a36ae83fa21be9c5f443aa71675"),
    "mbpp": (256, "019b981f7122e39ce58866cf93f4206511c72532cb537bbaf298753a0f128ba7"),
    "livecodebench": (500, "40ed536492f331ac27b3b68506072366ca1d3a304b92c31d822574e778c87318"),
    "mt-bench": (80, "df05defbcea350dff39f7d2996a7cba8a029e6e06069dfcdab11ceb998d743b0"),
    "alpaca": (500, "c1f1623ac08e4c4f024604bb2689a024963eb7eb9dbbc29e57dda5a11d87e07b"),
    "arena-hard-v2": (500, "e5fcce94ffb1a2ef2082b5c63ac36608f2b7faf00da13ecb94ce2adc649b7b91"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def plan_stage_dirs(root, stage):
    status = root / "status.tsv"
    candidates = [root / stage]
    if status.is_file():
        for line in status.read_text().splitlines():
            fields = line.split("\t")
            if len(fields) == 3 and fields[0] == stage:
                path = Path(fields[2]).resolve()
                if path.parent == root:
                    candidates.append(path)
    return list(dict.fromkeys(reversed(candidates)))


def source_path(cache, dataset):
    canonical = cache / f"deepspec-{dataset}.jsonl"
    alternate = cache / f"{dataset}.jsonl"
    return alternate if not canonical.is_file() and alternate.is_file() else canonical


def verified_source(cache, dataset, expected):
    path = source_path(cache, dataset)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run prepare.py --sources-only on the host first.")
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"DeepSpec checksum failed for {path}")
    return data


def prepare_sources(cache, names=DATASETS):
    if any(not source_path(cache, dataset).is_file() for dataset in names):
        # Use the same pinned archive and host HTTPS path as company-eval.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from prepare_data import download_deepspec

        cache.mkdir(parents=True, exist_ok=True)
        download_deepspec(cache)
    for dataset in names:
        verified_source(cache, dataset, DATASETS[dataset][1])
    print(f"Verified {len(names)} DeepSpec datasets in {cache}", flush=True)


def read_source(cache, dataset, expected):
    data = verified_source(cache, dataset, expected)
    return [(index, json.loads(row)["turns"][0])
            for index, row in enumerate(data.decode().split("\n")) if row.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long", action="store_true", help="Freeze both long suites to a directory")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sources-only", action="store_true", help="Prepare and verify the dataset cache on the host")
    parser.add_argument("--limit", type=int, default=64, help="Eligible official prompts per dataset; zero uses all")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    args = parser.parse_args()
    names = args.datasets or DATASETS
    if args.sources_only:
        prepare_sources(args.data, names)
        return
    if args.model is None or args.output is None:
        parser.error("--model and --output are required for fixture generation")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    generation = json.loads((args.model / "generation_config.json").read_bytes())
    eos = generation.get("eos_token_id", tokenizer.eos_token_id)
    stop_ids = [eos] if isinstance(eos, int) else eos
    if not stop_ids or tokenizer.eos_token_id not in stop_ids:
        raise ValueError("The PyPTO EOS set would differ from the DeepSpec generation_config EOS set")
    if args.long:
        from long_fixture import freeze

        if args.limit <= 0 or args.datasets:
            parser.error("Long fixture generation requires a positive per-bucket limit")
        freeze(args.model, args.data, args.output, args.limit, tokenizer, stop_ids)
        return
    model_files = {name: digest((args.model / name).read_bytes())
                   for name in ("config.json", "generation_config.json", "model.safetensors.index.json")}
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    rows, excluded = {}, {}
    for dataset in names:
        samples, expected = DATASETS[dataset]
        source = read_source(args.data, dataset, expected)
        if len(source) < samples:
            raise ValueError(f"{dataset}: expected at least {samples} source rows")
        if len(source) > samples:
            random.Random(SEED).shuffle(source)
        rows[dataset], excluded[dataset] = [], []
        for index, prompt in source[:samples]:
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            if not ids:
                raise ValueError(f"{dataset}:{index}: tokenized prompt is empty")
            if len(ids) + OUTPUT > CONTEXT:
                excluded[dataset].append(f"{dataset}:{index}")
                continue
            rows[dataset].append({"id": f"{dataset}:{index}", "tokens": ids})
        if args.limit:
            rows[dataset] = rows[dataset][:args.limit]
        sizes = [len(row["tokens"]) for row in rows[dataset]]
        print(f"{dataset}: {len(sizes)} prompts, input {min(sizes)}–{max(sizes)} tokens; {len(excluded[dataset])} over the context budget", flush=True)
    required_context = max(len(row["tokens"]) for cohort in rows.values() for row in cohort) + OUTPUT
    if required_context > CONTEXT:
        raise ValueError(f"The full DeepSpec workload needs a service window of at least {required_context} tokens")
    print(f"All prompts fit: required window {required_context}, serving window {CONTEXT}", flush=True)
    if args.datasets:
        model_files["tokenizer.json"] = digest((args.model / "tokenizer.json").read_bytes())
    write_json(args.output, dict(revision=REVISION, seed=SEED, context=CONTEXT, max_tokens=OUTPUT,
                                 source_sha256={key: DATASETS[key][1] for key in names}, model_files=model_files, eos=stop_ids, rows=rows, excluded=excluded, limit=args.limit))


if __name__ == "__main__":
    main()
