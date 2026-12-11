"""Build a common tokenized fixture from the pinned DeepSpec evaluator inputs."""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

REVISION = "005e03b81cec38b7da6399833d609ee89a2587f2"
SEED = 980406
CONTEXT = 4096
OUTPUT = 2048
DATASETS = {
    "gsm8k": (500, "63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f"),
    "livecodebench": (500, "40ed536492f331ac27b3b68506072366ca1d3a304b92c31d822574e778c87318"),
    "mt-bench": (80, "df05defbcea350dff39f7d2996a7cba8a029e6e06069dfcdab11ceb998d743b0"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_source(cache, dataset, expected):
    path = cache / f"{dataset}.jsonl"
    previous = cache / f"deepspec-{dataset}.jsonl"
    if not path.exists() and previous.exists():
        path = previous
    if path.exists():
        data = path.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/deepseek-ai/DeepSpec/{REVISION}/eval_datasets/{dataset}.jsonl"
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
    if digest(data) != expected:
        raise ValueError(f"DeepSpec checksum failed for {path}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return [(index, json.loads(row)["turns"][0])
            for index, row in enumerate(data.decode().splitlines()) if row.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    generation = json.loads((args.model / "generation_config.json").read_bytes())
    eos = generation.get("eos_token_id", tokenizer.eos_token_id)
    stop_ids = [eos] if isinstance(eos, int) else eos
    if not stop_ids or tokenizer.eos_token_id not in stop_ids:
        raise ValueError("The PyPTO EOS set would differ from the DeepSpec generation_config EOS set")
    model_files = {name: digest((args.model / name).read_bytes())
                   for name in ("config.json", "generation_config.json", "model.safetensors.index.json")}
    rows = {}
    for dataset, (samples, expected) in DATASETS.items():
        source = read_source(args.data, dataset, expected)
        if len(source) < samples:
            raise ValueError(f"{dataset}: expected at least {samples} source rows")
        if len(source) > samples:
            random.Random(SEED).shuffle(source)
        rows[dataset] = []
        for index, prompt in source[:samples]:
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            if not ids:
                raise ValueError(f"{dataset}:{index}: tokenized prompt is empty")
            rows[dataset].append({"id": f"{dataset}:{index}", "tokens": ids})
        sizes = [len(row["tokens"]) for row in rows[dataset]]
        print(f"{dataset}: {len(sizes)} prompts, input {min(sizes)}–{max(sizes)} tokens", flush=True)
    required_context = max(len(row["tokens"]) for cohort in rows.values() for row in cohort) + OUTPUT
    if required_context > CONTEXT:
        raise ValueError(f"The full DeepSpec workload needs a service window of at least {required_context} tokens")
    print(f"All prompts fit: required window {required_context}, serving window {CONTEXT}", flush=True)
    write_json(args.output, dict(revision=REVISION, seed=SEED, context=CONTEXT, max_tokens=OUTPUT,
                                 source_sha256={key: value[1] for key, value in DATASETS.items()}, model_files=model_files, eos=stop_ids, rows=rows))


if __name__ == "__main__":
    main()
