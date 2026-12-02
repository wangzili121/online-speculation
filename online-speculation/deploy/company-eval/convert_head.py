"""Convert a full, unsharded Orthrus draft state dict into the serving TP2 format."""
import argparse
from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
import re
import tempfile

import torch
from safetensors.torch import save_file

from serving.orthrus.checkpoint import BLOCK, FORMAT, POLICY, VOCABULARY, digest, load_manifest, tensor_schema
from serving.weight import verify_model_identity

MANIFEST_KEYS = ("base_config_sha256", "base_index_sha256", "block_size", "mask_token_id", "hybrid_policy")


def read_checkpoint(path):
    options = dict(map_location="cpu", weights_only=True)
    try:
        payload = torch.load(path, mmap=True, **options)
    except RuntimeError as exc:
        if "mmap can only be used with" not in str(exc):
            raise
        payload = torch.load(path, **options)
    if not isinstance(payload, Mapping):
        raise ValueError("Expected a weights-only mapping")
    return payload


def state_dict(payload):
    for key in ("draft_state_dict", "draft_attention_state_dict", "draft", "head", "state_dict",
                "model_state_dict", "model", "state"):
        if isinstance(payload.get(key), Mapping):
            return payload[key]
    return payload


def embedded_contract(payload):
    for candidate in (payload.get("manifest"), payload.get("metadata"), payload.get("meta"), payload):
        if isinstance(candidate, Mapping) and all(key in candidate for key in MANIFEST_KEYS):
            return {key: candidate[key] for key in MANIFEST_KEYS}
    return None


def inspect_checkpoint(checkpoint):
    payload = read_checkpoint(checkpoint)
    tensors = []
    groups = Counter()
    dtypes = Counter()
    visited = set()

    def walk(value, path=()):
        if isinstance(value, torch.Tensor):
            dtype = str(value.dtype)
            name = "".join(f"[{key!r}]" for key in path)
            tensors.append((name, list(value.shape), dtype))
            groups[str(path[0]) if len(path) > 1 else "(root)"] += 1
            dtypes[dtype] += 1
        elif isinstance(value, (Mapping, tuple, list)) and id(value) not in visited:
            visited.add(id(value))
            children = value.items() if isinstance(value, Mapping) else enumerate(value)
            for key, child in children:
                walk(child, (*path, key))

    walk(payload)
    trainer_fields = ("format", "artifact_role", "step", "cache_mode", "persistent_cache_owner",
                      "state_scope", "training_parameterization", "frozen_target", "tp_rank", "tp_world_size")
    identity_fields = (*MANIFEST_KEYS, "base_model", "base_model_id", "base_model_name_or_path",
                       "model_name_or_path", "model_path", "target_model", "target_model_path",
                       "base_revision", "base_model_revision", "model_revision", "revision",
                       "base_dtype", "target_dtype", "dtype", "quantization", "quant_method",
                       "quant_mode", "target_quantization", "gdn_policy", "block_width", "mask_id")
    info = {key: payload[key] for key in trainer_fields if type(payload.get(key)) in (str, int, bool)}
    for section in ("config", "source"):
        values = payload.get(section)
        if isinstance(values, Mapping):
            info[f"{section}_keys"] = [str(key) for key in values]
            info[section] = {key: values[key] for key in identity_fields
                             if type(values.get(key)) in (str, int, bool)}
    tp = payload.get("tp_world_size", 1)
    params = state_dict(payload)
    if type(tp) is int and tp in (1, 2, 4, 8) and any(
            isinstance(name, str) and name.startswith("layers.0.attention.draft.") for name in params):
        expected = {f"layers.{layer}.attention.draft.{name}": shape
                    for layer in range(64) for name, shape in tensor_schema(layer, tp).items()}
        actual = {name: value for name, value in params.items() if isinstance(value, torch.Tensor)}
        info["native_schema"] = dict(tp=tp, expected_tensors=len(expected),
                                     missing=sorted(expected.keys() - actual.keys()),
                                     extra=sorted(str(key) for key in actual.keys() - expected.keys()),
                                     shape_mismatches=[(name, list(actual[name].shape), list(expected[name]))
                                                       for name in sorted(expected.keys() & actual.keys())
                                                       if tuple(actual[name].shape) != expected[name]])
    return dict(checkpoint_size_bytes=checkpoint.stat().st_size,
                embedded_contract=embedded_contract(payload), num_tensors=len(tensors),
                dtype_counts=dict(dtypes), tensor_groups=dict(groups),
                checkpoint_info=info,
                top_level_keys={str(key): type(payload[key]).__name__
                                for key in list(payload)[:32]}, tensors=tensors)


def collect(state):
    tensors = {}
    for raw, tensor in state.items():
        if not isinstance(raw, str) or not isinstance(tensor, torch.Tensor):
            continue
        match = re.search(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.(?:attention\.)?(?:draft|draft_attn|draft_attention|draft_mixer)\.(.+)$", raw)
        if not match:
            match = re.fullmatch(r"(?:draft_attentions|draft_layers)\.(\d+)\.(.+)", raw)
        if not match:
            continue
        layer, name = int(match[1]), match[2]
        if name not in tensor_schema(layer) or not 0 <= layer < 64:
            raise ValueError(f"Unexpected draft tensor {raw}")
        if (layer, name) in tensors:
            raise ValueError(f"Duplicate draft tensor for layer {layer}, {name}")
        tensors[layer, name] = tensor
    expected = {(layer, name): shape for layer in range(64)
                for name, shape in tensor_schema(layer).items()}
    missing = expected.keys() - tensors.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} full-head tensors (first: {sorted(missing)[:4]}). "
                         "Check --inspect and get a canonical unsharded state dict from the trainer.")
    for key, shape in expected.items():
        tensor = tensors[key]
        if tuple(tensor.shape) != shape or tensor.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            raise ValueError(f"Incompatible unsharded tensor {key}: {tuple(tensor.shape)} {tensor.dtype}")
        for part in tensor.split(256):
            if not torch.isfinite(part).all():
                raise ValueError(f"Non-finite checkpoint values in {key}")
    return tensors


def shard(layer, name, weight, rank):
    if name in {"q_norm.weight", "k_norm.weight", "norm.weight"}:
        value = weight
    elif layer % 4 != 3 and name in {"in_proj_qkv.weight", "conv1d.weight"}:
        # GDN has packed Q, K and V at different widths. Split each independently.
        value = torch.cat([part.chunk(2, dim=0)[rank] for part in weight.split((2048, 2048, 6144))])
    else:
        axis = 1 if name in {"o_proj.weight", "out_proj.weight"} else 0
        value = weight.chunk(2, dim=axis)[rank]
    # Serving loads FP32 decay and BF16 projection/norm banks.
    dtype = torch.float32 if name == "A_log" else torch.bfloat16
    return value.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)


def convert(checkpoint, metadata, model, destination):
    payload = read_checkpoint(checkpoint)
    state = state_dict(payload)
    tp = payload.get("tp_world_size")
    decay = state.get("layers.0.attention.draft.A_log")
    if type(tp) is int and tp in (2, 4, 8) and isinstance(decay, torch.Tensor) and decay.shape == (48 // tp,):
        raise ValueError(f"Checkpoint is a single TP{tp} draft shard (rank {payload.get('tp_rank')}). "
                         "Request a merged unsharded draft checkpoint or the complete rank bundle.")
    verify_model_identity(model)
    supplied = json.loads(metadata.read_text()) if metadata else embedded_contract(payload)
    if supplied is None:
        raise ValueError("No base/mask/hybrid contract in the checkpoint. Set HEAD_META to the trainer's JSON metadata.")
    manifest = {key: supplied.get(key) for key in MANIFEST_KEYS}
    if (manifest["base_config_sha256"] != digest(model / "config.json")
            or manifest["base_index_sha256"] != digest(model / "model.safetensors.index.json")
            or manifest["block_size"] != BLOCK or manifest["hybrid_policy"] != POLICY
            or type(manifest["mask_token_id"]) is not int or not 0 <= manifest["mask_token_id"] < VOCABULARY):
        raise ValueError("Trainer metadata must match the pinned base, mask, K32 and GDN policy")
    manifest.update(format=FORMAT, tp_size=2)
    if destination.exists():
        raise FileExistsError(destination)
    tensors = collect(state)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".head-") as raw:
        directory = Path(raw)
        files = {}
        for rank in range(2):
            weights = {f"layers.{layer}.attention.draft.{name}": shard(layer, name, weight, rank)
                       for (layer, name), weight in tensors.items()}
            file = f"rank{rank}.safetensors"
            save_file(weights, str(directory / file))
            del weights
            files[file] = digest(directory / file)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (directory / "conversion.json").write_text(json.dumps(
            dict(checkpoint_sha256=digest(checkpoint), metadata_sha256=digest(metadata) if metadata else None,
                 rank_sha256=files),
            indent=2) + "\n")
        load_manifest(directory, model)
        directory.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(inspect_checkpoint(args.checkpoint), indent=2))
        return
    if any(value is None for value in (args.model, args.output)):
        parser.error("conversion requires --model and --output")
    convert(args.checkpoint, args.metadata, args.model, args.output)


if __name__ == "__main__":
    main()
