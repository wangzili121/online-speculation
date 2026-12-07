"""Convert a full, unsharded Orthrus draft state dict into the serving TP2 format."""
import argparse
from collections import Counter
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re
import tempfile

import torch
from safetensors.torch import save_file

from serving.orthrus.checkpoint import BLOCK, FORMAT, POLICY, VOCABULARY, digest, load_manifest, tensor_schema
from serving.weight import EXPECTED_DIGESTS, FULL_HEAD_DIM, verify_model_identity

MANIFEST_KEYS = ("base_config_sha256", "base_index_sha256", "block_size", "mask_token_id", "hybrid_policy")
GOAL_PLUS_FORMAT = "goal-plus-orthrus-draft-deployment-v1"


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
    identity_fields = (*MANIFEST_KEYS, "config_sha256", "execution_dtype", "attn_output_gate",
                       "zero_centered_rms", "base_model", "base_model_id", "base_model_name_or_path",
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
    weight_hashes = payload.get("source", {}).get("weight_sha256") if isinstance(payload.get("source"), Mapping) else None
    if isinstance(weight_hashes, Mapping):
        pinned = json.loads(Path(__file__).with_name("modelscope-shards.json").read_text())["shards"]
        info["base_weight_shards"] = len(weight_hashes)
        info["base_weights_match_pinned_bf16"] = weight_hashes == {
            name: spec["sha256"] for name, spec in pinned.items()}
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


def validate_goal_plus_layout(config, base):
    fields = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
              "head_dim", "layer_types", "linear_num_key_heads", "linear_num_value_heads",
              "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim")
    differences = []
    for key in fields:
        draft_value, base_value = config.get(key), base[key]
        if key == "layer_types" and isinstance(draft_value, (list, tuple)):
            # Goal Plus serializes the dataclass tuple into .pt. JSON stores the same order as a list.
            draft_value = list(draft_value)
        if draft_value != base_value:
            differences.append(f"{key}: draft={draft_value!r}, base={base_value!r}")
    if differences:
        raise ValueError("Goal Plus draft architecture differs from the pinned model config: "
                         + "; ".join(differences))


def merge_goal_plus_parameter(layer, name, shards):
    """Reconstruct a full draft tensor from rank-ordered training shards."""
    tp = len(shards)
    expected = tensor_schema(layer, tp)[name]
    permitted = (torch.bfloat16, torch.float32) if name == "A_log" else (torch.bfloat16,)
    for value in shards:
        if (tuple(value.shape) != expected or value.dtype not in permitted
                or value.dtype != shards[0].dtype or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid Goal Plus parameter {layer}.{name}: expected finite {expected}")
    if name in {"q_norm.weight", "k_norm.weight", "norm.weight"}:
        if any(not torch.equal(shards[0], value) for value in shards[1:]):
            raise ValueError(f"Replicated Goal Plus parameter differs across ranks: {layer}.{name}")
        return shards[0].contiguous()
    if name in {"in_proj_qkv.weight", "conv1d.weight"}:
        # Gather each GDN section across all ranks before joining Q, K and V.
        sections = [value.split((2048 // tp, 2048 // tp, 6144 // tp)) for value in shards]
        return torch.cat([torch.cat(parts) for parts in zip(*sections, strict=True)])
    axis = 1 if name in {"o_proj.weight", "out_proj.weight"} else 0
    return torch.cat(shards, dim=axis).contiguous()


def load_goal_plus(payloads, *, model=None):
    """Validate rank identities and adapt Goal Plus' split Q/gate projections."""
    first = payloads[0]
    tp = first.get("tp_world_size")
    if type(tp) is not int or tp not in (1, 2, 4):
        raise ValueError("Goal Plus draft must have TP1, TP2, or TP4")
    ranks = [payload.get("tp_rank") for payload in payloads]
    if any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(range(tp)):
        raise ValueError(f"Need all {tp} Goal Plus shards at the same step; supplied ranks: {ranks}")
    required = dict(format=GOAL_PLUS_FORMAT, artifact_role="deployment",
                    cache_mode="shared_ar_history_kv", persistent_cache_owner="ar",
                    state_scope="draft_attention_only", frozen_target=True)
    identity = ("step", "config", "source", "tp_world_size", "training_parameterization")
    for payload in payloads:
        if (any(payload.get(key) != value for key, value in required.items())
                or any(payload.get(key) != first.get(key) for key in identity)
                or not isinstance(payload.get("state"), Mapping)):
            raise ValueError("Goal Plus ranks differ in step, base, config, or draft format")
    if type(first.get("step")) is not int:
        raise ValueError("Goal Plus deployment must record a training step")
    config, source = first["config"], first["source"]
    if not isinstance(config, Mapping) or not isinstance(source, Mapping):
        raise ValueError("Goal Plus draft requires model configuration and source hashes")
    pinned = json.loads(Path(__file__).with_name("modelscope-shards.json").read_text())["shards"]
    tokenizer_hashes = source.get("tokenizer_sha256")
    if (source.get("config_sha256") != EXPECTED_DIGESTS["config.json"]
            or source.get("weight_sha256") != {name: spec["sha256"] for name, spec in pinned.items()}
            or not isinstance(tokenizer_hashes, Mapping)
            or tokenizer_hashes.get("tokenizer.json") != EXPECTED_DIGESTS["tokenizer.json"]):
        raise ValueError("Goal Plus training base hashes differ from the pinned BF16 Qwen3.8 model")
    if (config.get("head_dim") != FULL_HEAD_DIM or config.get("attn_output_gate") is not True
            or config.get("zero_centered_rms") is not True or config.get("attention_bias") is not False):
        raise ValueError("Goal Plus draft architecture differs from the PyPTO gated-attention layout")
    mask = config.get("mask_token_id")
    if config.get("block_size") != BLOCK or type(mask) is not int or not 0 <= mask < VOCABULARY:
        raise ValueError("Goal Plus draft requires K32 and a valid mask token ID")
    if model is not None:
        base = json.loads((model / "config.json").read_text())["text_config"]
        validate_goal_plus_layout(config, base)

    states = [payload["state"] for _, payload in sorted(zip(ranks, payloads))]
    aliases = {"q_proj.weight": "q.weight", "k_proj.weight": "k.weight",
               "v_proj.weight": "v.weight", "o_proj.weight": "o.weight"}
    expected = {}
    for layer in range(64):
        head = f"layers.{layer}.attention.draft."
        for name, shape in tensor_schema(layer, tp).items():
            if name == "q_proj.weight":
                shape = (shape[0] // 2, shape[1])
                expected[head + "gate.weight"] = shape
            expected[head + aliases.get(name, name)] = shape
    for rank, state in enumerate(states):
        if set(state) != set(expected):
            raise ValueError(f"Goal Plus rank {rank} does not contain the complete draft tensor schema")
        for name, shape in expected.items():
            value = state[name]
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                raise ValueError(f"Goal Plus rank {rank}: expected {name} with shape {shape}")
            if value.dtype != torch.bfloat16 and not (name.endswith(".A_log") and value.dtype == torch.float32):
                raise ValueError(f"Goal Plus rank {rank}: unexpected dtype {value.dtype} for {name}")

    def read(layer, name):
        head = f"layers.{layer}.attention.draft."
        values = [state[head + aliases.get(name, name)] for state in states]
        if name == "q_proj.weight":
            values = [interleave_q_gate(q, state[head + "gate.weight"], FULL_HEAD_DIM)
                      for q, state in zip(values, states, strict=True)]
        return merge_goal_plus_parameter(layer, name, values)

    supplied = dict(base_config_sha256=source["config_sha256"],
                    base_index_sha256=EXPECTED_DIGESTS["model.safetensors.index.json"],
                    block_size=config["block_size"], mask_token_id=mask,
                    hybrid_policy=POLICY)
    return supplied, read


def interleave_q_gate(q, gate, head_dim):
    if q.dtype != gate.dtype:
        raise ValueError("Q and output gate must have the same dtype")
    width = q.shape[-1]
    return torch.stack((q.reshape(-1, head_dim, width), gate.reshape(-1, head_dim, width)),
                       dim=1).reshape(-1, width)


def checkpoint_paths(checkpoint):
    paths = sorted(checkpoint.glob("*.pt")) if checkpoint.is_dir() else [checkpoint]
    if not paths or len(paths) > 4:
        raise ValueError("Expected a .pt file or a directory with the complete Goal Plus rank bundle")
    return paths


def check_goal_plus(checkpoint, model=None):
    paths = checkpoint_paths(checkpoint)
    payloads = [read_checkpoint(path) for path in paths]
    if payloads[0].get("format") != GOAL_PLUS_FORMAT:
        raise ValueError("check-head expects a complete Goal Plus deployment checkpoint")
    contract, _ = load_goal_plus(payloads, model=model)
    first = payloads[0]
    return dict(status="passed", step=first["step"], tp=first["tp_world_size"],
                ranks={path.name: payload["tp_rank"] for path, payload in zip(paths, payloads, strict=True)},
                tensors_per_rank=len(first["state"]), block_size=contract["block_size"],
                mask_token_id=contract["mask_token_id"], base_weights_match_pinned_bf16=True,
                training_execution_dtype=first["source"].get("execution_dtype"))


def convert(checkpoint, metadata, model, destination):
    paths = checkpoint_paths(checkpoint)
    payloads = [read_checkpoint(path) for path in paths]
    payload = payloads[0]
    goal_plus = payload.get("format") == GOAL_PLUS_FORMAT
    if goal_plus and payload.get("tp_world_size") != len(payloads):
        raise ValueError(f"Goal Plus checkpoint is TP{payload.get('tp_world_size')}; supply the complete rank bundle")
    if not goal_plus and checkpoint.is_dir():
        raise ValueError("A directory input requires Goal Plus deployment checkpoints")
    verify_model_identity(model)
    if goal_plus:
        supplied, read = load_goal_plus(payloads, model=model)
        if metadata:
            override = json.loads(metadata.read_text())
            if any(supplied[key] != override.get(key) for key in MANIFEST_KEYS):
                raise ValueError("HEAD_META disagrees with the Goal Plus training metadata")
    else:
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
    if not goal_plus:
        tensors = collect(state_dict(payload))

        def read(layer, name):
            return tensors[layer, name]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".head-") as raw:
        directory = Path(raw)
        files = {}
        for rank in range(2):
            weights = {f"layers.{layer}.attention.draft.{name}": shard(layer, name, read(layer, name), rank)
                       for layer in range(64) for name in tensor_schema(layer)}
            file = f"rank{rank}.safetensors"
            save_file(weights, str(directory / file))
            del weights
            files[file] = digest(directory / file)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        inputs = {path.name: digest(path) for path in paths}
        checkpoint_hash = (hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
                           if checkpoint.is_dir() else inputs[checkpoint.name])
        provenance = dict(checkpoint_sha256=checkpoint_hash, metadata_sha256=digest(metadata) if metadata else None,
                          rank_sha256=files)
        if goal_plus:
            provenance.update(input_rank_sha256=inputs, training_step=payload["step"],
                              input_tp=payload["tp_world_size"], training_source=payload["source"])
        (directory / "conversion.json").write_text(json.dumps(provenance, indent=2) + "\n")
        load_manifest(directory, model)
        directory.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(inspect_checkpoint(args.checkpoint), indent=2))
        return
    if args.check:
        print(json.dumps(check_goal_plus(args.checkpoint, args.model), indent=2))
        return
    if any(value is None for value in (args.model, args.output)):
        parser.error("conversion requires --model and --output")
    convert(args.checkpoint, args.metadata, args.model, args.output)


if __name__ == "__main__":
    main()
