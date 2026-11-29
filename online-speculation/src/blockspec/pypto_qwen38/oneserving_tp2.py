"""Read-only Orthrus draft and bounded target verification for OneServing TP2."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

from safetensors import safe_open
import torch
from torch.nn.functional import pad

from serving.kv_cache import KVCache
from serving.runtime import BLOCK_SIZE, HIDDEN, SLOTS, TensorParallelRunner, TP_VOCAB, shared
from serving.weight import TP_BANK_SPECS, TextWeights

from ..sampling import SamplingConfig, draw, probabilities, residual
from .head import HeadSource, POLICY, tensor_schema
from .oneserving_tp2_programs import GROUP_LAYERS, make_draft_program
from .lazy_proposals import LazyProposals
from .oneserving_resources import bounded_ring_policy
from .paged_attention_programs import CONTEXTS, capacity_for


BLOCK = 32
VERIFY_ROWS = 4
LAYERS = (60, 61, 62, 63)
DECAY_BANK = next(index for index, (name, _, _) in enumerate(TP_BANK_SPECS) if name == "delta_a_log")
SHAPES = (
    ((3 * 5120, 5120), torch.bfloat16), ((3 * 3072, 5120), torch.bfloat16),
    ((3 * 5120, 3072), torch.bfloat16), ((3 * 128, 5120), torch.bfloat16),
    ((3 * 128, 5120), torch.bfloat16), ((3 * 4, 5120), torch.bfloat16),
    ((3, 32), torch.float32), ((3, 32), torch.bfloat16), ((3, 128), torch.bfloat16),
    ((6144, 5120), torch.bfloat16), ((512, 5120), torch.bfloat16),
    ((512, 5120), torch.bfloat16), ((1, 256), torch.float32),
    ((1, 256), torch.float32), ((5120, 3072), torch.bfloat16),
)


def draft_inputs(batch_size, context=512):
    if type(context) is not int or context not in CONTEXTS:
        raise ValueError("draft context must be 512 or 1024")
    rows = BLOCK * batch_size
    return (
        ("ids", (rows,), torch.int32), ("rows", (rows,), torch.int32),
        ("cos", (rows, 64), torch.bfloat16), ("sin", (rows, 64), torch.bfloat16),
        ("table", (batch_size, context // BLOCK_SIZE), torch.int32),
        ("bias", (batch_size, context), torch.float32),
        ("valid", (rows,), torch.int32),
    )


def digest(path):
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(8 << 20), b""):
            sha256.update(part)
    return sha256.hexdigest()


def checkpoint_manifest(directory, model_root):
    manifest = json.loads((directory / "manifest.json").read_text())
    head = manifest["source_head_contract"]
    if (manifest["tp"] != 2 or manifest["block_size"] != BLOCK
            or manifest["layers"] != list(LAYERS) or head["hybrid_policy"] != POLICY
            or head["base_config_sha256"] != digest(model_root / "config.json")
            or head["base_index_sha256"] != digest(model_root / "model.safetensors.index.json")
            or not 0 <= head["mask_token_id"] < 2 * TP_VOCAB):
        raise ValueError("Orthrus TP2 suffix must match the base model and K32 hybrid policy")
    schema = {f"layers.{layer}.attention.draft.{name}": (name, shape)
              for layer in LAYERS for name, shape in tensor_schema(layer, 2).items()}
    for rank, shard in enumerate(manifest["rank_files"]):
        expected = f"rank{rank}.safetensors"
        if shard["name"] != expected or digest(directory / expected) != shard["sha256"]:
            raise ValueError(f"checksum mismatch in {expected}")
        with safe_open(directory / expected, framework="pt", device="cpu") as weights:
            if set(weights.keys()) != schema.keys():
                raise ValueError(f"tensor schema mismatch in {expected}")
            for key, (name, shape) in schema.items():
                tensor = weights.get_slice(key)
                dtype = "F32" if name == "A_log" else "BF16"
                if tuple(tensor.get_shape()) != shape or tensor.get_dtype() != dtype:
                    raise ValueError(f"invalid {key} in {expected}")
    if len(manifest["rank_files"]) != 2:
        raise ValueError("expected two Orthrus weight shards")
    return manifest


def rank_weights(path, linear_layers=LAYERS[:3], full_layers=LAYERS[-1:]):
    """Match the packed worker's local projection layout and constant padding."""
    with safe_open(path, framework="pt", device="cpu") as weights:
        def read(layer, name):
            return weights.get_tensor(f"layers.{layer}.attention.draft.{name}")

        def stack(name, convert=None, *, layers=linear_layers):
            values = [read(layer, name) for layer in layers]
            return torch.cat([convert(value) for value in values] if convert else values)

        def projection(value):
            return pad(value, (0, 0, 0, 128 - value.shape[0]))

        def constant(value):
            return pad(value.reshape(1, -1), (0, 8))

        def gamma(value):
            return (1 + value.float()).reshape(1, -1)

        yield stack("in_proj_qkv.weight")
        yield stack("in_proj_z.weight")
        yield stack("out_proj.weight")
        yield stack("in_proj_a.weight", projection)
        yield stack("in_proj_b.weight", projection)
        yield stack("conv1d.weight", lambda value: value.squeeze(1).T.contiguous())
        yield stack("A_log", lambda value: constant(value.float()))
        yield stack("dt_bias", constant)
        yield stack("norm.weight", lambda value: value.reshape(1, -1))
        yield stack("q_proj.weight", layers=full_layers)
        yield stack("k_proj.weight", layers=full_layers)
        yield stack("v_proj.weight", layers=full_layers)
        yield stack("q_norm.weight", gamma, layers=full_layers)
        yield stack("k_norm.weight", gamma, layers=full_layers)
        yield stack("o_proj.weight", layers=full_layers)


def check_chunk(sequence, offset, selected):
    """Return outputs, committed inputs, accepted guesses and whether the round ended."""
    for index, token in enumerate(selected):
        next_index = offset + index + 1
        if next_index == len(sequence) or token != sequence[next_index]:
            return selected[:index + 1], index + 1, index, True
    return selected, len(selected), len(selected), False


def merge_draft_decisions(host, valid_rows, rows):
    """Decode the two ranks' packed greedy decisions in one CPU conversion."""
    if host.dtype != torch.float32 or tuple(host.shape) != (2, rows, 16):
        raise ValueError("Packed decision dtype/shape mismatch")
    if not bool(torch.isfinite(host).all()):
        raise ValueError("Packed decision contains nonfinite data")
    if not bool((host[:, :, 3:] == 0).all()):
        raise ValueError("Packed decision padding was not written zero")
    valid = set(valid_rows)
    if len(valid) != len(valid_rows) or any(type(row) is not int or not 0 <= row < rows for row in valid):
        raise ValueError("Invalid packed decision row ownership")

    left, right = host[:, :, :3].tolist()
    merged = {}
    for row, (first, second) in enumerate(zip(left, right, strict=True)):
        for rank, (token, score, status) in enumerate((first, second)):
            if not token.is_integer() or status not in (0.0, 1.0, 2.0):
                raise ValueError("Packed token/status must be exact integers")
            if row not in valid:
                if (token, score, status) != (-1.0, 0.0, 0.0):
                    raise RuntimeError("Inactive/stochastic decision row was not masked")
            else:
                if status != 1.0:
                    raise ValueError("Packed greedy producer reported invalid logits")
                if not rank * TP_VOCAB <= token < (rank + 1) * TP_VOCAB:
                    raise RuntimeError("Packed candidate outside actual TP vocabulary shard")
        if row in valid:
            # Every token in rank 0 has a smaller global ID than every token in rank 1.
            merged[row] = int(first[0] if first[1] >= second[1] else second[0])
    return merged


def check_sampled_chunk(sequence, offset, size, target, proposal, generator, *, stop_tokens=()):
    """Verify the reached portion of one target chunk with full-vocabulary sampling."""
    emitted = []
    for row in range(size):
        p = target(row)
        p = p / p.sum()
        candidate = offset + row
        if candidate + 1 == len(sequence):
            return emitted + [int(draw(p, generator))], row + 1, row, True
        token = sequence[candidate + 1]
        q = proposal[candidate]
        if torch.rand((), generator=generator) * q[token] < p[token]:
            emitted.append(token)
            if token in stop_tokens:
                return emitted, row + 1, row + 1, True
            continue
        replacement, mass = residual(p, q)
        if mass <= 0:
            raise RuntimeError("a rejected draft requires positive residual probability")
        return emitted + [int(draw(replacement, generator))], row + 1, row, True
    return emitted, size, size, False


def served_prefix(request, previous_count, emitted):
    """只提交并监督实际交付的前缀，包含首个 EOS，排除其后 token。"""
    remaining = request.max_tokens - len(request.generated) - previous_count
    if remaining < 1:
        raise ValueError("verification has no remaining output budget")
    served = emitted[:remaining]
    for index, token in enumerate(served):
        if token in getattr(request, "stop_token_ids", ()):
            return served[:index + 1], True
    return served, len(served) == remaining


class OrthrusTP2Runner(TensorParallelRunner):
    verify_chunk_size = VERIFY_ROWS
    _verify_host_active = False
    _verify_host_packet = None
    verify_prefix_snapshots = False
    orthrus_restore = None

    def __init__(self, config, head_directory, *, output_candidates=31, group_layers=GROUP_LAYERS,
                 attention_backend="paged", draft_batch_size=1, online=None, kv_pages=None, stochastic=False,
                 lazy_sampling=False, ring_heap_min_mib=256, verify_chunk_size=VERIFY_ROWS, on_cache_event=None,
                 draft_convolution="sequential", audit_convolution=False, draft_width=BLOCK,
                 gdn_valid_rows=False, compact_paired_rows=False, compact_single_rows=False, audit_row_layout=False,
                 verify_prefix_snapshots=False, verify_restore="native", full_head=False, pack_k8_pairs=False):
        if (config.speculative_tokens or config.prefix_cache or config.max_model_len not in CONTEXTS
                or config.long_prefill_token_threshold != VERIFY_ROWS
                or config.max_num_batched_tokens < config.max_num_seqs * VERIFY_ROWS):
            raise ValueError("Orthrus TP2 requires capped prefill, 512/1024 context, and native MTP/prefix cache off")
        if config.max_model_len != 512 and attention_backend != "paged":
            raise ValueError("extended context requires the paged Attention backend")
        if online is not None and getattr(online, "context", 512) != config.max_model_len:
            raise ValueError("serving and learner contexts must match")
        if type(draft_width) is not int or not 2 <= draft_width <= BLOCK:
            raise ValueError("draft width must be in [2, 32]")
        if not 1 <= output_candidates < draft_width:
            raise ValueError("candidate budget must fit within the draft width")
        if type(gdn_valid_rows) is not bool:
            raise ValueError("gdn_valid_rows must be a boolean")
        if (type(compact_paired_rows) is not bool or compact_paired_rows
                and (draft_batch_size != 2 or draft_width > 16)):
            raise ValueError("compact paired rows require batch two and a logical width <= 16")
        self.compact_paired_rows = compact_paired_rows
        if (type(pack_k8_pairs) is not bool or pack_k8_pairs and
                (not full_head or online is not None or not compact_paired_rows
                 or draft_width > 8 or attention_backend != "paged")):
            raise ValueError("packed K8 pairs require a frozen full head and paged Attention")
        self.pack_k8_pairs = pack_k8_pairs
        if (type(compact_single_rows) is not bool or compact_single_rows
                and (draft_width > 16 or attention_backend != "paged")):
            raise ValueError("compact single rows require paged Attention and a logical width <= 16")
        self.compact_single_rows = compact_single_rows
        if (type(audit_row_layout) is not bool or audit_row_layout
                and (not compact_paired_rows or audit_convolution)):
            raise ValueError("row-layout audit requires compact pairs and a separate convolution audit")
        self.audit_row_layout = audit_row_layout
        self.row_layout_audits = []
        self.draft_width, self.gdn_valid_rows = draft_width, gdn_valid_rows
        if online is not None and draft_width > getattr(online, "training_rows", BLOCK):
            raise ValueError("logical draft width exceeds the learner's physical row count")
        if type(verify_chunk_size) is not int or verify_chunk_size not in (1, 2, VERIFY_ROWS):
            raise ValueError("verification chunk must contain one, two or four rows")
        self.verify_chunk_size = verify_chunk_size
        if verify_prefix_snapshots:
            from serving import model
            if not getattr(model, "ORTHRUS_VERIFY_PREFIX_SNAPSHOTS", False):
                raise ValueError("prefix snapshots require the matching OneServing kernel patch")
        self.verify_prefix_snapshots = verify_prefix_snapshots
        if verify_restore not in ("native", "parallel"):
            raise ValueError("verify_restore must be native or parallel")
        self.verify_restore = verify_restore
        if draft_convolution not in ("sequential", "parallel64", "parallel128"):
            raise ValueError("unsupported draft convolution backend")
        if type(audit_convolution) is not bool or audit_convolution and draft_convolution == "sequential":
            raise ValueError("convolution audit requires a parallel candidate")
        self.draft_convolution, self.audit_convolution = draft_convolution, audit_convolution
        self.convolution_audits = []
        self.head_directory = Path(head_directory)
        self.full_head = full_head
        if full_head:
            if online is not None:
                raise ValueError("full-layer head loading requires frozen execution")
            source = HeadSource(config.model_root, self.head_directory)
            if source.tp != 2 or source.prepared_manifest is not None:
                raise ValueError("use the raw TP2 training export for a frozen full-layer head")
            self.head = dict(source_head_contract=dict(mask_token_id=source.mask_token_id),
                             rank_files=[dict(name=f"rank{rank}.safetensors",
                                              sha256=digest(self.head_directory / f"rank{rank}.safetensors"))
                                         for rank in range(2)])
        else:
            self.head = checkpoint_manifest(self.head_directory, config.model_root)
        self.output_candidates = output_candidates
        self.group_layers = group_layers
        self.attention_backend = attention_backend
        if draft_batch_size not in (1, 2):
            raise ValueError("draft batch must contain one or two requests")
        self.draft_batch_size = draft_batch_size
        if lazy_sampling and not stochastic:
            raise ValueError("lazy proposal sampling requires the stochastic path")
        self.online = online
        if getattr(online, "overlap_sampling", False) and not (stochastic and lazy_sampling):
            raise ValueError("sampling overlap requires lazy stochastic proposals")
        self.stochastic = stochastic
        self.lazy_sampling = lazy_sampling
        self.ring_heap_min_mib = ring_heap_min_mib
        if online is not None:
            online.bind_devices(config.devices)
        super().__init__(config, on_cache_event=on_cache_event)
        if kv_pages is not None:
            minimum = 1 + config.max_num_seqs * (self.table_blocks + 1)
            if type(kv_pages) is not int or kv_pages < minimum:
                raise ValueError(f"expected at least {minimum} KV pages for this capacity")
            self.pool_blocks = kv_pages
            self.cache = KVCache(self.cache.namespace, kv_pages, config.max_model_len,
                                 BLOCK_SIZE, on_event=on_cache_event)
        for size in range(1, self.draft_batch_size + 1):
            self._host_slabs.update({f"orthrus_{size}_{name}": shared((2, *shape), dtype)
                                     for name, shape, dtype in draft_inputs(size, config.max_model_len)})
            self._host_slabs[f"orthrus_{size}_decisions"] = shared((2, size * BLOCK, 16), torch.float32)
        self._verify_host_packet = shared((2 * VERIFY_ROWS * SLOTS * 16,), torch.float32)
        self._host_slabs["orthrus_verify_decisions"] = self._verify_host_packet
        self.spec_stats.update(rounds=0, verify_calls=0, restore_ns=0, draft_batches=0, draft_pair_batches=0,
                               verify_decisions_ns=0)
        if stochastic:
            vocab_host = (2, self.draft_batch_size * BLOCK, TP_VOCAB)
            self._host_slabs["orthrus_sample_logits"] = shared(vocab_host, torch.bfloat16)
            self.spec_stats.update(draft_sampling_ns=0, stochastic_verify_ns=0)
            self.spec_stats["proposed_budget"] = 0
        if self.online is not None:
            self.online.prepare_host_buffers(self)
            self.spec_stats.update(feedback_ns=0, update_ns=0, publish_ns=0, updates=0, publications=0,
                                   publish_read_ns=0, publish_pack_ns=0, publish_upload_ns=0, busy_updates=0)
            self.spec_stats["feedback_skips"] = 0
            self.spec_stats["sampling_update_wait_ns"] = 0

    def _resource_policy(self):
        return bounded_ring_policy(super()._resource_policy(), self.ring_heap_min_mib)

    def _worker_call(self, method, *args, **kwargs):
        if getattr(getattr(self, "online", None), "overlap_sampling", False):
            self.online.before_device()
        return super()._worker_call(method, *args, **kwargs)

    def compile_programs(self):
        entries = super().compile_programs()
        if self.verify_restore == "parallel":
            from .tp2_restore import restore_prefix_host

            def meta(shape, dtype):
                return torch.empty((2, *shape), dtype=dtype, device="meta")

            controls = meta((SLOTS,), torch.int32)
            states = [meta(shape, dtype) for shape, dtype in self.state_specs]
            self.orthrus_restore = restore_prefix_host.compile(
                controls, controls, states[4], states[5], states[0], states[1], 2, config=self.runconfig)
            entries.append(self.orthrus_restore)
        self.orthrus = self.compile_draft()
        entries.append(self.orthrus)
        if self.draft_batch_size == 2:
            self.orthrus_pair = self.compile_draft(2)
            entries.append(self.orthrus_pair)
        if self.audit_convolution:
            self.reference_orthrus = self.compile_draft(convolution="sequential")
            entries.append(self.reference_orthrus)
            if self.draft_batch_size == 2:
                self.reference_orthrus_pair = self.compile_draft(2, convolution="sequential")
                entries.append(self.reference_orthrus_pair)
        if self.audit_row_layout:
            reference_rows = 16 if self.pack_k8_pairs else BLOCK
            self.reference_orthrus_pair = self.compile_draft(2, physical_block_rows=reference_rows)
            entries.append(self.reference_orthrus_pair)
        if self.online is not None:
            if self.online.gather_feedback:
                entries.append(self.online.compile_history(self))
            if self.online.colocated:
                entries.extend(self.online.compile_colocated(self))
        return entries

    def _target_decode_row_limit(self):
        # Keep native MTP disabled while authorizing short Orthrus verification calls.
        return VERIFY_ROWS if self.output_candidates else 1

    def _verify_packet_view(self, batch):
        rows = max(16, VERIFY_ROWS * batch)
        return self._verify_host_packet[:2 * rows * 16].view(2, rows, 16)

    def _scratch(self, kind, batch, rows):
        host, output = super()._scratch(kind, batch, rows)
        if kind == "target" and self._verify_host_active:
            # Keep the native resident tensors and their lifetime in the scratch bank.
            output = (*output[:2], self._verify_packet_view(batch))
        return host, output

    def _verify_target(self, slots, chunks, *, can_reject, stochastic):
        direct = self._verify_host_packet is not None and can_reject and not stochastic
        snapshot_mode = int(can_reject)
        if can_reject and self.verify_prefix_snapshots and all(s.phase == "decode" for s in slots):
            snapshot_mode = 2
        started = time.monotonic_ns()
        self._verify_host_active = direct
        try:
            batch, _ = self._execute("target", slots, chunks, [s.position for s in slots],
                                     snapshot_mode=snapshot_mode)
        finally:
            self._verify_host_active = False
        self.spec_stats["verify_ns"] += time.monotonic_ns() - started
        if direct:
            started = time.monotonic_ns()
            layout = self._last_layout
            key, epoch = layout["output_key"], layout["decision_epoch"]
            try:
                packet = self._verify_packet_view(batch)
                selected = merge_draft_decisions(packet, layout["greedy_rows"], packet.shape[1])
            except (ValueError, RuntimeError) as error:
                self._terminal_device_error = repr(error)
                raise
            self._greedy_result = ((self.calls, key, epoch), selected)
            self.spec_stats["verify_decisions_ns"] += time.monotonic_ns() - started
        return batch

    def compile_draft(self, batch_size=1, *, convolution=None, physical_block_rows=None):
        def meta(shape, dtype):
            return torch.empty((2, *shape), dtype=dtype, device="meta")

        inputs = draft_inputs(batch_size, self.settings.max_model_len)
        rows = BLOCK * batch_size
        sample_inputs = {name: meta(shape, dtype) for name, shape, dtype in inputs}
        banks = [meta(shape, getattr(torch, dtype)) for _, shape, dtype in TP_BANK_SPECS[:23]]
        banks[DECAY_BANK] = meta(TP_BANK_SPECS[DECAY_BANK][1], torch.float32)
        suffix = [meta(shape, dtype) for shape, dtype in SHAPES]
        state = [meta(shape, dtype) for shape, dtype in self.state_specs[:4]]
        compact = self.compact_single_rows if batch_size == 1 else self.compact_paired_rows
        paired_rows = 8 if batch_size == 2 and self.pack_k8_pairs else 16
        physical_rows = (paired_rows if compact else BLOCK) if physical_block_rows is None else physical_block_rows
        draft = make_draft_program(pool_pages=self.pool_blocks, group_layers=self.group_layers,
                                   attention_backend=self.attention_backend, batch_size=batch_size,
                                   compact_tp=self.draft_batch_size == 2,
                                   capture_layer=None if self.online is None else self.online.layers[0],
                                   draft_convolution=convolution or self.draft_convolution,
                                   gdn_valid_rows=self.gdn_valid_rows, physical_block_rows=physical_rows,
                                   context=self.settings.max_model_len)
        return draft.compile(sample_inputs["ids"], sample_inputs["rows"], *banks, *suffix, *state,
                             *(sample_inputs[name] for name, _, _ in inputs[2:-1]),
                             meta((rows, HIDDEN), torch.bfloat16),
                             meta((rows, TP_VOCAB), torch.bfloat16), sample_inputs["valid"],
                             meta((rows, 16), torch.float32), meta((BLOCK, HIDDEN), torch.bfloat16), -1,
                             0, 64, physical_rows, 1, 70, physical_rows, 0,
                             config=self.runconfig)

    def _check_memory_admission(self):
        super()._check_memory_admission()
        extra = sum(torch.empty(shape, dtype=dtype, device="meta").nbytes for shape, dtype in SHAPES)
        if self.full_head:
            extra += sum(torch.empty(shape, dtype=getattr(torch, dtype), device="meta").nbytes
                         for _, shape, dtype in TP_BANK_SPECS[8:23])
        # The draft uses FP32 decay rather than the BF16 bank ABI of the target.
        extra += torch.empty(TP_BANK_SPECS[DECAY_BANK][1], dtype=torch.float32, device="meta").nbytes
        # Native MTP is disabled. Charge each resident draft program's own buffer and TP window.
        for size in range(1, self.draft_batch_size + 1):
            rows = size * BLOCK
            extra += rows * ((HIDDEN + TP_VOCAB) * 2 + 16 * 4)
            window_rows = rows if self.draft_batch_size == 2 else 16384
            extra += window_rows * HIDDEN * 4 + 32
            if self.audit_convolution or getattr(self, "audit_row_layout", False) and size == 2:
                extra += window_rows * HIDDEN * 4 + 32
        extra += BLOCK * HIDDEN * 2
        if self.online is not None:
            extra += sum(torch.empty(shape, dtype=dtype, device="meta").nbytes
                         for index, (shape, dtype) in enumerate(SHAPES) if index in self.online.publish_banks)
        if self.online is not None and self.online.gather_feedback:
            extra += 2 * 2 * self.settings.max_model_len * 256 * 2
        for rank in self.admission:
            rank["orthrus_extra_bytes"] = extra
            if rank["headroom_bytes"] < extra:
                raise RuntimeError(f"Insufficient NPU memory for resident Orthrus weights on rank {rank['rank']}")

    def _load_draft_banks(self):
        self.draft_banks = self.banks[:23]
        if self.full_head:
            linear = tuple(layer for layer in range(64) if layer % 4 != 3)
            full = tuple(range(3, 64, 4))
            ranks = [rank_weights(self.head_directory / f"rank{rank}.safetensors", linear, full)
                     for rank in range(2)]
            for index, pair in enumerate(zip(*ranks, strict=True), start=8):
                _, shape, name = TP_BANK_SPECS[index]
                dtype = torch.float32 if index == DECAY_BANK else getattr(torch, name)
                if any(value.shape != shape or value.dtype != dtype for value in pair):
                    raise ValueError("Incorrect resident draft bank shape or dtype")
                self.draft_banks[index] = self._allocate(shape, dtype, pair)
            return
        text = TextWeights(self.settings.model_root)
        decay_shape = TP_BANK_SPECS[DECAY_BANK][1]
        decay = torch.stack([text.layer(layer, "linear_attn.A_log") for layer in text.linear_layers])
        decay = [pad(value.bfloat16().float(), (0, 8)).contiguous() for value in decay.chunk(2, dim=1)]
        self.draft_banks[DECAY_BANK] = self._allocate(decay_shape, torch.float32, decay)

    def start(self):
        super().start()
        try:
            loaders = [rank_weights(self.head_directory / f"rank{rank}.safetensors") for rank in range(2)]
            self.suffix = []
            for (shape, dtype), first, second in zip(SHAPES, *loaders, strict=True):
                if any(value.shape != shape or value.dtype != dtype for value in (first, second)):
                    raise ValueError("Incorrect resident suffix shape or dtype")
                self.suffix.append(self._allocate(shape, dtype, (first, second)))
            self.feedback_hidden = self._allocate((BLOCK, HIDDEN), torch.bfloat16)
            self.draft_buffers = {}
            for size in range(1, self.draft_batch_size + 1):
                rows = size * BLOCK
                self.draft_buffers[size] = (
                    self._allocate((rows, HIDDEN), torch.bfloat16),
                    self._allocate((rows, TP_VOCAB), torch.bfloat16),
                    self._allocate((rows, 16), torch.float32),
                )
            self._load_draft_banks()
            if self.online is not None:
                self.online.start(self)
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            if self.online is not None:
                self.online.close()
        finally:
            super().close()

    def propose(self, slot, candidates):
        return self.propose_many([(slot, candidates)])[0]

    def propose_many(self, requests, feedback_index=None, proposals=None, *, retain_logits=False):
        """Prepare one or two independent K32 proposals in a single device call."""
        start = time.monotonic_ns()
        size = len(requests)
        program = self.orthrus_pair if size == 2 else self.orthrus
        hidden, logits, decisions = self.draft_buffers[size]
        ids, rows, cos, sin, table, mask, valid = (
            self._host_slabs[f"orthrus_{size}_{name}"] for name, _, _ in draft_inputs(size, self.settings.max_model_len))
        ids.fill_(self.head["source_head_contract"]["mask_token_id"])
        rows.fill_(-1)
        cos.fill_(1)
        sin.zero_()
        mask.fill_(-10000)
        valid.zero_()
        metadata = []
        valid_indices = []
        for index, (slot, candidates) in enumerate(requests):
            record = self.requests[slot.request.request_id]
            position = slot.position
            if record["pages"].length != position:
                raise RuntimeError("Draft anchor must follow the committed history")
            # 保持 K32 存储与权重格式；Attention 和训练只使用该轮的有效位置。
            width = min(self.draft_width, self.settings.max_model_len - position)
            if not 0 < candidates < width:
                raise RuntimeError("Draft prediction budget exceeds block width")
            first = index * BLOCK
            ids[:, first] = slot.token_ids[0]
            rows[:, first:first + width] = index
            cos[:, first:first + width].copy_(self.cos[position:position + width])
            sin[:, first:first + width].copy_(self.sin[position:position + width])
            table[:, index].copy_(self.tables[:, record["slot"]])
            mask[:, index, :position + width] = 0
            valid[:, first:first + candidates] = 1
            valid_indices.extend(range(first, first + candidates))
            metadata.extend((record["slot"], position, width))
            if index == feedback_index:
                self.online.capture_history(record["slot"], position, width, candidates,
                                            table[0, index], cos[0, first:first + BLOCK], sin[0, first:first + BLOCK])
                self.online.capture_request(slot)
        if size == 1:
            metadata.extend(metadata)
        feedback_row = -1 if feedback_index is None else feedback_index * BLOCK
        layout_key = tuple((capacity_for(p + w), w)
                           for p, w in zip(metadata[1::3], metadata[2::3], strict=True))
        audit_rows = (getattr(self, "audit_row_layout", False) and size == 2
                      and not any(row["key"] == layout_key for row in self.row_layout_audits))
        audit_conv = (getattr(self, "audit_convolution", False)
                 and not any(row["batch"] == size for row in self.convolution_audits))
        audit = audit_rows or audit_conv
        if audit:
            reference = self.reference_orthrus_pair if size == 2 else self.reference_orthrus
            for begin in range(0, 64, self.group_layers):
                self._worker_call("run", reference, ids, rows, *self.draft_banks, *self.suffix,
                                  *self.resident[:4], cos, sin, table, mask, hidden, logits,
                                  valid, decisions, self.feedback_hidden, -1, *metadata, begin, config=self.runconfig)
            reference_logits = []
            for rank in range(2):
                host = torch.empty((size * BLOCK, TP_VOCAB), dtype=torch.bfloat16)
                self._worker_call("copy_from", host.data_ptr(), logits.shards[rank].data_ptr, host.nbytes,
                                  worker_id=rank)
                reference_logits.append(host[valid_indices].clone())
        decision_output = None if proposals is not None else self._host_slabs[f"orthrus_{size}_decisions"]
        last_group = 64 - self.group_layers
        for begin in range(0, 64, self.group_layers):
            # Only the last group writes decisions. Return this small packet in the same
            # dispatch and keep intermediates and sampling logits on the device.
            output = decision_output if begin == last_group and decision_output is not None else decisions
            self._worker_call("run", program, ids, rows, *self.draft_banks, *self.suffix,
                              *self.resident[:4], cos, sin, table, mask, hidden, logits,
                              valid, output, self.feedback_hidden, feedback_row, *metadata, begin, config=self.runconfig)
        if audit:
            actual_logits = []
            for rank in range(2):
                host = torch.empty((size * BLOCK, TP_VOCAB), dtype=torch.bfloat16)
                self._worker_call("copy_from", host.data_ptr(), logits.shards[rank].data_ptr, host.nbytes,
                                  worker_id=rank)
                actual_logits.append(host[valid_indices].clone())
                if audit_conv and not torch.equal(host[valid_indices], reference_logits[rank]):
                    raise RuntimeError("parallel convolution changed real draft logits")
            if audit_conv:
                self.convolution_audits.append(dict(batch=size, backend=self.draft_convolution,
                                                    candidate_rows=len(valid_indices), logits_bitwise_equal=True))
            if audit_rows:
                left, right = [torch.cat(values, dim=-1).float() for values in (reference_logits, actual_logits)]
                error = float((right-left).norm()/left.norm().clamp_min(1e-30))
                tv = float((right.softmax(-1)-left.softmax(-1)).abs().sum(-1).mul(.5).max())
                self.row_layout_audits.append(dict(key=layout_key, paired_physical_rows=8 if self.pack_k8_pairs else 16,
                    candidate_rows=len(valid_indices), relative_L2=error, maximum_TV=tv,
                    logits_bitwise_equal=torch.equal(left, right),
                    argmax_matches=int((left.argmax(-1)==right.argmax(-1)).sum())))
                if not bool(torch.isfinite(right).all()) or not error < .01 or not tv < .01:
                    raise RuntimeError("compact paired logits differ from the padded reference: "
                                       +str(self.row_layout_audits[-1]))
        if feedback_index is not None:
            self.online.capture_hidden(self.feedback_hidden)
            self.online.capture_logits(logits, feedback_index * BLOCK)
        count = size * BLOCK
        if decision_output is not None:
            selected = merge_draft_decisions(decision_output, valid_indices, count)
            sampled = [[selected[index * BLOCK + row] for row in range(budget)]
                       for index, (_, budget) in enumerate(requests)]
        elif self.lazy_sampling:
            sampled = []
            for index, (slot, budget) in enumerate(requests):
                def read_rows(first, count, start=index * BLOCK, source=logits):
                    parts = [torch.empty((count, TP_VOCAB), dtype=torch.bfloat16) for _ in range(2)]
                    for rank, part in enumerate(parts):
                        self._worker_call("copy_from", part.data_ptr(), source.shards[rank].data_ptr,
                                          part.nbytes, src_offset=(start + first) * TP_VOCAB * 2,
                                          worker_id=rank)
                    return torch.cat(parts, dim=-1)
                params = slot.request.sampling
                proposals[slot.request.request_id] = LazyProposals(
                    budget, read_rows, SamplingConfig(params.temperature, params.top_k or 0, params.top_p),
                    slot.request.generator, retain_logits=retain_logits)
                sampled.append([])
        else:
            sampling_started = time.monotonic_ns()
            host = self._host_slabs["orthrus_sample_logits"][:, :count]
            for rank, shard in enumerate(logits.shards):
                dst = host[rank]
                self._worker_call("copy_from", dst.data_ptr(), shard.data_ptr, dst.nbytes, worker_id=rank)
            sampled = []
            for index, (slot, budget) in enumerate(requests):
                start_row = index * BLOCK
                request = slot.request
                params = request.sampling
                local = host[:, start_row:start_row + budget]
                full_logits = torch.cat(tuple(local), dim=-1)
                q = probabilities(full_logits, SamplingConfig(params.temperature, params.top_k or 0, params.top_p))
                # Keep the same normalized law for proposal and rejection at full vocabulary size.
                q.div_(q.sum(-1, keepdim=True))
                proposals[request.request_id] = q
                sampled.append(draw(q, request.generator).tolist())
            self.spec_stats["draft_sampling_ns"] += time.monotonic_ns() - sampling_started
        self.spec_stats["draft_ns"] += time.monotonic_ns() - start
        self.spec_stats["rounds"] += size
        if proposals is not None:
            self.spec_stats["proposed_budget"] += len(valid_indices)
        if proposals is None or not self.lazy_sampling:
            self.spec_stats["proposed"] += len(valid_indices)
        self.spec_stats["draft_batches"] += 1
        self.spec_stats["draft_pair_batches"] += int(size == 2)
        return sampled

    def _native_batch(self, slots):
        outputs = super().run_batch(slots)
        if self.online is not None and not getattr(self.online, "evaluation_paused", False):
            self.online.observe_native(slots, outputs)
            if getattr(self.online, "overlap_sampling", False):
                self.online.flush_updates()
        return outputs

    def _finish_sampling_updates(self, slots, results):
        if not getattr(self.online, "overlap_sampling", False):
            return
        if all(tokens is not None and served_prefix(slot.request, 0, tokens)[1]
               for slot, tokens in zip(slots, results, strict=True)):
            # 在请求完成事件发出前结清，固定组期间不允许免费完成训练。
            self.online.flush_updates()

    def run_batch(self, slots):
        if self.online is not None:
            self.online.prepare_batch()
        online = (None if getattr(self.online, "evaluation_paused", False) else self.online)
        sampling_modes = {bool(slot.request.sampling.temperature) for slot in slots}
        stochastic = True in sampling_modes
        if stochastic and (not self.stochastic or False in sampling_modes):
            raise ValueError("enable full-vocabulary sampling and use the same mode across the batch")
        # Reuse native prefill and single-token fallback when the draft has no work.
        budgets = [min(self.output_candidates, getattr(self, "draft_width", BLOCK) - 1,
                       slot.request.max_tokens - len(slot.request.generated) - 1)
                   if slot.phase == "decode" else 0 for slot in slots]
        if not any(budgets):
            return self._native_batch(slots)
        if self.draft_batch_size == 2 and any(slot.phase == "prefill" for slot in slots):
            # Advancing both requests through native decode lets their drafts amortize a later dispatch.
            return self._native_batch(slots)

        proposed = [list(slot.token_ids) for slot in slots]
        proposals = {} if stochastic else None
        active = [(index, (slot, budget))
                  for index, (slot, budget) in enumerate(zip(slots, budgets, strict=True)) if budget]
        feedback_index = None if online is None else online.feedback_index(len(active))
        feedback_slot = None if feedback_index is None else active[feedback_index][0]
        for offset in range(0, len(active), self.draft_batch_size):
            group = active[offset:offset + self.draft_batch_size]
            capture = (feedback_index - offset if feedback_index is not None
                       and offset <= feedback_index < offset + len(group) else None)
            if len(group) == 1 and capture is None and not stochastic:
                index, args = group[0]
                proposed[index].extend(self.propose(*args))
            else:
                for (index, _), guesses in zip(group, self.propose_many(
                        [args for _, args in group], capture, proposals,
                        retain_logits=len(active) > self.draft_batch_size), strict=True):
                    proposed[index].extend(guesses)
        results = [None if slot.phase == "prefill" and not slot.completes_prefill else [] for slot in slots]
        offsets = [0] * len(slots)
        pending = list(range(len(slots)))
        while pending:
            if stochastic and self.lazy_sampling:
                if (getattr(online, "overlap_sampling", False)
                        and getattr(online, "queued_update", None) is not None):
                    # 仅在即将交出设备时持有独立副本；普通采样不额外拷贝 logits。
                    prefetch_started = time.monotonic_ns()
                    for i in pending:
                        proposal = proposals.get(slots[i].request.request_id)
                        if proposal is not None:
                            proposal.prefetch(offsets[i] + self.verify_chunk_size)
                    prefetch_ns = time.monotonic_ns() - prefetch_started
                    self.spec_stats["draft_sampling_ns"] += prefetch_ns
                    self.spec_stats["draft_ns"] += prefetch_ns
                    online.launch_sampling_update()
                for i in pending:
                    proposal = proposals.get(slots[i].request.request_id)
                    if proposal is not None:
                        started = time.monotonic_ns()
                        tokens = proposal.ensure(offsets[i] + self.verify_chunk_size)
                        elapsed = time.monotonic_ns() - started
                        proposed[i].extend(tokens)
                        self.spec_stats["proposed"] += len(tokens)
                        self.spec_stats["draft_sampling_ns"] += elapsed
                        self.spec_stats["draft_ns"] += elapsed
            # C4 的快照容量和 prefill 配置不变；允许更小的验证提交，减少拒绝后的浪费。
            chunks = [proposed[i][offsets[i]:offsets[i] + self.verify_chunk_size] for i in pending]
            batch_slots = [replace(slots[i], token_ids=tuple(chunk), position=slots[i].position + offsets[i])
                           for i, chunk in zip(pending, chunks, strict=True)]
            for slot, chunk in zip(batch_slots, chunks, strict=True):
                self._reserve(slot, slot.position + len(chunk))
            can_reject = any(budgets[i] for i in pending)
            batch = self._verify_target(batch_slots, chunks, can_reject=can_reject, stochastic=stochastic)
            self.spec_stats["verify_calls"] += 1
            needs_restore = False
            committed = []
            unfinished = []
            for j, (i, slot, chunk) in enumerate(zip(pending, batch_slots, chunks, strict=True)):
                if slot.phase == "prefill":
                    count = len(chunk)
                    if slot.completes_prefill:
                        if stochastic:
                            results[i].append(self._sample(self._distribution(batch, j, count - 1, slot.request),
                                                           slot.request))
                        else:
                            results[i].append(self._distribution(batch, j, count - 1, slot.request))
                else:
                    if stochastic:
                        sampling_started = time.monotonic_ns()
                        emitted, count, accepted, done = check_sampled_chunk(
                            proposed[i], offsets[i], len(chunk),
                            lambda row, batch=batch, j=j, slot=slot: self._distribution(batch, j, row, slot.request),
                            proposals.get(slot.request.request_id), slot.request.generator,
                            stop_tokens=getattr(slot.request, "stop_token_ids", ()))
                        self.spec_stats["stochastic_verify_ns"] += time.monotonic_ns() - sampling_started
                    else:
                        target = [self._distribution(batch, j, row, slot.request) for row in range(len(chunk))]
                        emitted, count, accepted, done = check_chunk(proposed[i], offsets[i], target)
                    # EOS 后的验证行已经算出，但不属于本请求的输出或训练样本。
                    rejected = done and offsets[i] + count != len(proposed[i])
                    emitted, stopped = served_prefix(slot.request, len(results[i]), emitted)
                    rejected = rejected and accepted < len(emitted)
                    if stopped:
                        count, accepted, done = len(emitted), min(accepted, len(emitted)), True
                    if online is not None:
                        if getattr(online, "position_weighting", "uniform") != "uniform":
                            online.observe_verification(slot, offsets[i], accepted, rejected,
                                                        selected=i == feedback_slot)
                        online.observe_teacher(slot, j, emitted, results[i], offsets[i],
                                               count, final=done, selected=i == feedback_slot)
                    results[i].extend(emitted)
                    self.spec_stats["accepted"] += accepted
                    self.spec_stats["rejected_rounds"] += int(rejected)
                    if not done:
                        unfinished.append(i)
                record = self.requests[slot.request.request_id]
                if count < len(chunk):
                    if not needs_restore:
                        self.control_ids.fill_(-1)
                        self.control_values.fill_(-1)
                        needs_restore = True
                    self.control_ids[:, j] = record["slot"]
                    self.control_values[:, j] = count
                committed.append((record["pages"], slot.position + count))
                offsets[i] += count
            if needs_restore:
                start = time.monotonic_ns()
                program = self.restore if self.orthrus_restore is None else self.orthrus_restore
                extra = () if self.orthrus_restore is None else (len(batch_slots),)
                self._worker_call("run", program, self.control_ids, self.control_values,
                                  self.resident[4], self.resident[5], self.resident[0], self.resident[1],
                                  *extra, config=self.runconfig)
                self.spec_stats["restore_ns"] += time.monotonic_ns() - start
            for pages, end in committed:
                self.cache.commit(pages, end)
            pending = unfinished
        if online is not None:
            online.finish_batch(len(active))
            self._finish_sampling_updates(slots, results)
        return results
