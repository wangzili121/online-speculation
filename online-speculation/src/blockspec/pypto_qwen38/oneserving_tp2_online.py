"""Online suffix replay for the OneServing TP2 draft.

The target and draft stay on the two serving ranks. The learner can use
rank zero on the same worker or a separate device. Both shards publish together.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import frexp, isfinite, prod
from pathlib import Path
import time

import numpy as np
import torch
from safetensors import safe_open
from torch.nn.functional import pad

from .head import merge_parameter
from .head_loading import bank_specs
from .online_feedback_programs import make_loss_sum, make_tp2_history
from .online_suffix_checkpoint import restore
from .online_suffix_optimizer import SuffixOptimizer, SuffixOptimizerPrograms
from .oneserving_tp2 import (BLOCK, HIDDEN, LAYERS, SHAPES, TP_VOCAB, VERIFY_ROWS, checkpoint_manifest,
                             rank_weights, served_prefix)
from .training_executor import TrainingPrograms, TrainingWorkspace
from .training_memory import require_suffix_memory
from .training_suffix_graph import SuffixGraph
from .training_graph import SuffixShape
from .training_programs import make_element, tv_supervision_weight


FULL_BANK_START = 9


def pack_execution(layout, ordinary, special, packed):
    """Write rendered weights directly into the two preallocated serving shards."""
    bf16 = ordinary.view(torch.int16).numpy()[0]
    fp32 = special.numpy()[0]
    banks = {}
    for entry in layout.entries:
        parameter = entry.parameter
        name = bank_specs(parameter.layer)[parameter.bank][0]
        source, start = (bf16, entry.offset) if entry.special is None else (fp32, entry.special)
        banks.setdefault(parameter.layer, {})[name] = source[start:start + prod(parameter.shape)].reshape(parameter.shape)

    def destinations(rank):
        for host in packed:
            if host is None:
                yield None
            else:
                value = host[rank]
                yield value.numpy() if value.dtype == torch.float32 else value.view(torch.int16).numpy()

    def copy_qkv(source, destination, rank, axis):
        # Each rank gets its own slice of Q, K and V, in that order.
        begin = 0
        for width in (1024, 1024, 3072):
            part = slice(2 * begin + rank * width, 2 * begin + (rank + 1) * width)
            local = slice(begin, begin + width)
            if axis == 0:
                np.copyto(destination[local], source[part])
            else:
                np.copyto(destination[:, local], source[:, part])
            begin += width

    for rank in range(2):
        qkv, z, out, a, b, conv, decay, dt, norm, q, k, v, q_norm, k_norm, o = destinations(rank)
        heads = slice(rank * 24, (rank + 1) * 24)
        value_rows = slice(rank * 3072, (rank + 1) * 3072)
        for i, layer in enumerate(LAYERS[:-1]):
            if layer not in banks:
                continue
            params = banks[layer]
            rows = slice(i * 5120, (i + 1) * 5120)
            if qkv is not None:
                copy_qkv(params["in_proj_qkv.weight"], qkv[rows], rank, 0)
                copy_qkv(params["conv1d.weight"], conv[i * 4:(i + 1) * 4], rank, 1)
                np.copyto(z[i * 3072:(i + 1) * 3072], params["in_proj_z.weight"][value_rows])
                for target, name in ((a, "in_proj_a.weight"), (b, "in_proj_b.weight")):
                    local = target[i * 128:(i + 1) * 128]
                    np.copyto(local[:24], params[name][heads])
                    local[24:].fill(0)
                for target, name in ((decay, "A_log"), (dt, "dt_bias")):
                    np.copyto(target[i, :24], params[name].reshape(-1)[heads])
                    target[i, 24:].fill(0)
            if out is not None:
                np.copyto(out[rows], params["out_proj.weight"][:, value_rows])
            if norm is not None:
                np.copyto(norm[i], params["norm.weight"].reshape(-1))
        params = banks[LAYERS[-1]]
        for target, name in ((q, "q_proj.weight"), (k, "k_proj.weight"), (v, "v_proj.weight")):
            if target is not None:
                width = target.shape[0]
                np.copyto(target, params[name][rank * width:(rank + 1) * width])
        if o is not None:
            np.copyto(o, params["o_proj.weight"][:, value_rows])
        for target, name in ((q_norm, "q_norm.weight"), (k_norm, "k_norm.weight")):
            if target is not None:
                np.copyto(target, params[name].reshape(target.shape))


def read_raw_parameter(parameter, sources):
    name = bank_specs(parameter.layer)[parameter.bank][0]
    key = f"layers.{parameter.layer}.attention.draft.{name}"
    raw = merge_parameter(parameter.layer, name, [source.get_tensor(key) for source in sources])
    if name in {"in_proj_a.weight", "in_proj_b.weight"}:
        raw = pad(raw, (0, 0, 0, 128 - raw.shape[0]))
    elif name in {"A_log", "dt_bias"}:
        raw = pad(raw, (0, 64 - raw.numel()))
    elif name == "conv1d.weight":
        raw = raw.squeeze(1).T
    return raw.reshape(parameter.shape).contiguous()


def master_from_shards(layout, directory):
    """Lift the exact served BF16/FP32 parameters into a fresh FP32 Adam master."""
    master = torch.zeros(layout.shape, dtype=torch.float32)
    with safe_open(directory / "rank0.safetensors", framework="pt", device="cpu") as left, safe_open(
            directory / "rank1.safetensors", framework="pt", device="cpu") as right:
        for entry in layout.entries:
            parameter = entry.parameter
            raw = read_raw_parameter(parameter, (left, right))
            value = raw.reshape(-1)
            master[0, entry.offset:entry.offset + value.numel()].copy_(value)
    return master


class TP2Online:
    teacher_verification_rows = 8

    def __init__(self, checkpoint, *, device, last_layers=4, learning_rate=1e-5, background=False,
                 replay_blocks=1, publish_every=1, gather_feedback=False, objective="tv", max_updates=None,
                 focus_weight=1, audit_replay=False, teacher_temperature=1.0, warmup_updates=0,
                 lr_schedule="constant", parameter_scope="full", warm_update_stride=None,
                 warm_update_steps=0, publication_backend="auto", inner_steps=1, overlap_sampling=False,
                 position_weighting="uniform", teacher_scaling="host", teacher_targets="distribution",
                 training_rows=32, context=512, local_publication=False, peer_publication=False, device_feedback=False):
        if type(context) is not int or context not in (512, 1024):
            raise ValueError("learner context must be 512 or 1024")
        self.context = context
        if type(device_feedback) is not bool or device_feedback and (
            not gather_feedback or last_layers != 1 or background
            or teacher_targets != "distribution" or teacher_temperature != 1
        ):
            raise ValueError("device feedback requires synchronous last-1 with unscaled teacher distributions")
        self.device_feedback = device_feedback
        self.teacher_transfer = None
        if (type(training_rows) is not int or training_rows not in (16, 32)
                or training_rows == 16 and checkpoint is not None):
            raise ValueError("16-row training requires fresh Adam")
        self.training_rows = training_rows
        if type(local_publication) is not bool or local_publication and publication_backend != "device":
            raise ValueError("rank-local publication requires the device packing backend")
        if type(peer_publication) is not bool or peer_publication and (
            not local_publication or last_layers not in (1, 4) or context != 512 or training_rows != 16
            or parameter_scope != "full"
        ):
            raise ValueError("peer publication requires co-located last-1/last-4, 512 context and M16 training")
        self.local_publication = local_publication
        self.peer_publication = peer_publication
        self.peer_transfer = None
        self.local_copy, self.local_banks, self.local_rows = None, (), ()
        self.gdn_feedback = None
        if type(overlap_sampling) is not bool or overlap_sampling and (background or last_layers not in (1, 4)):
            raise ValueError("sampling overlap requires last-1 or last-4 and no dedicated background learner")
        self.overlap_sampling = overlap_sampling
        self.queued_update = None
        if parameter_scope not in {"full", "norms", "output_norms"} or parameter_scope != "full" and checkpoint is not None:
            raise ValueError("partial parameter scopes use fresh Adam; expected full, norms or output_norms")
        self.parameter_scope = parameter_scope
        if publication_backend not in {"auto", "cpu", "device"}:
            raise ValueError("publication backend must be auto, cpu or device")
        if publication_backend == "device" and last_layers not in (1, 4):
            raise ValueError("device publication requires last-1 or last-4")
        self.device_publication = publication_backend == "device" or (
            publication_backend == "auto" and last_layers == 1 and parameter_scope != "norms")
        self.publication = None
        if (type(warm_update_steps) is not int or warm_update_steps < 0
                or bool(warm_update_steps) != (warm_update_stride is not None)
                or warm_update_stride is not None and
                (type(warm_update_stride) is not int or warm_update_stride < 2)):
            raise ValueError("two-stage cadence requires a stride >= 2 and positive warm update count")
        self.warm_update_stride, self.warm_update_steps = warm_update_stride, warm_update_steps
        self.scheduled_updates = 0
        if type(device) is not int or device < 0 or not isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("a learner device and positive finite learning rate are required")
        if last_layers not in (1, 4) or (last_layers == 1 and checkpoint is not None):
            raise ValueError("TP2 replay supports last-4 or last-1 with fresh Adam")
        if (type(replay_blocks) is not int or replay_blocks < 1
                or type(publish_every) is not int or publish_every < 1):
            raise ValueError("replay_blocks and publish_every must be positive integers")
        if (objective not in ("tv", "kl", "log_overlap")
                or max_updates is not None and (type(max_updates) is not int or max_updates < 1)):
            raise ValueError("expected TV, KL or log_overlap with an optional positive update limit")
        if (type(inner_steps) is not int or inner_steps < 1 or publish_every % inner_steps
                or max_updates is not None and max_updates % inner_steps):
            raise ValueError("inner_steps must divide the publication interval and optional update limit")
        self.inner_steps = inner_steps
        if (type(focus_weight) is not int or focus_weight < 1
                or focus_weight != 1 and objective != "tv"):
            raise ValueError("positive TV focus weight required; KL uses weight one")
        self.focus_weight = focus_weight
        if position_weighting not in ("uniform", "rejection_decay", "first_rejection") or (
                position_weighting != "uniform" and focus_weight != 1):
            raise ValueError("unknown position weighting or nonunit focus_weight")
        self.position_weighting = position_weighting
        if not isfinite(teacher_temperature) or teacher_temperature <= 0:
            raise ValueError("positive finite training teacher temperature required")
        self.teacher_temperature = teacher_temperature
        if (teacher_scaling not in {"host", "device"} or teacher_scaling == "device" and
                (frexp(teacher_temperature)[0] != .5 or not 2**-16 <= teacher_temperature <= 2**16)):
            raise ValueError("device teacher scaling requires a power-of-two temperature in [2^-16,2^16]")
        self.teacher_scaling = teacher_scaling
        self.device_teacher_scaling = teacher_scaling == "device" and teacher_temperature != 1
        if teacher_targets not in {"distribution", "greedy"} or teacher_targets == "greedy" and (
                objective != "kl" or teacher_temperature != 1 or teacher_scaling != "host"):
            raise ValueError("greedy teacher targets require KL, temperature one and host preparation")
        self.teacher_targets = teacher_targets
        if type(warmup_updates) is not int or warmup_updates < 0:
            raise ValueError("warmup_updates must be a nonnegative integer")
        self.warmup_updates = warmup_updates
        if lr_schedule not in ("constant", "inverse_sqrt"):
            raise ValueError("expected constant or inverse_sqrt learning-rate schedule")
        self.lr_schedule = lr_schedule
        self.audit_replay = audit_replay
        self._audit_claimed = False
        self.replay_blocks = replay_blocks
        self.publish_every = publish_every
        self.gather_feedback = gather_feedback
        self.objective = objective
        self.max_updates = max_updates
        self.replay = []
        self.layers = LAYERS[-last_layers:]
        self.first_bank = FULL_BANK_START if last_layers == 1 else 0
        self.publish_banks = frozenset(range(self.first_bank, len(SHAPES)))
        if parameter_scope != "full":
            self.publish_banks = frozenset((12, 13) if last_layers == 1 else (8, 12, 13))
            if parameter_scope == "output_norms":
                self.publish_banks |= frozenset((14,) if last_layers == 1 else (2, 14))
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.device, self.learning_rate = device, learning_rate
        self.worker = None
        self.colocated = False
        self.background = background
        self.executor = self.pending_update = None
        self.completed_version = self.published_version = 0
        self.pending_reset = self.pending_drain = False
        self.pending_head = None
        self.pending_evaluation = None
        self.evaluation_paused = False
        self.stride = None
        self.rounds = self.version = 0
        self.feedback = None
        self.records = []

    def bind_devices(self, devices):
        self.colocated = self.device in devices
        if self.device_feedback and (not self.colocated or len(devices) != 2):
            raise ValueError("device feedback requires a colocated TP2 learner")
        if self.overlap_sampling and not self.colocated:
            raise ValueError("sampling overlap requires a colocated learner")
        if self.colocated and self.device != devices[0]:
            raise ValueError("colocated training uses the first rank in the serving worker")
        if self.colocated and self.background:
            # The worker rejects standalone copies while another run owns its device queue.
            raise ValueError("colocated training requires synchronous updates on the current PyPTO runtime")

    def prepare_host_buffers(self, runner):
        # Register shared mappings before the serving worker forks. Publication
        # can then DMA the packed shards without creating temporary IPC buffers.
        self.packed = [torch.empty((2, *shape), dtype=dtype).share_memory_() if index in self.publish_banks else None
                       for index, (shape, dtype) in enumerate(SHAPES)]
        runner._host_slabs.update({f"orthrus_publish_{i}": value
                                   for i, value in enumerate(self.packed) if value is not None})
        # fork 前登记；运行时直接 DMA 到共享缓冲，避免每次重新映射临时中转区。
        self.feedback_hidden = torch.empty((BLOCK, HIDDEN), dtype=torch.bfloat16).share_memory_()
        self.feedback_teacher_parts = torch.empty((2, VERIFY_ROWS, TP_VOCAB), dtype=torch.bfloat16).share_memory_()
        self.feedback_teacher = torch.empty((VERIFY_ROWS, 2 * TP_VOCAB), dtype=torch.bfloat16).share_memory_()
        runner._host_slabs.update(zip(("orthrus_feedback_hidden", "orthrus_feedback_teacher_parts",
                                      "orthrus_feedback_teacher"), self.feedback_host_tensors(), strict=True))
        if self.colocated and len(self.layers) > 1:
            self.gdn_feedback = (
                torch.empty((2, 4, 5120), dtype=torch.bfloat16).share_memory_(),
                torch.empty((4, 10240), dtype=torch.bfloat16).share_memory_(),
                torch.empty((2, 3072, 128), dtype=torch.float32).share_memory_(),
            )
            runner._host_slabs.update(zip(("orthrus_feedback_conv_parts", "orthrus_feedback_conv",
                                           "orthrus_feedback_recurrent"), self.gdn_feedback, strict=True))
        if self.gather_feedback:
            page_size = runner.state_specs[2][0][-2]
            self.history_table = torch.empty((2, self.context // page_size), dtype=torch.int32).share_memory_()
            runner._host_slabs["orthrus_history_table"] = self.history_table
            if not self.device_feedback:
                self.history_host = [torch.empty((4, self.context, 256), dtype=torch.bfloat16).share_memory_()
                                     for _ in range(2)]
                runner._host_slabs.update(orthrus_history_key=self.history_host[0],
                                          orthrus_history_value=self.history_host[1])

    def compile_history(self, runner):
        _, _, (shape, dtype), _ = runner.state_specs[:4]
        kv = torch.empty((2, *shape), dtype=dtype, device="meta")
        layers, heads, pages, page_size, dim = shape
        if self.device_feedback:
            from .tp2_device_feedback import make_peer_history

            if heads != 2 or dim != 256 or page_size % 16 or self.context % page_size:
                raise ValueError("unsupported paged KV layout for TP2 device feedback")
            out = torch.empty((4 * self.context, dim), dtype=dtype, device="meta")
            gather = make_peer_history
        else:
            out = torch.empty((2, 2, self.context, 256), dtype=dtype, device="meta")
            gather = make_tp2_history
        self.history_program = gather(layers, pages, page_size, self.context).compile(
            kv, kv, self.history_table, out, out, 1, config=runner.runconfig)
        return self.history_program

    def compile(self, config):
        self.config = config if self.colocated else replace(config, distributed_config=replace(
            config.distributed_config, device_ids=[self.device]))
        self.graph = self.build_training_graph()
        if self.graph.shape.block != self.training_rows:
            raise ValueError("the selected learner does not support the requested physical training rows")
        self.training = TrainingPrograms(self.graph, self.config, combined=True,
                                         chunk_size=None if len(self.layers) == 1 else 24,
                                         external_gradients=True)
        self.optimization = SuffixOptimizerPrograms(self.graph, self.config, clip_norm=1.0,
                                                  fused_statistics=True, fused_render=len(self.layers) == 4)
        if self.device_publication:
            from .tp2_publication import PublicationPrograms
            from .tp2_suffix_publication import SuffixPublicationPrograms
            publication = PublicationPrograms if len(self.layers) == 1 else SuffixPublicationPrograms
            layout = self.publication_layout()
            self.publication = publication(layout, self.publish_banks, self.config)
        self.local_banks = tuple(bank for bank in (0, 2, 9, 10, 11, 14) if bank in self.publish_banks)
        self.local_copy = None
        if self.local_publication:
            if not self.colocated:
                raise ValueError("rank-local publication requires a co-located learner")
            if len(self.layers) == 4:
                self.local_rows = self.publication.local_row_copies(layout)
            local_shapes = [SHAPES[bank][0] for bank in self.local_banks]
            local_shapes.extend(shape for _, shape, _, _ in self.local_rows)
            if local_shapes:
                from .local_publication import compile_copy
                self.local_copy = compile_copy(local_shapes, self.config)
            if self.peer_publication:
                from .tp2_grouped_publication import (
                    ATTENTION_BANKS, BANKS, compile_attention_publication, compile_grouped_publication,
                )

                required = ATTENTION_BANKS if len(self.layers) == 1 else BANKS
                if not set(required) <= set(self.local_publication_banks):
                    raise ValueError("both rank-local and peer publication must write the large banks")
                compile_transfer = compile_attention_publication if len(self.layers) == 1 else compile_grouped_publication
                self.peer_transfer = compile_transfer(self.config)
        partial = torch.empty((self.training_rows, 8), dtype=torch.float32, device="meta")
        total = torch.empty((1, 8), dtype=torch.float32, device="meta")
        self.loss_program = make_loss_sum(self.training_rows).compile(partial, total, config=self.config)
        self.teacher_scale_programs = {}
        if self.device_teacher_scaling:
            for count in range(1, VERIFY_ROWS + 1):
                shape = (count, 2 * TP_VOCAB)
                row = torch.empty(shape, dtype=torch.bfloat16, device="meta")
                self.teacher_scale_programs[count] = make_element(
                    shape, "scale", scale=1 / self.teacher_temperature).compile(row, row, row, config=self.config)
        return [*self.training.programs.values(), *self.optimization.programs(), self.loss_program,
                *self.compile_training_views(),
                *self.teacher_scale_programs.values(),
                *([self.publication.program] if self.publication is not None else []),
                *([self.local_copy] if self.local_copy is not None else []),
                *([self.peer_transfer] if self.peer_transfer is not None else [])]

    def build_training_graph(self):
        from .training_gdn_reference import GDNShape
        return SuffixGraph(len(self.layers), SuffixShape(block=self.training_rows, context=self.context),
                           GDNShape(rows=self.training_rows),
                           objective=self.objective, focus_weight=self.focus_weight,
                           parameter_scope=self.parameter_scope,
                           position_weighted=self.position_weighting != "uniform")

    def publication_layout(self):
        return self.optimization.layout

    def compile_training_views(self):
        return []

    def training_view_bytes(self):
        return 0

    def initialize_training_views(self):
        pass

    def restore_training_views(self):
        pass

    def training_tensors(self):
        return self.optimizer.tensors()

    def initial_parameters(self, directory):
        return master_from_shards(self.optimizer.layout, directory)

    def publication_inputs(self, layout, buffers):
        return layout, buffers

    def can_reuse_publication_execution(self, compact):
        return compact

    def allocate_execution_host(self):
        layout = self.publication_layout()
        return (torch.empty(layout.shape, dtype=torch.bfloat16).share_memory_(),
                torch.empty(layout.special_shape, dtype=torch.float32).share_memory_())

    def learner_host_tensors(self):
        # 独立学习器也要在 fork 前登记 DMA 目的缓冲，不能只登记 serving worker。
        return [self.ordinary, self.special, *self.feedback_host_tensors(), *(
            [host for host in self.packed if host is not None] if self.device_publication else [])]

    def feedback_host_tensors(self):
        return [self.feedback_hidden, self.feedback_teacher_parts, self.feedback_teacher]

    def compile_colocated(self, runner):
        programs = self.compile(runner.runconfig)
        self.ordinary, self.special = self.allocate_execution_host()
        runner._host_slabs.update(orthrus_render_bf16=self.ordinary, orthrus_render_fp32=self.special)
        if self.device_feedback:
            from .tp2_device_feedback import TARGET_ROWS, transfer

            source = torch.empty((TARGET_ROWS, TP_VOCAB), dtype=torch.bfloat16, device="meta")
            destination = torch.empty((self.training_rows, 2 * TP_VOCAB), dtype=torch.bfloat16, device="meta")
            self.teacher_transfer = transfer.compile(source, source, destination, 0, 0, VERIFY_ROWS,
                                                     config=self.config)
            programs.append(self.teacher_transfer)
        if self.peer_publication and len(self.layers) == 4:
            from .tp2_grouped_publication import HISTORY_LAYERS, RECORD_SHAPE

            shape, dtype = runner.state_specs[1]
            layers = tuple(layer - layer // 4 for layer in self.layers[:-1])
            if layers != HISTORY_LAYERS or shape != RECORD_SHAPE[1:] or dtype != torch.float32:
                raise ValueError("the learner's GDN bank is incompatible with resident feedback")
        return programs

    def start(self, runner):
        from pypto.runtime import DistributedWorker
        from serving.weight import TextWeights

        self.runner = runner
        if self.gather_feedback and not self.device_feedback:
            self.history_output = [runner._allocate((2, self.context, 256), torch.bfloat16) for _ in range(2)]
        if self.checkpoint is not None:
            manifest = json.loads((self.checkpoint / "manifest.json").read_text())
            self.head_identity = manifest["head"]
            if (manifest["payload_sha256"] != runner.head["source_payload_sha256"]
                    or manifest["step"] != runner.head["step"]
                    or self.head_identity["contract"] != runner.head["source_head_contract"]):
                raise ValueError("the optimizer checkpoint and served head must come from the same update")
        self.initial_step = runner.head["step"] if self.checkpoint is not None else 0
        if self.colocated:
            self.worker = runner.worker
        else:
            programs = self.compile(runner.runconfig)
            self.ordinary, self.special = self.allocate_execution_host()
            self.worker = DistributedWorker(programs, config=self.config,
                                            inherited_host_tensors=self.learner_host_tensors())
        compact = self.colocated and len(self.layers) == 4
        self.publication_reuses_execution = self.publication is not None and self.can_reuse_publication_execution(compact)
        publication_bytes = (self.publication.allocation_bytes
                             if self.publication is not None and not self.publication_reuses_execution else 0)
        # 共卡学习器也持有下一版 serving shard；不能只预算优化器和训练工作区。
        mirror_bytes = sum(prod(shape) * dtype.itemsize for index, (shape, dtype) in enumerate(SHAPES)
                           if index in self.publish_banks) if self.colocated else 0
        native_future = runner.resource_policy["future_bytes_after_prepare"] if self.colocated else 0
        if self.peer_transfer is not None:
            from .tp2_gdn_feedback import HISTORY_LAYERS, STATE_ROWS, STATE_WIDTH
            from .tp2_grouped_publication import WINDOW_BYTES

            native_future += WINDOW_BYTES + (2 << 20)
            if len(self.layers) == 4:
                native_future += len(HISTORY_LAYERS) * STATE_ROWS * STATE_WIDTH * torch.float32.itemsize
        free = self.worker.device_memory_info()[0]
        view_bytes = self.training_view_bytes()
        required = require_suffix_memory(
            self.graph, self.optimization.layout, self.replay_blocks, 1 << 60,
            free - publication_bytes - mirror_bytes - native_future - view_bytes, compact_optimizer=compact)
        self.memory_plan = dict(free_before_learner=free, publication_bytes=publication_bytes,
                                serving_mirror_bytes=mirror_bytes, native_future_reserved_bytes=native_future,
                                training_view_bytes=view_bytes,
                                compact_optimizer=compact, required=required)
        self.optimizer = SuffixOptimizer(self.optimization, self.worker, compact=compact)
        if self.checkpoint is None:
            self.initial_master = self.initial_parameters(runner.head_directory)
        self.workspace = TrainingWorkspace(self.training, self.worker)
        self.initialize_training_views()
        if self.publication_reuses_execution:
            # render 新版本后，旧执行视图已无读者；发布借用它，不碰 FP32 master/moments。
            self.publication_buffers = [self.publication.allocate(self.worker, scratch=buffer[0])
                                        for buffer in self.optimizer.execution]
        else:
            self.publication_buffers = self.publication.allocate(self.worker) if self.publication is not None else {}
        self.loss = self.worker.alloc_tensor((1, 8), torch.float32)
        self.loss_host = torch.empty((1, 8), dtype=torch.float32)
        self.original = runner.suffix
        self.updated = [runner._allocate(shape, dtype) if index in self.publish_banks else self.original[index]
                        for index, (shape, dtype) in enumerate(SHAPES)]
        weights = TextWeights(runner.settings.model_root)
        gamma = lambda value: (1 + value.float()).reshape(1, HIDDEN)
        self.shared = {
            "lm_head": self.upload_new(weights.read("lm_head.weight")),
            "final_gamma": self.upload_new(gamma(weights.read("model.language_model.norm.weight"))),
        }
        for layer in self.layers:
            for name, path in (
                ("input_gamma", "input_layernorm.weight"), ("post_gamma", "post_attention_layernorm.weight"),
                ("mlp_gate", "mlp.gate_proj.weight"), ("mlp_up", "mlp.up_proj.weight"),
                ("mlp_down", "mlp.down_proj.weight"),
            ):
                tensor = weights.layer(layer, path)
                self.shared[f"l{layer}_{name}"] = self.upload_new(gamma(tensor) if "gamma" in name else tensor)
        self.load_frozen_attention(runner.head_directory)
        names = {"hidden", "cos", "sin", "teacher"} | {
            value.name for history in self.graph.histories.values() for value in history.values()
        }
        if self.graph.position_weighted:
            names.add("position_weights")
        self.pool = []
        for _ in range(self.replay_blocks):
            inputs = {}
            for name in names:
                value = self.graph.inputs[name]
                dtype = torch.float32 if value.dtype == "fp32" else torch.bfloat16
                inputs[name] = self.worker.alloc_tensor(value.shape, dtype)
            self.pool.append(inputs)
        self.restore()
        if self.background or self.overlap_sampling:
            self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="orthrus-learner")

    def upload_new(self, value):
        return self.worker.alloc_tensor(tuple(value.shape), value.dtype, init=value.contiguous())

    def load_frozen_attention(self, directory):
        if not getattr(self.graph, "frozen_attention", ()):
            return
        with safe_open(directory / "rank0.safetensors", framework="pt", device="cpu") as left, safe_open(
                directory / "rank1.safetensors", framework="pt", device="cpu") as right:
            for parameter in self.graph.frozen_attention:
                value = read_raw_parameter(parameter, (left, right))
                if parameter.offset_norm:
                    value = 1 + value.float()
                if parameter.name in self.shared:
                    self.worker.copy_to(self.shared[parameter.name].data_ptr, value.data_ptr(), value.nbytes)
                else:
                    self.shared[parameter.name] = self.upload_new(value)

    def upload(self, key, value, offset=0):
        value = value.contiguous()
        self.worker.copy_to(self.inputs[key].data_ptr, value.data_ptr(), value.nbytes, dst_offset=offset)

    def read(self, rank, source, dest, offset=0):
        self.runner._worker_call("copy_from", dest.data_ptr(), source.shards[rank].data_ptr,
                                 dest.nbytes, src_offset=offset, worker_id=rank)

    def restore(self):
        if self.queued_update is not None or self.pending_update is not None:
            raise RuntimeError("restore requires an idle learner")
        self.runner.suffix = self.original
        self.optimizer.steps = self.version = 0
        if self.checkpoint is not None:
            restore(self.optimizer, self, self.checkpoint, self.head_identity)
        else:
            self.optimizer.index = 0
            self.worker.copy_to(self.optimizer.state[0].data_ptr, self.initial_master.data_ptr(),
                                self.initial_master.nbytes)
            for tensor in (*self.optimizer.state[1:], *self.optimizer.candidate):
                self.optimizer.run(self.optimizer.programs.zero, tensor)
            self.optimizer.render(0, self.optimizer.state[0])
        self.restore_training_views()
        # Each experiment starts from the original inference banks. The optimizer
        # either restores the corresponding checkpoint or uses their exact values.
        self.runner.suffix = self.original
        self.feedback = None
        self.replay.clear()
        self.rounds = 0
        self.scheduled_updates = 0
        self._audit_claimed = False
        self.completed_version = self.published_version = self.version

    def prepare_batch(self):
        if self.pending_evaluation is not None:
            if self.pending_evaluation not in {"initial", "current"}:
                raise ValueError("evaluation view must be initial or current")
            if self.background or self.pending_update is not None or self.queued_update is not None:
                raise RuntimeError("interleaved evaluation requires synchronous learning")
        if self.overlap_sampling and (self.pending_drain or self.pending_reset or self.pending_head is not None):
            self.flush_updates()
        self.collect_update(wait=self.pending_drain or self.pending_reset or self.pending_head is not None)
        self.pending_drain = False
        if self.pending_head is not None:
            self.load_head(self.pending_head)
            self.pending_head = None
        if self.pending_reset:
            self.restore()
            self.pending_reset = False
        if self.pending_evaluation is not None:
            # 两组 bank 已常驻；只在 runner 线程切换指针，不复制权重或重置 Adam。
            self.evaluation_paused = self.pending_evaluation == "initial"
            self.runner.suffix = (self.original if self.evaluation_paused
                                  or self.published_version == self.initial_step else self.updated)
            self.pending_evaluation = None

    def load_head(self, directory):
        """Reload a tested start between benchmark phases, with no learner enabled."""
        if self.stride is not None or self.checkpoint is not None:
            raise RuntimeError("head switching requires a disabled learner and fresh Adam")
        head = checkpoint_manifest(directory, self.runner.settings.model_root)
        if head["source_head_contract"] != self.runner.head["source_head_contract"]:
            raise ValueError("the new head must use the same draft contract")
        readers = [rank_weights(directory / f"rank{rank}.safetensors") for rank in range(2)]
        for packed, target, first, second in zip(self.packed, self.original, *readers, strict=True):
            for rank, source in enumerate((first, second)):
                if packed is None:
                    value = source.contiguous()
                else:
                    value = packed[rank]
                    value.copy_(source)
                self.runner._worker_call("copy_to", target.shards[rank].data_ptr, value.data_ptr(),
                                         value.nbytes, worker_id=rank)
        self.runner.head_directory = directory
        self.runner.head = head
        self.initial_master = master_from_shards(self.optimizer.layout, directory)
        self.load_frozen_attention(directory)
        self.restore()

    def update_limit_reached(self):
        return self.max_updates is not None and self.completed_version - self.initial_step >= self.max_updates

    def update_interval(self):
        if self.stride is None:
            return None
        if (self.warm_update_steps
                and self.completed_version - self.initial_step < self.warm_update_steps):
            return self.warm_update_stride
        return self.stride

    def feedback_index(self, active):
        if (self.stride is None or self.pending_update is not None or self.queued_update is not None
                or self.update_limit_reached()):
            return None
        interval = self.update_interval()
        if interval < self.replay_blocks * active:
            raise ValueError("space replay blocks at least one draft batch apart")
        start = self.rounds % interval
        # Capture at most one verified block from each batch, spread over the stride.
        for block in range(1, self.replay_blocks + 1):
            index = block * interval // self.replay_blocks - 1 - start
            if 0 <= index < active:
                return index
        return None

    def capture_gdn_history(self, conv, recurrent, slot):
        layers = self.layers[:-1]
        if not layers:
            return
        shared = self.peer_transfer is not None
        if shared:
            from .tp2_grouped_publication import gather_grouped_history

            destinations = tuple(self.inputs[f"l{layer}_recurrent_history"] for layer in layers)
            gather_grouped_history(self.worker, self.peer_transfer, self.updated,
                                   (recurrent, *destinations), slot, self.config)
        for layer in layers:
            item = slot * 48 + layer - layer // 4
            if self.gdn_feedback is None:
                conv_parts = torch.empty((2, 4, 5120), dtype=torch.bfloat16)
                joined = recurrent_parts = None
            else:
                conv_parts, joined, recurrent_parts = self.gdn_feedback
            for rank, part in enumerate(conv_parts):
                self.read(rank, conv, part, item * part.nbytes)
            # Local GDN layout is [Q, K, V] on each rank. Merge like groups first.
            groups = [part.split((1024, 1024, 3072), dim=1) for part in conv_parts]
            joined = torch.cat([groups[rank][group] for group in range(3) for rank in range(2)], dim=1, out=joined)
            self.upload(f"l{layer}_conv_history", joined)
            if shared:
                continue
            recurrent_name = f"l{layer}_recurrent_history"
            if recurrent_parts is None:
                for rank in range(2):
                    part = torch.empty((3072, 128), dtype=torch.float32)
                    self.read(rank, recurrent, part, item * part.nbytes)
                    self.upload(recurrent_name, part, rank * part.nbytes)
            else:
                for rank, part in enumerate(recurrent_parts):
                    self.read(rank, recurrent, part, item * part.nbytes)
                self.upload(recurrent_name, recurrent_parts)

    def capture_history(self, slot, position, width, candidates, table, cos, sin):
        if self.feedback is not None:
            raise RuntimeError("the previous feedback block is still active")
        if width > self.training_rows:
            raise ValueError("the logical draft block exceeds the physical training rows")
        started = time.monotonic_ns()
        self.inputs = self.pool[len(self.replay)]
        self.feedback = dict(position=position, width=width, candidates=candidates, valid=0,
                             complete=False, inputs=self.inputs, first_rejection=None, capture_round=self.rounds)
        self.upload("cos", cos if self.training_rows == BLOCK else cos[:self.training_rows])
        self.upload("sin", sin if self.training_rows == BLOCK else sin[:self.training_rows])
        conv, recurrent, key, value = self.runner.resident[:4]
        self.capture_gdn_history(conv, recurrent, slot)
        page_size, pages = key.shape[-2], key.shape[-3]
        used_pages = table[:(position + page_size - 1) // page_size].tolist()
        if any(not 0 <= page < pages for page in used_pages):
            raise RuntimeError("the feedback history contains an invalid target page")
        if self.device_feedback:
            self.history_table.copy_(table)
            self.runner._worker_call("run", self.history_program, key, value, self.history_table,
                                     self.inputs["l63_history_key"], self.inputs["l63_history_value"],
                                     position, config=self.runner.runconfig)
        elif self.gather_feedback:
            self.history_table.copy_(table)
            self.runner._worker_call("run", self.history_program, key, value, self.history_table,
                                     *self.history_output, position, config=self.runner.runconfig)
            for name, source, host in zip(("key", "value"), self.history_output, self.history_host, strict=True):
                for rank in range(2):
                    self.read(rank, source, host[rank * 2:rank * 2 + 2])
                end = (position + 15) // 16 * 16
                host[:, position:end].zero_()
                self.upload(f"l63_history_{name}", host)
        else:
            for name, source in (("key", key), ("value", value)):
                history = torch.zeros((4, self.context, 256), dtype=torch.bfloat16)
                for rank in range(2):
                    for head in range(2):
                        for i, page in enumerate(used_pages):
                            start = i * page_size
                            count = min(position - start, page_size)
                            src = ((15 * 2 + head) * pages + page) * page_size * 256 * 2
                            self.read(rank, source, history[rank * 2 + head, start:start + count], src)
                self.upload(f"l63_history_{name}", history)
        self.runner.spec_stats["feedback_ns"] += time.monotonic_ns() - started

    def capture_hidden(self, buffer):
        started = time.monotonic_ns()
        # serving 仍保留每请求 32 行 ABI，学习器只接收自己的有效物理前缀。
        hidden = self.feedback_hidden if self.training_rows == BLOCK else self.feedback_hidden[:self.training_rows]
        self.read(0, buffer, hidden)
        self.upload("hidden", hidden)
        self.runner.spec_stats["feedback_ns"] += time.monotonic_ns() - started

    def capture_request(self, slot):
        if self.teacher_targets == "greedy" and slot.request.sampling.temperature != 0:
            raise ValueError("greedy teacher targets require deterministic target generation")

    def capture_logits(self, logits, first_row):
        if not self.audit_replay or self._audit_claimed:
            return
        if self.version != self.initial_step:
            raise RuntimeError("the replay audit must capture the unchanged initial head")
        parts = [torch.empty((BLOCK, TP_VOCAB), dtype=torch.bfloat16) for _ in range(2)]
        for rank, part in enumerate(parts):
            self.read(rank, logits, part, first_row * TP_VOCAB * 2)
        self.feedback["served_logits"] = torch.cat(parts, dim=-1)
        self._audit_claimed = True

    def observe_native(self, slots, outputs):
        pass

    def observe_verification(self, slot, offset, accepted, rejected, *, selected):
        # 只记录被采集的原始 draft 块。延迟 teacher 后续遇到的拒绝属于另一个块。
        state = self.feedback
        if not selected or state is None or not rejected:
            return
        if slot.position - offset != state["position"] or state.get("first_rejection") is not None:
            raise RuntimeError("rejection metadata must belong to the captured draft block")
        state["first_rejection"] = offset + accepted

    def observe_teacher(self, slot, batch_slot, emitted, previous, offset, count, *, final, selected):
        if selected and self.feedback is not None and not self.feedback["complete"]:
            delivered, stopped = served_prefix(slot.request, len(previous), emitted)
            extra = {"target_ids": delivered} if self.teacher_targets == "greedy" else {}
            self.capture_teacher(batch_slot, offset, min(count, len(delivered)), final=final or stopped, **extra)

    def capture_teacher(self, batch_slot, offset, count, *, final, source_row=0, target_ids=None):
        started = time.monotonic_ns()
        state = self.feedback
        if offset < state["candidates"]:
            if offset != state["valid"] or state["complete"]:
                raise RuntimeError("feedback teacher rows must be a fresh contiguous verified prefix")
            count = min(count, state["candidates"] - offset)
            # Keep the registered teacher buffers at four rows, even when the
            # verifier retained an eight-row prefix for the selected request.
            for start in range(0, count, VERIFY_ROWS):
                size = min(count - start, VERIFY_ROWS)
                ids = None if target_ids is None else target_ids[start:start + size]
                self.store_teacher_rows(batch_slot, offset + start, size, source_row + start, ids)
            state["valid"] += count
        state["complete"] = final
        self.runner.spec_stats["feedback_ns"] += time.monotonic_ns() - started

    def store_teacher_rows(self, batch_slot, offset, count, source_row, target_ids):
        teacher = self.feedback_teacher[:count]
        if self.teacher_targets == "greedy":
            if (target_ids is None or len(target_ids) < count or not 1 <= count <= VERIFY_ROWS
                    or any(type(t) is not int or not 0 <= t < 2 * TP_VOCAB for t in target_ids[:count])):
                raise ValueError("greedy feedback requires one verified vocabulary ID per fresh row")
            # 用已提交的 AR greedy token 做硬监督；有限负值使现有 KL 核等价于交叉熵。
            # 不读取全词表教师分片，也不修改验证 logits 或持久 cache。
            teacher.fill_(-10000.)
            teacher[torch.arange(count), list(target_ids[:count])] = 0.
        else:
            layout = self.runner._last_layout
            source = self.runner.outputs[layout["output_key"]][1]
            stride = layout.get("logit_stride", VERIFY_ROWS)
            first = stride * batch_slot + source_row
            if self.teacher_transfer is not None and count >= 2:
                if (count > VERIFY_ROWS or not 0 <= first <= source.shape[-2] - count
                        or not 0 <= offset <= self.training_rows - count):
                    raise ValueError("teacher rows exceed the verifier or learner buffer")
                self.runner._worker_call("run", self.teacher_transfer, *source.shards, self.inputs["teacher"],
                                         first, offset, count, config=self.config)
                return
            parts = [self.feedback_teacher_parts[rank, :count] for rank in range(2)]
            for rank in range(2):
                self.read(rank, source, parts[rank], first * TP_VOCAB * 2)
            torch.cat(parts, dim=-1, out=teacher)
            if self.teacher_temperature != 1 and not self.device_teacher_scaling:
                # 保留原 FP32 缩放/BF16 舍入，并放回已登记的上传缓冲。
                teacher.copy_(self.training_teacher(teacher))
        self.upload("teacher", teacher, offset * 2 * TP_VOCAB * teacher.element_size())
        if self.device_teacher_scaling:
            from pypto.runtime.task_interface import DataType
            # 只缩放刚上传的私有行，旧反馈和 target logits 不变。
            # 非有限值仍由训练 loss/梯度检查在 Adam 和发布前拒绝。
            view = self.inputs["teacher"].buffer.tensor((count, 2 * TP_VOCAB), DataType.BFLOAT16,
                byte_offset=offset * 2 * TP_VOCAB * teacher.element_size())
            self.worker.run(self.teacher_scale_programs[count], view, view, view, config=self.config)

    def training_teacher(self, logits):
        # Only the learner's targets change. Verification continues to use the
        # original target logits and the request's generation temperature.
        if self.teacher_temperature == 1:
            return logits
        result = (logits.float() / self.teacher_temperature).to(logits.dtype)
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("nonfinite sharpened teacher logits")
        return result

    def take_feedback(self):
        if self.feedback is not None:
            state, self.feedback = self.feedback, None
            if not state["complete"] or not 1 <= state["valid"] <= state["candidates"]:
                raise RuntimeError("an update requires verified feedback")
            if getattr(self, "position_weighting", "uniform") != "uniform":
                from .verification_weights import rejection_weights
                started = time.monotonic_ns()
                weights, total = rejection_weights(state["valid"], state.get("first_rejection"),
                                                    mode=self.position_weighting)
                self.inputs = state["inputs"]
                self.upload("position_weights", torch.tensor(weights, dtype=torch.float32)[:, None].repeat(1, 8))
                state["supervision_weight"] = total
                self.runner.spec_stats["feedback_ns"] += time.monotonic_ns() - started
            return state

    def ready_for_update(self):
        if not self.replay:
            if self.overlap_sampling:
                return False
            raise RuntimeError("no verified feedback for the update")
        return True

    def finish_batch(self, active):
        if self.stride is None or self.update_limit_reached():
            return
        state = self.take_feedback()
        if state is not None:
            self.replay.append(state)
        previous = self.rounds
        interval = self.update_interval()
        self.rounds += active
        if previous // interval == self.rounds // interval:
            return
        self.scheduled_updates += 1
        if self.pending_update is not None or self.queued_update is not None:
            self.runner.spec_stats["busy_updates"] += 1
            return
        if not self.ready_for_update():
            self.runner.spec_stats["feedback_skips"] += 1
            return
        replay, self.replay = self.replay, []
        if self.overlap_sampling:
            self.queued_update = (replay, self.rounds, interval)
        elif self.executor is None:
            self.commit_scheduled(self.train_scheduled(replay, self.rounds, interval))
        else:
            self.pending_update = self.executor.submit(self.train_scheduled, replay, self.rounds, interval)

    def launch_sampling_update(self, *, stage="sampling"):
        if self.queued_update is not None:
            if self.pending_update is not None or self.executor is None:
                raise RuntimeError("invalid colocated update handoff")
            args, self.queued_update = self.queued_update, None
            self.pending_update = self.executor.submit(self.train_queued, args, stage, self.rounds)

    def train_queued(self, args, stage, launch_round):
        result = self.train_scheduled(*args)
        for step in result if isinstance(result, list) else [result]:
            step.update(launch_stage=stage, launch_round=launch_round)
        return result

    def before_device(self):
        # 主线程只在 CPU 采样期间让出设备；所有后续设备调用都先等待学习结束。
        if self.overlap_sampling:
            started = time.monotonic_ns() if self.pending_update is not None else None
            self.collect_update(wait=True)
            if started is not None:
                self.runner.spec_stats["sampling_update_wait_ns"] += time.monotonic_ns() - started

    def flush_updates(self):
        self.launch_sampling_update(stage="boundary")
        self.collect_update(wait=True)

    def train_scheduled(self, replay, round_number, interval):
        results = []
        for step in range(self.inner_steps):
            # 固定已验证的 teacher/history，每一步用新的参数重新前向、反向。
            # served logits 只对应首次重放，后续步骤不能拿旧 logits 校验新 head。
            inputs = replay if step == 0 else [{k: v for k, v in item.items() if k != "served_logits"}
                                               for item in replay]
            result = self.train(inputs, round_number)
            result.update(interval=interval)
            if self.inner_steps > 1:
                result.update(inner_step=step + 1, inner_steps=self.inner_steps)
            results.append(result)
        return results[0] if self.inner_steps == 1 else results

    def train(self, replay, round_number):
        started = time.monotonic_ns()
        single_block = len(replay) == 1
        if single_block:
            gradients = self.optimizer.single_block_gradients()
        else:
            self.optimizer.zero_grad()
            gradients = self.optimizer.gradients
        supervised = sum(item["valid"] for item in replay)
        normalizer = sum(item.get("supervision_weight", tv_supervision_weight(item["valid"], self.focus_weight))
                         for item in replay)
        loss = 0.0
        audits = []
        common = self.shared | self.training_tensors()
        for item in replay:
            self.workspace.run(common | item["inputs"], past=item["position"], width=item["width"],
                               valid=item["valid"], normalizer=normalizer, gradients=gradients)
            if "served_logits" in item:
                valid = item["valid"]
                served = item["served_logits"][:valid].float()
                replayed = self.read_training_rows(self.workspace.values[self.graph.logits.name], valid)
                teacher = self.read_training_rows(item["inputs"]["teacher"], valid)
                p = teacher.softmax(-1)
                q = replayed.softmax(-1)
                audits.append(dict(
                    rows=valid, max_abs=(served - replayed).abs().max().item(),
                    relative_l2=((served - replayed).norm() / served.norm().clamp_min(1e-12)).item(),
                    served_replay_tv=(served.softmax(-1) - q).abs().sum(-1).mul(.5).mean().item(),
                    top1_agreement=(served.argmax(-1) == replayed.argmax(-1)).float().mean().item(),
                    teacher_tv_before=(p - q).abs().sum(-1).mul(.5).mean().item()))
            if not single_block:
                self.optimizer.accumulate()
            self.worker.run(self.loss_program, self.workspace.values[self.graph.losses.name],
                            self.loss, config=self.config)
            self.worker.copy_from(self.loss_host.data_ptr(), self.loss.data_ptr, self.loss_host.nbytes)
            loss += self.loss_host[0, 0].item()
        if not isfinite(loss):
            raise FloatingPointError("nonfinite TP2 online loss")
        learning_rate = self.step_learning_rate()
        result = self.optimizer.step(self, learning_rate)
        if audits:
            # Diagnostic only: a second replay reads the updated execution bank.
            # It does not accumulate gradients or advance Adam a second time.
            after = 0.0
            common = self.shared | self.training_tensors()
            audit_index = 0
            for item in replay:
                self.workspace.run(common | item["inputs"], past=item["position"], width=item["width"],
                                   valid=item["valid"], normalizer=normalizer, gradients=self.optimizer.gradients)
                self.worker.run(self.loss_program, self.workspace.values[self.graph.losses.name],
                                self.loss, config=self.config)
                self.worker.copy_from(self.loss_host.data_ptr(), self.loss.data_ptr, self.loss_host.nbytes)
                after += self.loss_host[0, 0].item()
                if "served_logits" in item:
                    valid = item["valid"]
                    teacher = self.read_training_rows(item["inputs"]["teacher"], valid).softmax(-1)
                    learned = self.read_training_rows(self.workspace.values[self.graph.logits.name], valid).softmax(-1)
                    audits[audit_index]["teacher_tv_after"] = (teacher - learned).abs().sum(-1).mul(.5).mean().item()
                    audit_index += 1
            for audit in audits:
                audit.update(batch_loss_before=loss, batch_loss_after=after)
        elapsed = time.monotonic_ns() - started
        return dict(round=round_number, loss=loss, supervised=supervised, feedback_blocks=len(replay),
                    feedback_age_rounds=[round_number - item.get("capture_round", round_number) for item in replay],
                    full_feedback_blocks=sum(item.get("full_feedback", False) for item in replay),
                    first_rejections=[item.get("first_rejection") for item in replay],
                    supervision_weight=normalizer, replay_audits=audits, learning_rate=learning_rate,
                    update_ns=elapsed, **result, **self.pack_stats)

    def step_learning_rate(self):
        if not self.warmup_updates and self.lr_schedule == "constant":
            return self.learning_rate
        step, warmup = self.optimizer.steps + 1, max(1, self.warmup_updates)
        if step <= warmup:
            return self.learning_rate * step / warmup
        factor = (warmup / step)**.5 if self.lr_schedule == "inverse_sqrt" else 1.
        return self.learning_rate * factor

    def read_training_rows(self, source, valid):
        host = torch.empty((valid, 2 * TP_VOCAB), dtype=torch.bfloat16)
        self.worker.copy_from(host.data_ptr(), source.data_ptr, host.nbytes)
        result = host.float()
        if not bool(torch.isfinite(result).all()):
            raise FloatingPointError("nonfinite diagnostic replay rows")
        return result

    def publish_flat(self, layout, buffers, *, expected_version):
        # The optimizer calls this before advancing its master. Leave the
        # serving workers alone here, including during background training.
        if self.version != expected_version:
            raise RuntimeError("stale TP2 head update")
        layout, buffers = self.publication_inputs(layout, buffers)
        next_version = expected_version + 1
        if (next_version - self.initial_step) % self.publish_every:
            self.pack_stats = dict(publish_read_ns=0, publish_pack_ns=0)
            self.version = next_version
            return
        started = time.monotonic_ns()
        # SuffixOptimizer checked the candidate FP32 master's norm before
        # rendering, so BF16 conversion cannot overflow a checked parameter.
        if self.publication is not None:
            destinations = (self.publication_buffers[self.optimizer.index]
                            if getattr(self, "publication_reuses_execution", False) else self.publication_buffers)
            self.publication.run(self.worker, layout, *buffers, destinations)
            local_banks = ()
            if self.local_copy is not None:
                local_banks = self.local_publication_banks
                self.stage_local_publication(layout, buffers[0], destinations)
            readback = dict(local_banks=local_banks)
            if self.peer_transfer is not None:
                self.stage_peer_publication(layout, buffers[0], destinations)
                readback["peer_banks"] = self.peer_banks
            packed_done = time.monotonic_ns()
            self.publication.readback(self.worker, layout, buffers, destinations,
                                      self.packed, (self.ordinary, self.special), **readback)
            self.pack_stats = dict(publish_read_ns=time.monotonic_ns() - packed_done,
                                   publish_pack_ns=packed_done - started)
        else:
            for host, device in zip((self.ordinary, self.special), buffers, strict=True):
                self.worker.copy_from(host.data_ptr(), device.data_ptr, host.nbytes)
            read_done = time.monotonic_ns()
            pack_execution(layout, self.ordinary, self.special, self.packed)
            self.pack_stats = dict(publish_read_ns=read_done - started,
                                   publish_pack_ns=time.monotonic_ns() - read_done)
        self.version = next_version

    @property
    def local_publication_banks(self):
        return self.local_banks + tuple(dict.fromkeys(bank for bank, *_ in self.local_rows))

    def stage_local_publication(self, layout, ordinary, destinations):
        from pypto.runtime.task_interface import DataType

        if self.runner.suffix is self.updated:
            raise RuntimeError("rank-local publication requires an inactive serving bank")
        sources = self.publication.sources(layout, ordinary, destinations)
        arguments = []
        for bank in self.local_banks:
            base, offset = sources[bank]
            if base == ordinary.data_ptr:
                storage = ordinary
            elif len(self.layers) == 1:
                storage = destinations[bank]
            elif self.publication_reuses_execution:
                storage = self.optimizer.execution[self.optimizer.index][0]
            else:
                storage = destinations[bank].tensor
            if storage.data_ptr != base:
                raise RuntimeError("publication allocation changed")
            shape = SHAPES[bank][0]
            source = storage.buffer.tensor(shape, DataType.BFLOAT16, byte_offset=offset)
            arguments.extend((source, self.updated[bank].shards[0]))
        for bank, shape, source_offset, target_offset in self.local_rows:
            dest = self.updated[bank].shards[0]
            source = ordinary.buffer.tensor(shape, DataType.BFLOAT16, byte_offset=source_offset)
            target = dest.buffer.tensor(shape, DataType.BFLOAT16, byte_offset=target_offset)
            arguments.extend((source, target))
        self.worker.run(self.local_copy, *arguments, config=self.config)

    @property
    def peer_banks(self):
        if self.peer_transfer is None:
            return ()
        from .tp2_grouped_publication import ATTENTION_BANKS, BANKS

        return ATTENTION_BANKS if len(self.layers) == 1 else BANKS

    def stage_peer_publication(self, layout, ordinary, destinations):
        from .tp2_grouped_publication import (
            ATTENTION_BANKS, stage_attention_publication, stage_grouped_publication,
        )

        if self.runner.suffix is self.updated:
            raise RuntimeError("peer publication requires an inactive serving bank")
        sources = self.publication.sources(layout, ordinary, destinations)
        attention = []
        for bank in ATTENTION_BANKS:
            base, offset = sources[bank]
            if base == ordinary.data_ptr:
                source = ordinary
            elif len(self.layers) == 1:
                source = destinations[bank]
            elif self.publication_reuses_execution:
                source = self.optimizer.execution[self.optimizer.index][0]
            else:
                source = destinations[bank].tensor
            if source.data_ptr != base:
                raise RuntimeError("publication allocation changed")
            elements = prod(SHAPES[bank][0])
            attention.append((source, self.updated[bank].shards[1], offset + elements * 2))
        if len(self.layers) == 1:
            stage_attention_publication(self.worker, self.peer_transfer, attention, self.config)
            return
        z_target = self.updated[1].shards[1]
        regions = [(prod(shape), ordinary, z_target, offset + prod(shape) * 2, target_offset)
                   for _, shape, offset, target_offset in self.local_rows]
        for bank in (0, 2):
            (rows, columns), dtype = SHAPES[bank]
            if rows % 3 or dtype != torch.bfloat16:
                raise RuntimeError("peer publication expects three BF16 matrix slices")
            elements = rows // 3 * columns
            part_bytes = elements * dtype.itemsize
            base, offset = sources[bank]
            source = (self.optimizer.execution[self.optimizer.index][0] if self.publication_reuses_execution
                      else destinations[bank].tensor)
            if source.data_ptr != base:
                raise RuntimeError("publication allocation changed")
            target = self.updated[bank].shards[1]
            regions.extend((elements, source, target, offset + (3 + layer) * part_bytes, layer * part_bytes)
                           for layer in range(3))
        history = (self.runner.resident[1], *(self.inputs[f"l{layer}_recurrent_history"]
                                              for layer in self.layers[:-1]))
        stage_grouped_publication(self.worker, self.peer_transfer, regions, attention, history, self.config)

    def collect_update(self, *, wait=False):
        future = self.pending_update
        if future is not None and (wait or future.done()):
            self.pending_update = None
            try:
                result = future.result()
            except BaseException as error:
                self.runner._terminal_device_error = repr(error)
                raise
            self.commit_scheduled(result)

    def commit_scheduled(self, result):
        if isinstance(result, list):
            expected = list(range(self.completed_version + 1, self.completed_version + len(result) + 1))
            if len(result) != self.inner_steps or [step["version"] for step in result] != expected:
                raise RuntimeError("incomplete or out-of-order TP2 update group")
            for step in result:
                self.commit_update(step)
        else:
            self.commit_update(result)

    def commit_update(self, result):
        if result["version"] != self.completed_version + 1:
            raise RuntimeError("out-of-order TP2 update")
        self.completed_version = result["version"]
        result.update(publish_upload_ns=0, published_at_round=None)
        if (self.completed_version - self.initial_step) % self.publish_every == 0:
            # Both ranks are idle at this boundary and see the new version together.
            started = time.monotonic_ns()
            local_banks = self.local_publication_banks if self.local_copy is not None else ()
            peer_banks = self.peer_banks
            for bank, (target, host) in enumerate(zip(self.updated, self.packed, strict=True)):
                if host is None or bank in peer_banks:
                    continue
                first_rank = int(bank in local_banks)
                for rank in range(first_rank, 2):
                    value = host[rank]
                    self.runner._worker_call("copy_to", target.shards[rank].data_ptr, value.data_ptr(),
                                             value.nbytes, worker_id=rank)
            self.runner.suffix = self.updated
            self.published_version = self.completed_version
            result["published_at_round"] = self.rounds
            result["publish_upload_ns"] = time.monotonic_ns() - started
            self.runner.spec_stats["publications"] += 1
        result["publish_ns"] = sum(result[f"publish_{phase}_ns"] for phase in ("read", "pack", "upload"))
        self.runner.spec_stats["updates"] += 1
        for name in ("update_ns", "publish_ns", "publish_read_ns", "publish_pack_ns", "publish_upload_ns"):
            self.runner.spec_stats[name] += result[name]
        self.records.append(result)

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        self.queued_update = None
        if self.worker is not None:
            if not self.colocated:
                self.worker.close()
            self.worker = None
