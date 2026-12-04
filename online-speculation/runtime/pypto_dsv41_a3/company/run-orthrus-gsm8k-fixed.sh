#!/usr/bin/env bash
# Paired GSM8K study on the YunDao 0.0.2 image using the validated smoke fixes.
set -eo pipefail

app=${ORTHRUS_APP_ROOT:-/opt/orthrus-a3}
python=${ORTHRUS_PYTHON:-/opt/pypto/venv/bin/python}
root=${ORTHRUS_RUN_ROOT:-/home/work/wangzili/orthrus-gsm8k}
raw=${GSM8K_SOURCE:-/home/work/datasets/gsm8k}
checkpoint=${CHECKPOINT:-/home/work/models/DeepSeek-V4.1-Flash-w8a8}
head=${HEAD_DIR:-$root/initialized-head-k16}
base=${1:-$root/smoke.JiGcCz/graphs-has1hcgs}
devices=${TASK_DEVICE:-${DEVICES:-}}
: "${devices:?TASK_DEVICE or DEVICES must list the 16 allocated cards}"

train_count=${GSM8K_TRAIN_COUNT:-256}
heldout_count=${GSM8K_HELDOUT_COUNT:-64}
tokens=${GSM8K_TOKENS:-64}
update_every=${GSM8K_UPDATE_EVERY:-16}
last_layers=${GSM8K_LAST_LAYERS:-1}
adam_readback=${GSM8K_ADAM_READBACK:-image}
verify_width=${GSM8K_VERIFY_WIDTH:-8}
teacher_readback=${GSM8K_TEACHER_READBACK:-image}
draft_staging=${GSM8K_DRAFT_STAGING:-image}
case "$draft_staging" in
  image|direct) ;;
  *) echo "GSM8K_ERROR GSM8K_DRAFT_STAGING must be image or direct" >&2; exit 2 ;;
esac
case "$teacher_readback" in
  image|registered) ;;
  *) echo "GSM8K_ERROR GSM8K_TEACHER_READBACK must be image or registered" >&2; exit 2 ;;
esac
case "$adam_readback" in
  image|packed) ;;
  *) echo "GSM8K_ERROR GSM8K_ADAM_READBACK must be image or packed" >&2; exit 2 ;;
esac
case "$adam_readback" in
  image|packed) ;;
  *) echo "GSM8K_ERROR GSM8K_ADAM_READBACK must be image or packed"; exit 2 ;;
esac

if [[ -z "${ORTHRUS_PYTHON:-}" ]]; then
  source /opt/pypto/bin/pypto-activate.sh
fi
set -u
export PYTHONUNBUFFERED=1

scripts="$app/study/online-speculation/scripts"
for file in "$checkpoint/config.json" "$checkpoint/tokenizer.json" "$head/manifest.json" \
    "$raw/train.jsonl" "$raw/test.jsonl" "$base/prefill/a3_manifest.json" "$base/decode/a3_manifest.json"; do
  if [[ ! -r "$file" ]]; then
    echo "GSM8K_ERROR missing=$file" >&2
    exit 2
  fi
done

mkdir -p "$root"
run=$(mktemp -d "$root/gsm8k.XXXXXX")
work=$(mktemp -d /tmp/orthrus-gsm8k.XXXXXX)
trap 'rm -rf -- "$work"' EXIT
echo "GSM8K_RUN $run"
echo "GSM8K_CONFIG last_layers=$last_layers adam_readback=$adam_readback update_every=$update_every verify_width=$verify_width teacher_rows=7 teacher_readback=$teacher_readback draft_staging=$draft_staging"
export PYPTO_LIB_ROOT="$work/pypto-lib"
mkdir "$PYPTO_LIB_ROOT" "$work/graphs" "$work/serving"
cp -a "$app/pypto-lib/." "$PYPTO_LIB_ROOT/"
cp -a "$app/DeepSeek-V4.1-Flash-A3/pypto-serving-deepseek-v4.1-flash-a3" "$work/serving/"
base=$(cd -- "$base" && pwd -P)
ln -s "$base/prefill" "$work/graphs/prefill"
ln -s "$base/decode" "$work/graphs/decode"

# These source changes already run on the versioned Lib and Serving branch.
if [[ "$teacher_readback" == registered ]]; then
  (
    cd "$work"
    git apply --no-index - <<'TEACHER_PATCH'
diff --git a/pypto-lib/models/deepseek_v4_1_flash_a3/orthrus_draft/online/loss.py b/pypto-lib/models/deepseek_v4_1_flash_a3/orthrus_draft/online/loss.py
index f6874e4..85d9bb9 100644
--- a/pypto-lib/models/deepseek_v4_1_flash_a3/orthrus_draft/online/loss.py
+++ b/pypto-lib/models/deepseek_v4_1_flash_a3/orthrus_draft/online/loss.py
@@ -67,15 +67,29 @@ class PackedTeacherRows:

     student: object
     chunks: list = field(default_factory=list)
+    buffer: object = field(default=None, kw_only=True)

     @property
     def remaining(self):
         return self.student.rows - sum(len(rows) for rows in self.chunks)

+    def destination(self, maximum=None):
+        remaining = self.remaining
+        count = remaining if maximum is None else min(maximum, remaining)
+        if self.buffer is None:
+            return count
+        offset = self.student.rows - remaining
+        return self.buffer[offset:offset + count]
+
     def append(self, position, values):
         remaining = self.remaining
         if position != self.student.position + self.student.rows - remaining or not 1 <= len(values) <= remaining:
             raise ValueError("Packed teacher rows must extend the captured draft's committed prefix")
+        if self.buffer is not None:
+            destination = self.destination(len(values))
+            if destination.data_ptr() != values.data_ptr():
+                destination.copy_(values)
+            values = destination
         self.chunks.append(values)

     def logits(self, *, finished=False):
@@ -83,6 +97,8 @@ class PackedTeacherRows:

         if not self.chunks or self.remaining and not finished:
             return None
+        if self.buffer is not None:
+            return self.buffer[:self.student.rows - self.remaining]
         if len(self.chunks) == 1:
             return self.chunks[0]
         return torch.cat(self.chunks, dim=0)
diff --git a/pypto-lib/models/deepseek_v4_1_flash_a3/packed.py b/pypto-lib/models/deepseek_v4_1_flash_a3/packed.py
index 1a76e72..ed09956 100644
--- a/pypto-lib/models/deepseek_v4_1_flash_a3/packed.py
+++ b/pypto-lib/models/deepseek_v4_1_flash_a3/packed.py
@@ -175,7 +175,7 @@ class PackedSession:
         return result

     def verify_batch(self, queries, *, teacher=None):
-        """Verify blocks and replace each teacher row limit (or None) with committed logits."""
+        """Verify blocks and return committed logits to provided teacher buffers or row limits."""
         self._ready()
         inputs = [(handle, (anchor, *candidates)) for handle, anchor, candidates in queries]
         _, groups = self._group_queries(1, inputs, verify=True)
@@ -190,8 +190,12 @@ class PackedSession:
                     consumed = len(results[handle].tokens)
                     if teacher is not None and handle in teacher:
                         limit = teacher[handle]
-                        count = consumed if limit is None else min(consumed, limit)
-                        teacher[handle] = self._read_logits(dp * C.TP_SIZE, row, count)
+                        if isinstance(limit, torch.Tensor):
+                            count = min(consumed, len(limit))
+                            teacher[handle] = self._read_logits(dp * C.TP_SIZE, row, count, out=limit[:count])
+                        else:
+                            count = consumed if limit is None else min(consumed, limit)
+                            teacher[handle] = self._read_logits(dp * C.TP_SIZE, row, count)
                     record.committed += consumed
                     # Cache metadata only exposes the committed prefix. The
                     # C2A ring holds every row of this Verify, including the
@@ -339,14 +343,21 @@ class PackedSession:
             result[handle] = logits.clone()
         return result

-    def _read_logits(self, rank, row, count, *, index=1):
+    def _read_logits(self, rank, row, count, *, index=1, out=None):
         g = self.graphs
         scratch = g.host_io.get("logits")
-        reuse = scratch is not None and count <= len(scratch)
-        logits = scratch[:count] if reuse else torch.empty((count, C.FLASH.vocab_size), dtype=torch.float32)
+        shape = (count, C.FLASH.vocab_size)
+        reuse = out is None and scratch is not None and count <= len(scratch)
+        if out is None:
+            logits = scratch[:count] if reuse else torch.empty(shape, dtype=torch.float32)
+        else:
+            if (out.shape != shape or out.dtype != torch.float32 or out.device.type != "cpu"
+                    or not out.is_contiguous()):
+                raise ValueError("Teacher logits need a contiguous FP32 host buffer")
+            logits = out
         source = g.ranks[index][rank]["logits"]
         g.runtime.copy_from(logits.data_ptr(), source.data_ptr, logits.nbytes,
-                            src_offset=row * logits[0].nbytes, worker_id=rank)
+                            src_offset=row * logits.shape[1] * logits.element_size(), worker_id=rank)
         # A teacher chunk can outlive this dispatch and the next scratch write.
         return logits.clone() if reuse else logits

diff --git a/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/orthrus.py b/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/orthrus.py
index 7ddcf4c..e6120f0 100644
--- a/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/orthrus.py
+++ b/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/orthrus.py
@@ -14,8 +14,6 @@ from dataclasses import asdict, dataclass, field
 from time import perf_counter
 from typing import Callable

-import torch
-

 @dataclass
 class FrozenRequest:
@@ -35,7 +33,7 @@ class FrozenRequest:

 class SpeculativeSession:
     def __init__(self, target, draft, eos_id, chunk_size, verify_width, *, learner=None,
-                 update_every=16, teacher_rows=7, learning_rate=1e-5, warmup_updates=8):
+                 update_every=16, teacher_rows=7, learning_rate=1e-5, warmup_updates=8, teacher_buffer=None):
         self.target = target
         self.draft = draft
         self.eos_id = eos_id
@@ -44,6 +42,7 @@ class SpeculativeSession:
         self.learner = learner
         self.update_every = update_every
         self.teacher_rows = teacher_rows
+        self.teacher_buffer = teacher_buffer
         self.learning_rate = learning_rate
         self.warmup_updates = warmup_updates
         self.rounds = 0
@@ -193,7 +192,7 @@ class SpeculativeSession:
                         from models.deepseek_v4_1_flash_a3.orthrus_draft.online.loss import PackedTeacherRows

                         candidates = self.draft.propose(self.target, handle, anchor, count, capture_rows=capture)
-                        feedback = PackedTeacherRows(self.draft.student)
+                        feedback = PackedTeacherRows(self.draft.student, buffer=self.teacher_buffer)
                     else:
                         candidates = self.draft.propose(self.target, handle, anchor, count)
                     phase_seconds["draft"] += perf_counter() - start
@@ -202,7 +201,7 @@ class SpeculativeSession:
                     start = perf_counter()
                     query = [(handle, anchor, candidates)]
                     if feedback is not None:
-                        teacher = {handle: feedback.remaining}
+                        teacher = {handle: feedback.destination()}
                         reply = self.target.verify_batch(query, teacher=teacher)[handle]
                         teacher = teacher[handle]
                     else:
@@ -216,13 +215,15 @@ class SpeculativeSession:
                     tokens = reply.tokens
                 else:
                     start = perf_counter()
-                    rows = self.target.advance_batch("decode", [(handle, (anchor,))], greedy_ids=feedback is None)
-                    phase_seconds["decode"] += perf_counter() - start
                     if feedback is None:
+                        rows = self.target.advance_batch("decode", [(handle, (anchor,))], greedy_ids=True)
                         tokens = (rows[handle],)
                     else:
-                        tokens = (_greedy(rows[handle]),)
-                        teacher = rows[handle].unsqueeze(0)
+                        # Decode one row and read its teacher logits together with the device-selected token.
+                        limits = {handle: feedback.destination(1)}
+                        reply = self.target.verify_batch([(handle, anchor, ())], teacher=limits)[handle]
+                        tokens, teacher = reply.tokens, limits[handle]
+                    phase_seconds["decode"] += perf_counter() - start
                 before = len(emitted)
                 done = publish(tokens)
                 consumed = len(emitted) - before
@@ -257,9 +258,3 @@ class SpeculativeSession:
         return dict(output_sequences=[dict(request_id=request_id, token_ids=emitted)],
                     speculation=dict(rounds=rounds, proposed=proposed, accepted=accepted),
                     online_updates=updates, phase_seconds=dict(phase_seconds))
-
-
-def _greedy(logits):
-    if not torch.isfinite(logits).all():
-        raise FloatingPointError("Nonfinite A3 target logits")
-    return int(logits.argmax())
diff --git a/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/runtime.py b/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/runtime.py
index b213384..ae70b9d 100644
--- a/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/runtime.py
+++ b/serving/pypto-serving-deepseek-v4.1-flash-a3/serving/runtime.py
@@ -192,6 +192,7 @@ def open_session(settings, *, prepare_only=False):
     engram = HostEngram(checkpoint, tokenizer)
     memory = SimpleNamespace(phase="prepare", sample=lambda: None)
     graph_options = {}
+    teacher_buffer = None
     if extra_program_dirs:
         from models.deepseek_v4_1_flash_a3.orthrus_draft.resident import ResidentDraft, make_draft_input_images

@@ -201,6 +202,12 @@ def open_session(settings, *, prepare_only=False):
         # Allocate the shared mappings before the distributed worker starts.
         graph_options["inherited_host_tensors"] = [staging.images for staging in (inputs, capture)
                                                    if staging is not None]
+        if online_paths:
+            import torch
+
+            teacher_buffer = torch.empty((settings.teacher_rows, model.FLASH.vocab_size),
+                                         dtype=torch.float32).share_memory_()
+            graph_options["inherited_host_tensors"].append(teacher_buffer)
     with open_resident_graphs(
         options, list(settings.devices), weights, engram, memory, metadata,
         prefill_slab_rows=prefill["moe_slab_rows"], extra_program_dirs=extra_program_dirs,
@@ -225,5 +232,6 @@ def open_session(settings, *, prepare_only=False):
                 packed, draft, eos_id, settings.chunk_size, settings.verify_width,
                 learner=learner, update_every=settings.update_every, teacher_rows=settings.teacher_rows,
                 learning_rate=settings.learning_rate, warmup_updates=settings.warmup_updates,
+                teacher_buffer=teacher_buffer,
             )
         yield session
TEACHER_PATCH
  )
fi

"$python" - "$work" "$adam_readback" "$draft_staging" <<'PY_PATCH'
from hashlib import sha256
from pathlib import Path
import sys

work = Path(sys.argv[1])
root = work / "pypto-lib/models/deepseek_v4_1_flash_a3/orthrus_draft"
expected = "fb545da69f42619427b7d1829d51b4d38cf35f7c5401e5eab77ae5993f9f5f7a"
if sha256((root / "forward.py").read_bytes()).hexdigest() != expected:
    sys.exit("FFN_FIX_ERROR expected the Draft source from YunDao image 0.0.2")

def replace_once(text, before, after):
    if text.count(before) != 1:
        sys.exit(f"FFN_FIX_ERROR unexpected source boundary: {before.splitlines()[0]}")
    return text.replace(before,after,1)

f = root / "forward.py"
s = f.read_text()
s = replace_once(s, "    from .. import decode_fwd as native\n","    from .. import decode_fwd as native\n    from ..hc import hc_head\n")
s = replace_once(s, '    tape_routes = tape_shapes["ffn_tape_route_ids"][0]\n',
    '    tape_routes = tape_shapes["ffn_tape_route_ids"][0]\n    layer_tape_rows = 2 * block + block // tp\n')
s = replace_once(s, "    ffn_tape_vectors: pl.Out[pl.Tensor[tape_vectors, pl.BF16]],",
    "    ffn_tape_vectors: pl.InOut[pl.Tensor[tape_vectors, pl.BF16]],")
s = replace_once(s, "    ffn_tape_vectors: pl.Out[pl.Tensor[[ep, *tape_vectors], pl.BF16]],",
    "    ffn_tape_vectors: pl.InOut[pl.Tensor[[ep, *tape_vectors], pl.BF16]],")
s = replace_once(s, "                    h_attention, pre_attention = live_x, live_mix\n",
    """                    h_attention, pre_attention = live_x, live_mix
                if last_layers > 0:
                    if count != 0 and group == ffn_capture_owner and layer >= first_saved_layer:
                        # The MoE and backward read the same resident BF16 rows.
                        start = (layer - first_saved_layer) * layer_tape_rows
                        captured_input = pl.slice(ffn_tape_vectors, [block, hidden], [start, 0])
                        hc_head(h_attention, pre_attention, captured_input)
                        ffn_input = captured_input
""")
s = replace_once(s, "save_ffn(h_attention, pre_attention, ffn_post, ffn_residual, ffn_input, mixed,",
    "save_ffn(h_attention, pre_attention, ffn_post, ffn_residual, mixed,")
f.write_text(s)
f = root / "ffn_tape.py"
s = f.read_text()
s = replace_once(s, "        collapsed: pl.Tensor[[block, hidden], pl.BF16],\n","")
s = replace_once(s, "            saved_vectors[first:first + 1, :] = pl.slice(collapsed, [1, hidden], [row, 0])\n","")
f.write_text(s)

# Pass the shared control through the paired Serving launcher before worker startup.
f = root / "resident.py"
s = f.read_text()
s = replace_once(s, "*, inputs, upload_workers, capture_inputs=None):",
                 "*, inputs, counts, upload_workers, capture_inputs=None):")
s = replace_once(s, "        self.counts = torch.zeros(C.EP_SIZE, dtype=torch.int32).share_memory_()\n",
                 "        self.counts = counts\n")
if sys.argv[3] == "direct":
    s = replace_once(s, "from .attention_history import packed_swa_controls\n", "")
    s = replace_once(s, "from .history import packed_history_lookup\n",
                     "from .history import packed_history_lookup, window_plan\n")
    s = replace_once(s, '        self.mask_token_id = manifest["mask_token_id"]\n',
                     '        self.mask_token_id = manifest["mask_token_id"]\n        self._prepare_staging_constants()\n')
    start = s.index("    def _stage(")
    end = s.index("    def _upload_ranks(", start)
    s = s[:start] + '''    def _prepare_staging_constants(self):
        """Seed the peer image with data shared by every Draft round."""
        g = self.graphs
        image = self.inputs.fields[1]
        mask = self.mask_token_id
        self._anchor_token = torch.empty(1, dtype=torch.int64)
        self._logit_rows = torch.arange(C.MAX_LOGIT_ROWS, dtype=torch.int32)
        self._window_rows = image["window_rows"].numpy().reshape(-1)
        self._window_starts = image["window_starts"].numpy()
        self._window_bias = image["window_bias"].numpy()[0]
        image["pre_mix"].copy_(self.inputs.fields[0]["pre_mix"])
        image["draft_embeddings"][1].copy_(g.weights.lookup_rows(torch.tensor([mask], dtype=torch.int64))[0])
        prefix = draft_engram_prefix_rows(self.geometry.block)
        self._live_engram_rows = min(prefix, C.FLASH.engram_max_ngram_size)
        if prefix > self._live_engram_rows:
            # The last row's longest n-gram consists exclusively of mask IDs.
            masked = g.engram.lookup([mask] * self._live_engram_rows, self._live_engram_rows, commit=False)
            image["engram_rows"][:, -1].copy_(masked[:, -1])

    def _stage(self, handle, position, pages, anchor, candidates):
        block = self.geometry.block
        g = self.graphs
        embedding = g.weights.lookup_rows(self._anchor_token.fill_(anchor))[0]
        prefix = self._live_engram_rows
        provisional = [anchor] + [self.mask_token_id] * (prefix - 1)
        engram = g.engram.lookup(provisional, prefix, position, request_id=handle, commit=False)
        window = window_plan(pages, position, self.geometry.pages)
        _, physical, visible = packed_index_prefix(pages, position, 1, bucket=self.geometry.buckets[0])
        half_visible = visible // 2
        half_pages = (half_visible + C.BLOCK_SIZE - 1) // C.BLOCK_SIZE
        image = self.inputs.fields[1]
        image["draft_embeddings"][0].copy_(embedding)
        image["engram_rows"][:, :prefix].copy_(engram)
        for name, table in zip(("draft_cos", "draft_sin"), g.rope_tables, strict=True):
            image[name][:, :block].copy_(table[:, position:position + block])
        self._window_rows[:] = window.rows
        self._window_starts[:] = window.contiguous_starts
        self._window_bias.fill(0.)
        self._window_bias[position:] = -1e30
        for family, prefix_pages, length in (("c1a", physical, visible),
                                             ("c2a", physical[:half_pages], half_visible)):
            table = image[f"{family}_table"].fill_(-1)
            table[0, :prefix_pages.numel()].copy_(prefix_pages)
            image[f"{family}_visible"].fill_(length)
        # The TP owner and peers share inputs, including padding. Only the owner
        # emits logits, so patch its indices after copying the peer image.
        self.inputs.images[2].copy_(self.inputs.images[1])
        indices = self.inputs.fields[2]["logit_row_indices"]
        indices[:candidates].copy_(self._logit_rows[:candidates])

''' + s[end:]
f.write_text(s)

serving_root = work / "serving"
api = serving_root / "pypto-serving-deepseek-v4.1-flash-a3/serving/api.py"
s = api.read_text()
s = replace_once(s, '"--verify-width", type=int, choices=(8, 16), default=8',
                 '"--verify-width", type=int, choices=(4, 8, 16), default=8')
s = replace_once(s, '0 < args.teacher_rows < args.verify_width', '0 < args.teacher_rows < min(args.draft_block, 16)')
s = replace_once(s, 'teacher rows inside Verify', 'teacher rows inside the draft')
api.write_text(s)

f = serving_root / "pypto-serving-deepseek-v4.1-flash-a3/serving/runtime.py"
s = f.read_text()
s = replace_once(s, '    with open_resident_graphs(\n',
    '''        import torch

        draft_counts = torch.zeros(model.EP_SIZE, dtype=torch.int32).share_memory_()
        graph_options["inherited_host_tensors"].append(draft_counts)
    with open_resident_graphs(
''')
s = replace_once(s, "inputs=inputs, upload_workers=uploads, capture_inputs=capture,",
                 "inputs=inputs, counts=draft_counts, upload_workers=uploads, capture_inputs=capture,")
f.write_text(s)

f = root / "online/loss_kernels.py"
source = f.read_bytes()
if sha256(source).hexdigest() != '5aeb176b857da3d6c52b130f12462b04c8adc7f4b00daf63ea717e810c4cd490':
    sys.exit("FFN_FIX_ERROR expected the Loss source from YunDao image 0.0.2")
s = source.decode()
a, b = s.index("def make_tv("), s.index("def make_kl(")
stable_tv = '''def make_tv(rows, vocabulary, *, inline=False, focus_weight=1, position_weighted=False,
            log_overlap=False, input_fp32=False):
    """Compute full-vocabulary TV and its logit gradient on the verified rows."""
    if rows < 1 or vocabulary % 64:
        raise ValueError("positive rows and a 64-aligned vocabulary required")
    if type(focus_weight) is not int or focus_weight < 1:
        raise ValueError("TV candidate weights must be positive integers")
    if type(log_overlap) is not bool:
        raise ValueError("log_overlap must be a boolean")
    T = loss_vocabulary_tile(vocabulary)
    import pypto.language as pl

    load = _make_loss_tile(T, input_fp32)
    focus_reciprocal = 1.0 / focus_weight

    kernel = pl.jit.inline if inline else pl.jit
    @kernel
    def tv(student: pl.Tensor, teacher: pl.Tensor, position_weights: pl.Tensor,
           gradient: pl.Out[pl.Tensor],
           losses: pl.Out[pl.Tensor], valid: pl.Scalar[pl.INT32], normalizer: pl.Scalar[pl.INT32]):
        with pl.spmd(rows, name_hint="orthrus_tv_backward"):
            row = pl.tile.get_block_idx()
            if row < valid:
                denominator = pl.cast(normalizer, pl.FP32)
                if position_weighted:
                    denominator = denominator / pl.read(position_weights, [row, 0])
                if focus_weight > 1:
                    if row >= 2 and row < 4:
                        denominator = denominator * focus_reciprocal
                student_max = pl.full([8, T // 8], dtype=pl.FP32, value=-3.4028234663852886e38)
                teacher_max = pl.full([8, T // 8], dtype=pl.FP32, value=-3.4028234663852886e38)
                for tile in pl.range(vocabulary // T):
                    student_max = pl.maximum(student_max, load(student, row, tile * T))
                    teacher_max = pl.maximum(teacher_max, load(teacher, row, tile * T))
                zeros = pl.full([8, 8], dtype=pl.FP32, value=0.)
                sr = pl.row_expand_add(zeros, pl.row_max(student_max))
                tr = pl.row_expand_add(zeros, pl.row_max(teacher_max))
                sm = pl.row_max(pl.transpose(sr, 0, 1))
                tm = pl.row_max(pl.transpose(tr, 0, 1))
                sz = pl.full([8, T // 8], dtype=pl.FP32, value=0.)
                tz = pl.full([8, T // 8], dtype=pl.FP32, value=0.)
                for tile in pl.range(vocabulary // T):
                    s = load(student, row, tile * T)
                    t = load(teacher, row, tile * T)
                    sz = pl.add(sz, pl.exp(pl.row_expand_sub(s, sm)))
                    tz = pl.add(tz, pl.exp(pl.row_expand_sub(t, tm)))
                ones = pl.full([8, 8], dtype=pl.FP32, value=1.)
                student_sum = pl.row_sum(pl.transpose(pl.row_expand_mul(ones, pl.row_sum(sz)), 0, 1))
                teacher_sum = pl.row_sum(pl.transpose(pl.row_expand_mul(ones, pl.row_sum(tz)), 0, 1))
                positive = pl.full([8, T // 8], dtype=pl.FP32, value=0.)
                negative = pl.full([8, T // 8], dtype=pl.FP32, value=0.)
                equal = pl.full([8, T // 8], dtype=pl.FP32, value=0.)
                accumulated_loss = pl.full([8, T // 8], dtype=pl.FP32, value=0.)
                for tile in pl.range(vocabulary // T):
                    s = load(student, row, tile * T)
                    t = load(teacher, row, tile * T)
                    p = pl.row_expand_div(pl.exp(pl.row_expand_sub(s, sm)), student_sum)
                    q = pl.row_expand_div(pl.exp(pl.row_expand_sub(t, tm)), teacher_sum)
                    diff = pl.sub(p, q)
                    greater = pl.cmp(diff, 0., cmp_type=4)
                    less = pl.cmp(diff, 0., cmp_type=2)
                    tie = pl.sub(pl.sub(pl.full([8, T // 8], dtype=pl.FP32, value=1.), greater), less)
                    positive = pl.add(positive, pl.mul(p, greater))
                    negative = pl.add(negative, pl.mul(p, less))
                    equal = pl.add(equal, pl.mul(p, tie))
                    if log_overlap:
                        term = pl.minimum(p, q)
                    else:
                        term = pl.mul(pl.abs(diff), .5)
                    accumulated_loss = pl.add(accumulated_loss, term)
                loss = pl.row_sum(pl.transpose(pl.row_expand_mul(ones, pl.row_sum(accumulated_loss)), 0, 1))
                half_equal = pl.mul(pl.row_sum(pl.transpose(pl.row_expand_mul(ones, pl.row_sum(equal)), 0, 1)), .5)
                positive_mass = pl.row_sum(pl.transpose(pl.row_expand_mul(ones, pl.row_sum(positive)), 0, 1))
                negative_mass = pl.row_sum(pl.transpose(pl.row_expand_mul(ones, pl.row_sum(negative)), 0, 1))
                # Express the centered sign using opposite masses. Subtracting the
                # sign mean from a dominant token otherwise loses its tiny gradient.
                if_greater = pl.add(negative_mass, half_equal)
                if_less = pl.add(positive_mass, half_equal)
                if_tie = pl.mul(pl.sub(negative_mass, positive_mass), .5)
                if log_overlap:
                    overlap_loss = pl.row_expand_mul(ones, loss)
                    overlap = pl.maximum(overlap_loss, 1e-8)
                    loss_row = pl.slice(pl.mul(pl.log(overlap), -1.), [1, 8], [0, 0])
                    inverse = pl.div(pl.cmp(overlap_loss, 1e-8, cmp_type=5), pl.mul(overlap, denominator))
                    output_scale = pl.mul(pl.row_sum(inverse), .125)
                else:
                    loss_row = pl.reshape(loss, [1, 8])
                    output_scale = pl.div(pl.row_sum(pl.full([8, 8], dtype=pl.FP32, value=.125)), denominator)
                losses[row:row + 1, 0:8] = pl.div(loss_row, denominator)
                for tile in pl.range(vocabulary // T):
                    s = load(student, row, tile * T)
                    t = load(teacher, row, tile * T)
                    p = pl.row_expand_div(pl.exp(pl.row_expand_sub(s, sm)), student_sum)
                    q = pl.row_expand_div(pl.exp(pl.row_expand_sub(t, tm)), teacher_sum)
                    diff = pl.sub(p, q)
                    greater = pl.cmp(diff, 0., cmp_type=4)
                    less = pl.cmp(diff, 0., cmp_type=2)
                    tie = pl.sub(pl.sub(pl.full([8, T // 8], dtype=pl.FP32, value=1.), greater), less)
                    left = pl.row_expand_mul(greater, if_greater)
                    right = pl.row_expand_mul(less, if_less)
                    middle = pl.row_expand_mul(tie, if_tie)
                    centered = pl.add(pl.sub(left, right), middle)
                    ds = pl.row_expand_mul(pl.mul(p, centered), output_scale)
                    gradient[row:row + 1, tile * T:tile * T + T] = pl.cast(pl.reshape(ds, [1, T]), pl.BF16, mode="rint")
            else:
                losses[row:row + 1, 0:8] = pl.full([1, 8], dtype=pl.FP32, value=0.)
                for tile in pl.range(vocabulary // T):
                    gradient[row:row + 1, tile * T:tile * T + T] = pl.full([1, T], dtype=pl.BF16, value=0.)
        return gradient, losses

    return _loss_entry(tv, inline=inline, position_weighted=position_weighted)


'''
f.write_text(s[:a] + stable_tv + s[b:])

f = root / "online/adam.py"
s = f.read_text()
s = replace_once(s, """        if not finite:
            return PackedUpdate(self.version, False, loss.rows, loss.value, None, 0.,
""", """        # Fresh moments and a zero gradient leave the master unchanged.
        if not finite or (self.version == 0 and norm == 0.):
            return PackedUpdate(self.version, False, loss.rows, loss.value, norm if finite else None, 0.,
""")
if sys.argv[2] == "packed":
    # Backport the measured TP diagnostic layout to the pinned cloud image.
    s = replace_once(s, '''        if callable(getattr(self.runtime, "copy_from_many", None)):
            slots = len(self.layers) * len(self.parameters)
            # Keep each [1, 8] output on a separate 64-byte device cache line.
            self.diagnostic_bank = self._allocate((slots, 2, 16), self.ranks[:self.tp])
            self.host = torch.empty((self.tp, slots, 2, 16), dtype=torch.float32)
        else:
            self.host = torch.empty((self.tp, 2, 8), dtype=torch.float32)
            self.diagnostics = {
                shared: tuple(self._allocate((1, 8), ranks) for _ in range(2))
                for shared, ranks in ((True, self.ranks[:1]), (False, self.ranks[:self.tp]))
            }
''', '''        slots = len(self.layers) * len(self.parameters)
        # Keep each [1, 8] output on a separate 64-byte device cache line.
        self.diagnostic_bank = self._allocate((slots, 2, 16), self.ranks[:self.tp])
        self.host = torch.empty((self.tp, slots, 2, 16), dtype=torch.float32)
''')
    s = replace_once(s, '        pending = [] if callable(read_many) else None\n',
                     '        pending = []\n')
    s = replace_once(s, '''        read_many([(out.data_ptr(), tensor.data_ptr, out.nbytes, rank)
                   for out, tensor, rank in zip(self.host, bank.shards, bank.worker_ids, strict=True)])
''', '''        if callable(read_many):
            read_many([(out.data_ptr(), tensor.data_ptr, out.nbytes, rank)
                       for out, tensor, rank in zip(self.host, bank.shards, bank.worker_ids, strict=True)])
        else:
            self.runtime.copy_stacked_from(bank, self.host)
''')
f.write_text(s)
PY_PATCH

"$python" "$scripts/prepare_dsv41_gsm8k.py" \
  --source-directory "$raw" --output "$run/data" > "$run/data-prepare.log"
# The image's study reads the training input under the name tuning.jsonl.
mkdir "$run/workload"
ln -s ../data/online_eval.jsonl "$run/workload/tuning.jsonl"
ln -s ../data/quality_test.jsonl "$run/workload/quality_test.jsonl"
ln -s ../data/warmup.jsonl "$run/workload/warmup.jsonl"

status=0
"$python" - "$scripts" "$adam_readback" "$teacher_readback" "$draft_staging" \
  --serving-root "$work/serving" --lib-root "$PYPTO_LIB_ROOT" \
  --model-root "$checkpoint" --devices "$devices" --graph-dir "$work/graphs" \
  --cache-dir "$run" --output "$run/result.json" --data "$run/workload" \
  --max-model-len 512 --chunk-size 128 --prefill-moe-slab-rows 64 \
  --orthrus-head "$head" --draft-block 16 --verify-width "$verify_width" \
  --online-last-layers "$last_layers" --max-num-seqs 1 --online-loss tv \
  --learning-rate 1e-5 --warmup-updates 8 --teacher-rows 7 --update-every "$update_every" \
  --train-count "$train_count" --heldout-count "$heldout_count" \
  --tokens "$tokens" --warmup-count 1 <<'PY_STUDY' 2>&1 | tee "$run/run.log" | awk '
    /^GSM8K_|^A3_RESIDENT_GRAPHS_READY|^A3_RANK_WEIGHTS_READY|Error:|Traceback/ {
      print; fflush()
    }' || status=$?
import json
from math import isfinite
from pathlib import Path
from statistics import median
from time import monotonic
import sys

scripts, adam_readback, teacher_readback, draft_staging, *args = sys.argv[1:]
sys.path.insert(0, scripts)
import run_dsv41_pypto_a3_study as study


def print_record(tag, **values):
    print(tag, json.dumps(values, separators=(",", ":")), flush=True)


class Progress:
    def __init__(self, output, arm, count, tokens):
        self.output = output
        self.arm = arm
        self.count = count
        self.tokens = tokens
        self.completed = 0
        self.updates = 0

    def write(self, line):
        self.output.write(line)
        row = json.loads(line)
        if len(row["token_ids"]) != self.tokens:
            raise ValueError(f'{self.arm} returned a short generation on {row["request"]}')
        self.completed += 1
        if self.arm == "online":
            for update in row["updates"]:
                norm = update["gradient_norm"]
                if norm is None or not isfinite(norm) or not isfinite(update["loss"]):
                    raise ValueError(f'Nonfinite online update on {row["request"]}: {update}')
                if update["applied"]:
                    self.updates += 1
                    if update["version"] != self.updates:
                        raise ValueError(f'Unexpected online head version on {row["request"]}: {update}')
                    if self.updates == 1:
                        print_record("GSM8K_FIRST_UPDATE", request=row["request"], **update)
            if self.completed == min(4, self.count) and not self.updates:
                raise RuntimeError(f"No update published after {self.completed} online requests")
        if self.completed % 8 == 0 or self.completed == self.count:
            print_record("GSM8K_PROGRESS", arm=self.arm, completed=self.completed,
                         total=self.count, applied_updates=self.updates)

    def flush(self):
        self.output.flush()


original_measure = study.measure
warmup_case = None
gradient_warmup_seconds = None


def check_reverse(session, output, case):
    runner, rows, tokens, baseline = case
    optimizer = runner.learner.optimizer
    original_update, rounds = optimizer.update, runner.rounds
    norms = []

    def inspect_gradient(_step, finite, norm, _clip):
        if not finite or norm is None or not isfinite(norm):
            raise ValueError("Nonfinite gradient in the GSM8K reverse warmup")
        norms.append(norm)
        # Exercise the real reverse pass without advancing Adam or publishing weights.
        return False

    def check_update(differentiate, *, rate):
        return original_update(differentiate, rate=rate, agree=inspect_gradient)

    start = monotonic()
    optimizer.update = check_update
    session.orthrus = runner
    try:
        measure(session, rows, tokens, output, name="warmup_reverse", baseline=baseline)
    finally:
        optimizer.update = original_update
        runner.rounds = rounds
        session.orthrus = None
    if optimizer.version != 0 or not any(norm > 0 for norm in norms):
        raise RuntimeError(f"GSM8K reverse warmup failed: version={optimizer.version}, norms={norms}")
    seconds = monotonic() - start
    print_record("GSM8K_PREFLIGHT", passed=True, gradient_norms=norms, warmup_seconds=round(seconds, 3))
    return seconds


def measure(session, rows, tokens, output, *, name, baseline=None):
    global warmup_case, gradient_warmup_seconds
    if name == "ar":
        gradient_warmup_seconds = check_reverse(session, output, warmup_case)
    print_record("GSM8K_STAGE", arm=name, requests=len(rows), tokens_per_request=tokens)
    stats, traces = original_measure(session, rows, tokens, Progress(output, name, len(rows), tokens),
                                     name=name, baseline=baseline)
    proposed, accepted = stats["proposed"], stats["accepted"]
    print_record("GSM8K_ARM", arm=name, requests=stats["requests"], tokens=stats["tokens"],
                 seconds=round(stats["seconds"], 3), tok_s=round(stats["wall_tok_s"], 4),
                 accepted=accepted, proposed=proposed,
                 acceptance_pct=round(100 * accepted / proposed, 4) if proposed else None,
                 accepted_per_round=stats["accepted_per_round"])
    if name == "warmup_draft":
        warmup_case = (session.orthrus, rows, tokens, traces)
    return stats, traces


study.measure = measure
start = monotonic()
study.main(args)
output = Path(args[args.index("--output") + 1])
summary = json.loads(output.read_text())
online = summary["online"]
rows = []
with output.with_suffix(".jsonl").open() as trace:
    for line in trace:
        row = json.loads(line)
        if row["arm"] == "online":
            rows.append(row)
updates = [update for row in rows for update in row["updates"]]
applied = [update for update in updates if update["applied"]]
phase_fields = ("reverse_seconds", "stage_seconds", "optimizer_seconds", "publication_seconds")
update_breakdown = {
    phase.removesuffix("_seconds"): dict(
        total_seconds=round(sum(update[phase] for update in applied), 3),
        median_ms=round(1000 * median(update[phase] for update in applied), 3),
    )
    for phase in phase_fields
}


def acceptance(group):
    counts = [row["speculation"] for row in group]
    total = sum(row["proposed"] for row in counts)
    accepted = sum(row["accepted"] for row in counts)
    return dict(requests=len(group), proposed=total, accepted=accepted,
                acceptance_pct=round(100 * accepted / total, 4) if total else None)


quarter = max(1, len(rows) // 4)
comparisons = dict(
    online_vs_ar=online["wall_tok_s"] / summary["ar"]["wall_tok_s"],
    online_without_update_vs_ar=online["estimated_tok_s_without_updates"] / summary["ar"]["wall_tok_s"],
    frozen_vs_ar_heldout=summary["frozen"]["wall_tok_s"] / summary["ar_heldout"]["wall_tok_s"],
    frozen_vs_initial=summary["frozen"]["wall_tok_s"] / summary["initial"]["wall_tok_s"],
)
result = dict(
    passed=summary["passed"], greedy_match=True, applied_updates=len(applied),
    online_last_layers=int(args[args.index("--online-last-layers") + 1]),
    verify_width=int(args[args.index("--verify-width") + 1]),
    teacher_rows=int(args[args.index("--teacher-rows") + 1]),
    adam_readback=adam_readback, teacher_readback=teacher_readback, draft_staging=draft_staging,
    skipped_updates=len(updates) - len(applied), final_version=applied[-1]["version"],
    first_update_seconds=round(updates[0]["wall_seconds"], 3),
    update_seconds=round(online["update_seconds"], 3),
    update_breakdown=update_breakdown,
    publication_seconds=round(online["publication_seconds"], 3),
    cold_start_seconds=round(summary["cold_start_seconds"], 3),
    warmup_seconds=round(sum(summary[name]["seconds"] for name in ("warmup_ar", "warmup_draft")), 3),
    reverse_warmup_seconds=round(gradient_warmup_seconds, 3),
    study_seconds=round(monotonic() - start, 3),
    online_estimated_tok_s_without_updates=round(online["estimated_tok_s_without_updates"], 4),
    online_ms_per_output_token={name: round(1000 * seconds / online["tokens"], 4)
                                for name, seconds in online["phase_seconds"].items()},
    speedup={name: round(value, 4) for name, value in comparisons.items()},
    early_online=acceptance(rows[:quarter]), late_online=acceptance(rows[-quarter:]),
)
output.with_name("comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print_record("GSM8K_RESULT", **result)
PY_STUDY
if ((status != 0)); then
  echo "GSM8K_ERROR status=$status log=$run/run.log"
fi
exit "$status"
