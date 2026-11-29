"""Native weight aliases, inference-mode replay, TP gradients and runner hooks."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from blockspec.feedback import Feedback
from blockspec.parallel.online import SuffixConfig
from blockspec.vllm_ascend.qwen38_runtime import install_runner_hooks
from blockspec.vllm_ascend.qwen38_attention import install_attention_hooks, verification_chunks
from blockspec.vllm_ascend.qwen38_proposer import OrthrusWorkerExtension, Qwen38OrthrusProposer
from blockspec.vllm_ascend.qwen38_history import NativeHybridHistory
from blockspec.vllm_ascend.qwen38_weights import (
    NativeSuffixLearner, ParallelLinear, SharedRMSNorm, TensorParallel, from_native_model,
)


def fixture():
    torch.manual_seed(43)
    config = Qwen3_5TextConfig(
        vocab_size=48, hidden_size=32, intermediate_size=48, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                         "partial_rotary_factor": 1., "mrope_section": [1, 1, 2]},
    )
    config._attn_implementation = "sdpa"
    return Qwen3_5ForCausalLM(config).eval().requires_grad_(False)


@pytest.mark.parametrize("section,field,value", [
    ("model_config", "enforce_eager", False),
    ("model_config", "dtype", torch.float16),
    ("scheduler_config", "max_num_seqs", 2),
    ("scheduler_config", "async_scheduling", True),
    ("parallel_config", "pipeline_parallel_size", 2),
    ("parallel_config", "data_parallel_size", 2),
    ("parallel_config", "decode_context_parallel_size", 2),
    ("parallel_config", "prefill_context_parallel_size", 2),
    (None, "quant_config", NS()),
    (None, "lora_config", NS()),
    ("speculative_config", "method", "eagle"),
    ("speculative_config", "num_speculative_tokens", 32),
    ("speculative_config", "num_speculative_tokens", 0),
    ("speculative_config", "draft_sample_method", "unsupported"),
    ("speculative_config", "rejection_sample_method", "approximate"),
])
def test_native_rejects_unsupported_execution_before_installing_hooks(section, field, value):
    config = NS(model_config=NS(dtype=torch.bfloat16, enforce_eager=True, multimodal_config=None),
                scheduler_config=NS(max_num_seqs=1, async_scheduling=False),
                parallel_config=NS(pipeline_parallel_size=1, data_parallel_size=1),
                quant_config=None, lora_config=None, additional_config={"qwen38_orthrus": {"mask_token_id": 1}},
                speculative_config=NS(method="custom_class", num_speculative_tokens=31,
                                      draft_sample_method="probabilistic", rejection_sample_method="standard"))
    setattr(config if section is None else getattr(config, section), field, value)
    with pytest.raises(ValueError):
        Qwen38OrthrusProposer(config)


def native_fixture(hf, rank=0, size=1, inference=False):
    def tensor(value, axis=None):
        value = value if axis is None else value.chunk(size, dim=axis)[rank]
        with torch.inference_mode(inference):
            return nn.Parameter(value.detach().clone(), requires_grad=False)

    def packed(*values):
        return NS(weight=tensor(torch.cat([v.chunk(size)[rank] for v in values])))

    layers = []
    for original in hf.model.layers:
        layer = NS(input_layernorm=NS(weight=tensor(original.input_layernorm.weight)),
                   post_attention_layernorm=NS(weight=tensor(original.post_attention_layernorm.weight)),
                   mlp=NS(gate_up_proj=packed(original.mlp.gate_proj.weight, original.mlp.up_proj.weight),
                          down_proj=NS(weight=tensor(original.mlp.down_proj.weight, 1))))
        if hasattr(original, "self_attn"):
            a = original.self_attn
            layer.self_attn = NS(qkv_proj=packed(a.q_proj.weight, a.k_proj.weight, a.v_proj.weight),
                                 o_proj=NS(weight=tensor(a.o_proj.weight, 1)),
                                 q_norm=NS(weight=tensor(a.q_norm.weight)), k_norm=NS(weight=tensor(a.k_norm.weight)))
        else:
            a = original.linear_attn
            q, k, v = a.in_proj_qkv.weight.split((a.key_dim, a.key_dim, a.value_dim))
            cq, ck, cv = a.conv1d.weight.split((a.key_dim, a.key_dim, a.value_dim))
            layer.linear_attn = NS(
                gqa_interleaved_layout=False, disable_tp_for_ba_proj=False,
                in_proj_qkvz=packed(q, k, v, a.in_proj_z.weight),
                in_proj_ba=packed(a.in_proj_b.weight, a.in_proj_a.weight),
                out_proj=NS(weight=tensor(a.out_proj.weight, 1)),
                conv1d=NS(weight=tensor(torch.cat([x.chunk(size)[rank] for x in (cq, ck, cv)]))),
                A_log=tensor(a.A_log, 0), dt_bias=tensor(a.dt_bias, 0), norm=NS(weight=tensor(a.norm.weight)),
            )
        layers.append(layer)
    width = hf.config.vocab_size // size
    embedding = NS(weight=tensor(hf.model.embed_tokens.weight, 0), num_added_embeddings=0,
                   shard_indices=NS(org_vocab_start_index=rank * width, org_vocab_end_index=(rank + 1) * width))
    return NS(model=NS(embed_tokens=embedding, norm=NS(weight=tensor(hf.model.norm.weight)), layers=layers),
              lm_head=NS(weight=tensor(hf.lm_head.weight, 0)))


@pytest.mark.parametrize("inference", [False, True])
def test_native_aliases_ar_and_online_update(inference):
    hf = fixture()
    native = native_fixture(hf, inference=inference)
    with torch.inference_mode(False):
        model = from_native_model(native, hf.config, tp=TensorParallel(), block_size=4, mask_token_id=1)
        assert model.embedding.weight is native.model.embed_tokens.weight
        assert model.layers[-1].mlp.down_proj.weight is native.model.layers[-1].mlp.down_proj.weight
        assert not torch.is_inference(model.layers[-1].attention.draft.o_proj.weight)
        assert model.norm.native_residual and model.layers[-1].post_norm.native_residual
        assert not model.layers[0].input_norm.native_residual and model.layers[1].input_norm.native_residual
        assert not model.layers[-1].attention.ar.q_norm.native_residual
        ids = torch.tensor([[3, 5, 8]])
        with torch.no_grad():
            torch.testing.assert_close(model(ids).logits, hf(ids, use_cache=False).logits, rtol=1e-4, atol=1e-5)
        learner = NativeSuffixLearner(model, SuffixConfig(stride=1, loss="tv", learning_rate=1e-3), TensorParallel())
        frozen = native.lm_head.weight.clone()
        with torch.no_grad():
            history = model(ids).cache
            block = torch.tensor([[9, 1, 1, 1]])
            draft = model(block, view="draft", cache=history, capture_layer=3)
            teacher = model(torch.tensor([[9, 11, 12, 13]]), cache=history).logits[0, :3]
        before = model.layers[-1].attention.draft.o_proj.weight.clone()
        # Simulate the native worker's enclosing inference_mode.
        with torch.inference_mode():
            with torch.inference_mode(False):
                learner.observe(Feedback(block, history, teacher, 3, draft.boundary))
        assert learner.updates == 1
        assert not torch.equal(before, model.layers[-1].attention.draft.o_proj.weight)
        torch.testing.assert_close(native.lm_head.weight, frozen, rtol=0, atol=0)


@pytest.mark.parametrize("inference", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_residual_norm_rounding_and_frozen_input_gradient(inference, dtype):
    torch.manual_seed(49)
    with torch.inference_mode(inference):
        weight = nn.Parameter(torch.randn(8, dtype=dtype) * .1, requires_grad=False)
        norm = SharedRMSNorm(weight, 1e-6, native_residual=True)
    assert not torch.is_inference(norm._unit_weight)
    assert "_unit_weight" not in norm.state_dict()
    value = torch.randn(1, 4, 8, dtype=dtype, requires_grad=True)
    actual = norm(value)
    reference = value.detach().clone().requires_grad_()
    normalized = reference.float() * torch.rsqrt(reference.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized.to(dtype) * (1 + weight.clone()) if dtype == torch.bfloat16
                else (normalized * (1 + weight.clone().float())).to(dtype))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.float().square().sum().backward()
    expected.float().square().sum().backward()
    torch.testing.assert_close(value.grad, reference.grad, rtol=0, atol=0)
    assert weight.grad is None


def test_inference_frozen_linear_has_exact_input_gradient():
    torch.manual_seed(2)
    with torch.inference_mode():
        weight = nn.Parameter(torch.randn(5, 7), requires_grad=False)
    value = torch.randn(3, 7, requires_grad=True)
    output = ParallelLinear(weight, TensorParallel(), "row")(value)
    output.square().sum().backward()
    reference = value.detach().clone().requires_grad_()
    torch.nn.functional.linear(reference, weight.clone()).square().sum().backward()
    torch.testing.assert_close(value.grad, reference.grad)
    assert weight.grad is None


def test_draft_copies_custom_loader_parameters_as_plain_parameters():
    class LoaderParameter(nn.Parameter):
        def __new__(cls, data, *, loader=None):
            return super().__new__(cls, data, requires_grad=False)

    hf = fixture()
    native = native_fixture(hf)
    original = native.model.layers[0].linear_attn.conv1d.weight
    native.model.layers[0].linear_attn.conv1d.weight = LoaderParameter(original.detach())
    model = from_native_model(native, hf.config, tp=TensorParallel(), block_size=4, mask_token_id=1)
    ar = model.layers[0].attention.ar.conv1d.weight
    draft = model.layers[0].attention.draft.conv1d.weight
    assert ar is native.model.layers[0].linear_attn.conv1d.weight
    assert type(draft) is nn.Parameter and draft.data_ptr() != ar.data_ptr()
    torch.testing.assert_close(ar, draft, rtol=0, atol=0)


def test_native_attention_callbacks_bind_to_their_own_ar_or_draft_module():
    hf = fixture()
    native = native_fixture(hf)
    model = from_native_model(native, hf.config, tp=TensorParallel(), block_size=4, mask_token_id=1)
    attention = model.layers[-1].attention
    for mixer in (attention.ar, attention.draft):
        assert mixer.forward.__self__ is mixer
        assert mixer._reference_forward.__self__ is mixer
    assert attention.draft.q_proj.weight.data_ptr() != attention.ar.q_proj.weight.data_ptr()
    assert model.layers[0].attention.draft.norm.weight.data_ptr() != model.layers[0].attention.ar.norm.weight.data_ptr()


def test_scoped_hooks_retain_custom_and_leave_others_unchanged():
    events = []

    class Runner:
        def _build_attention_metadata(self, num_tokens, num_reqs, max_query_len, use_spec_decode=False):
            self.gdn_spec_decode = use_spec_decode
            return {"layer": num_tokens}, None

        def _prepare_inputs(self, scheduler_output):
            return None, scheduler_output, None

        def _get_drafter(self):
            return "ordinary"

        def _set_up_drafter(self):
            self.drafter = None
            self.drafter = self._get_drafter()

        def propose_draft_token_ids(self, valid_sampled_token_ids, scheduler_output):
            return "ordinary draft"

        def _sample(self, logits, spec_decode_metadata):
            if spec_decode_metadata is None:
                return "ordinary sample"
            self.input_batch.update_async_output_token_ids()
            events.append("native prelude")
            self.rejection_sampler.prepare_sampling(4)
            return self.rejection_sampler(spec_decode_metadata, None, logits, self.input_batch.sampling_metadata)

    class Proposer:
        qwen38_native_proposer = True
        history_reader = None

        def bind_runner(self, runner):
            events.append("bind")

        def propose_batch(self, sampled, scheduler, *, verification=None):
            assert verification is None
            events.append("draft")
            return [[4, 5]]

        def teacher_rows(self, logits, metadata):
            events.append("teacher")
            return logits.clone()

        def verification_probs(self, metadata):
            return "q"

        def observe_verified(self, metadata, teacher, sampled):
            events.append("update")

    install_runner_hooks(Runner)
    install_runner_hooks(Runner)
    ordinary = Runner()
    ordinary._set_up_drafter()
    assert ordinary.drafter == "ordinary"
    assert ordinary.propose_draft_token_ids([], None) == "ordinary draft"
    assert ordinary._sample(None, None) == "ordinary sample"
    runner = Runner()
    plugin = Proposer()
    runner.drafter = plugin
    runner._set_up_drafter()
    assert runner.drafter is plugin
    runner.input_batch = NS(num_reqs=1, req_ids=["r1"],
                            num_computed_tokens_cpu=np.array([0]), num_prompt_tokens=np.array([3]))
    captured = []
    plugin.history_reader = NS(capture=lambda meta, req: captured.append((meta, req)))
    runner._build_attention_metadata(3, 1, 3)
    assert captured == [({"layer": 3}, "r1")]
    assert not runner.gdn_spec_decode
    assert ordinary._build_attention_metadata(2, 1, 2) == ({"layer": 2}, None)
    counter = NS(np=np.zeros(1), copy_to_gpu=lambda: events.append("counter"))
    runner.num_decode_draft_tokens = counter
    runner._prepare_inputs(None)
    assert counter.np.tolist() == [-1]
    runner.input_batch.num_computed_tokens_cpu[0] = 3
    runner._prepare_inputs(None)
    assert counter.np.tolist() == [0]  # No new candidates does not mean no previous speculative state.
    runner._build_attention_metadata(1, 1, 1, use_spec_decode=False)
    assert runner.gdn_spec_decode
    runner._prepare_inputs(NS())
    assert runner.propose_draft_token_ids([[2]], None) == [[4, 5]]
    runner.input_batch = NS(update_async_output_token_ids=lambda: None, sampling_metadata=None)

    class Reject:
        def prepare_sampling(self, topk):
            assert topk == 4
            events.append("prepare")

        def __call__(self, meta, q, logits, sampling):
            assert q == "q"
            events.append("verify")
            logits.zero_()
            return NS(sampled_token_ids=torch.tensor([[7, -1]]))

    runner.rejection_sampler = reject = Reject()
    runner._sample(torch.ones(2, 4), NS())
    assert runner.rejection_sampler is reject
    assert events == ["bind", "counter", "counter", "draft", "teacher", "native prelude", "prepare", "verify", "update"]

    def fail():
        raise RuntimeError("native sampling failure")

    runner.input_batch.update_async_output_token_ids = fail
    with pytest.raises(RuntimeError, match="native sampling failure"):
        runner._sample(torch.ones(2, 4), NS())
    assert runner.rejection_sampler is reject

    import gc
    import weakref
    references = []

    def transient(metadata):
        q = torch.ones(2, 4)
        references.append(weakref.ref(q))
        return q

    class TensorReject:
        def prepare_sampling(self, topk):
            assert topk == 4

        def __call__(self, meta, q, logits, sampling):
            assert q.shape == (2, 4)
            return NS(sampled_token_ids=torch.tensor([[7, -1]]))

    runner.input_batch.update_async_output_token_ids = lambda: None
    runner.rejection_sampler = TensorReject()
    plugin.verification_probs = transient
    enabled = gc.isenabled()
    gc.disable()
    try:
        runner._sample(torch.ones(2, 4), NS())
        assert references[0]() is None, "sampler retained q until cyclic garbage collection"
    finally:
        if enabled:
            gc.enable()
        gc.collect()


def test_hooks_reject_incompatible_runner():
    with pytest.raises(RuntimeError, match="unsupported Ascend"):
        install_runner_hooks(NS)


def proposer_fixture():
    hf = fixture()
    proposer = Qwen38OrthrusProposer.__new__(Qwen38OrthrusProposer)
    proposer.tp = TensorParallel()
    native = native_fixture(hf, inference=True)
    proposer.model = from_native_model(native, hf.config,
                                       tp=proposer.tp, block_size=4, mask_token_id=1)
    proposer.learner = NativeSuffixLearner(proposer.model, SuffixConfig(stride=1, loss="tv"), proposer.tp)
    proposer.config = NS(speculative_config=NS(draft_sample_method="probabilistic"))
    proposer.options, proposer.block_size = {"mask_token_id": 1}, 4
    proposer.generator = torch.Generator().manual_seed(7)
    proposer.prefix = proposer.history = proposer.pending = proposer.request_id = None
    proposer.proposals = proposer.verified = proposer.accepted = 0
    proposer.max_verified_tokens = proposer.full_blocks = 0
    proposer.runner = NS(input_batch=NS(num_reqs=1, req_ids=["r1"], num_tokens_no_spec=[4],
                                        token_ids_cpu=torch.tensor([[3, 5, 8, 9]]),
                                        sampling_metadata=NS(all_greedy=False, temperature=torch.ones(1),
                                                             top_k=None, top_p=None, generators={})), max_model_len=128)
    with torch.no_grad():
        history = proposer.model(torch.tensor([[3, 5, 8]])).cache
    proposer.history_reader = bind_native_cache(native, history, hf.config.layer_types)
    # Native proposer is never allowed to recompute AR history.
    forward = proposer.model.forward

    def draft_only(*args, **kwargs):
        assert kwargs.get("view") == "draft"
        return forward(*args, **kwargs)

    proposer.model.forward = draft_only
    return proposer


def test_native_draft_respects_request_sampling_and_resets_seed():
    from blockspec.sampling import probabilities
    proposer = proposer_fixture()
    sampling = proposer.runner.input_batch.sampling_metadata
    sampling.temperature = torch.tensor([.75])
    sampling.top_k = torch.tensor([3])
    sampling.top_p = torch.tensor([.8])
    sampling.generators = {0: torch.Generator().manual_seed(17)}
    first = proposer.propose_batch([[9]], None)
    pending = proposer.pending
    output = proposer.model(pending["inputs"], view="draft", cache=pending["cache"])
    expected = probabilities(output.logits[0, :-1], proposer._draft_sampling())
    torch.testing.assert_close(pending["q"], expected)
    assert (pending["q"] > 0).sum(-1).max() <= 3
    proposer.runner.input_batch.req_ids[0] = "r2"
    proposer.history_reader.capture(proposer.history_reader.metadata, "r2")
    assert proposer.propose_batch([[9]], None) == first
    sampling.all_greedy = True
    proposer.runner.input_batch.req_ids[0] = "r3"
    proposer.history_reader.capture(proposer.history_reader.metadata, "r3")
    proposed = proposer.propose_batch([[9]], None)
    assert proposer.pending["q"] is None
    assert proposed[0] == output.logits[0, :-1].argmax(-1).tolist()


def bind_native_cache(native, history, kinds):
    """Pack real HF prefix states into the native ND cache layout."""
    context, metadata = {}, {}
    for i, (layer, kind, pair) in enumerate(zip(native.model.layers, kinds, history, strict=True)):
        name = f"layer{i}"
        if kind == "full_attention":
            pages = []
            for value in pair:
                tensor = torch.randn(4, 2, value.shape[1], value.shape[-1])
                flat = value[0].transpose(0, 1)
                for pos in range(history.length):
                    tensor[[2, 0, 3, 1][pos // 2], pos % 2] = flat[pos]
                pages.append(tensor)
            module = layer.self_attn.attn = NS(kv_cache=tuple(pages))
            metadata[name] = NS(seq_lens_list=[history.length], actual_seq_lengths_q=[history.length],
                                block_tables=torch.tensor([[2, 0, 3, 1]]))
        else:
            module = layer.linear_attn
            conv = torch.randn(7, 34, pair[0].shape[1])
            recurrent = torch.randn(7, *pair[1].shape[1:][:-2], pair[1].shape[-1], pair[1].shape[-2])
            conv[5, :3] = pair[0][0, :, -3:].T
            recurrent[5] = pair[1][0].transpose(-1, -2)
            module.kv_cache, module.conv_kernel_size = (conv, recurrent), 4
            metadata[name] = NS(spec_sequence_masks=None, non_spec_state_indices_tensor=torch.tensor([5]),
                                num_prefills=1, non_spec_prefill_metadata=NS(
                                    causal_conv1d=NS(cache_indices=torch.tensor([[5, 6]]))))
        context[name] = module
    runner = NS(compilation_config=NS(static_forward_context=context))
    reader = NativeHybridHistory(native, runner, kinds)
    reader.capture(metadata, "r1")
    return reader


@pytest.mark.parametrize("last_layers", [1, 4])
def test_native_history_matches_reference_and_owns_online_replay(last_layers):
    hf = fixture()
    native = native_fixture(hf, inference=True)
    model = from_native_model(native, hf.config, tp=TensorParallel(), block_size=4, mask_token_id=1)
    with torch.no_grad():
        reference = model(torch.tensor([[3, 5, 8]])).cache
        reader = bind_native_cache(native, reference, hf.config.layer_types)
        history = reader.read("r1", 3, sampled_count=1, draft_count=0)
        inputs = torch.tensor([[9, 1, 1, 1]])
        learner = NativeSuffixLearner(model, SuffixConfig(last_layers=last_layers, stride=1, loss="tv"), TensorParallel())
        a = model(inputs, view="draft", cache=reference).logits
        b = model(inputs, view="draft", cache=history, capture_layer=learner.capture_layer)
        torch.testing.assert_close(a, b.logits, rtol=0, atol=0)
        teacher = model(torch.tensor([[9, 11, 12, 13]]), cache=reference).logits[0, :3]
        frozen = [tuple(x.clone() for x in module.kv_cache) for _, module, _ in reader.layers]
    learner.observe(Feedback(inputs, history, teacher, 3, b.boundary))
    assert learner.updates == 1
    for (_, module, _), expected in zip(reader.layers, frozen, strict=True):
        for actual, value in zip(module.kv_cache, expected, strict=True):
            torch.testing.assert_close(actual, value, rtol=0, atol=0)
            actual.zero_()  # Simulate the engine reusing all cache slots for another request.
    with torch.no_grad():
        after_reuse = model(inputs, view="draft", cache=history).logits
        after_reference = model(inputs, view="draft", cache=reference).logits
    torch.testing.assert_close(after_reuse, after_reference, rtol=0, atol=0)


@pytest.mark.parametrize("accepted", [1, 2, 3, 4])
def test_native_hybrid_history_after_rejection_and_all_acceptance(accepted):
    hf = fixture()
    native = native_fixture(hf, inference=True)
    model = from_native_model(native, hf.config, tp=TensorParallel(), block_size=4, mask_token_id=1)
    with torch.no_grad():
        base = model(torch.tensor([[3, 5, 8]])).cache
        inputs = torch.tensor([[9, 11, 12, 13]])
        prefixes = [model(inputs[:, :n], cache=base).cache for n in range(1, 5)]
        reader = bind_native_cache(native, prefixes[-1], hf.config.layer_types)
        for i, (kind, module, name) in enumerate(reader.layers):
            meta = reader.metadata[name]
            if kind == "full_attention":
                meta.actual_seq_lengths_q = [4]
                continue
            indices = torch.tensor([[2, 4, 1, 6]])
            conv, ssm = module.kv_cache
            # Speculative bank = two previous inputs + all four current inputs.
            conv[2, :2] = base[i][0][0, :, -2:].T
            conv[2, 2:6] = prefixes[-1][i][0][0].T
            for n in range(4):
                ssm[indices[0, n]] = prefixes[n][i][1][0].transpose(-1, -2)
            reader.metadata[name] = NS(spec_sequence_masks=torch.tensor([True]),
                                       spec_state_indices_tensor=indices, spec_decode_metadata=NS(
                                           spec_causal_conv1d=NS(cache_indices=indices,
                                                               num_accepted_tokens=torch.tensor([3]))))
        history = reader.read("r1", 3 + accepted, sampled_count=accepted, draft_count=3)
        draft = torch.tensor([[17, 1, 1, 1]])
        actual = model(draft, view="draft", cache=history).logits
        expected = model(draft, view="draft", cache=prefixes[accepted - 1]).logits
        # Full-block verification and a short-prefix reference use different GEMM shapes.
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-7)
        assert reader.reads == 1
        with pytest.raises(RuntimeError, match="current-request"):
            reader.read("other-request", 3 + accepted, sampled_count=accepted, draft_count=3)
        with pytest.raises(RuntimeError, match="cache boundary"):
            reader.read("r1", 2 + accepted, sampled_count=accepted, draft_count=3)


@pytest.mark.parametrize("corrupt", [False, True])
def test_native_cache_audit_detects_writes(monkeypatch, corrupt):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from qwen38_validation_worker import ValidationWorker
    proposer = proposer_fixture()
    if corrupt:
        original = proposer.propose_batch

        def bad(*args, **kwargs):
            result = original(*args, **kwargs)
            proposer.history_reader.layers[0][1].kv_cache[0].add_(1)
            return result

        proposer.propose_batch = bad
    worker = ValidationWorker()
    worker.model_runner = NS(drafter=proposer)
    worker.orthrus_enable_cache_audit()
    if corrupt:
        with pytest.raises(AssertionError, match="modified native target cache"):
            proposer.propose_batch([[9]], NS())
    else:
        proposer.propose_batch([[9]], NS())
        assert worker.orthrus_stats()["cache_readonly_checks"] == 1


@torch.no_grad()
def test_draft_mask_audit_compares_native_proposals_without_changing_history(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from qwen38_validation_worker import ValidationWorker
    proposer = proposer_fixture()
    worker = ValidationWorker()
    worker.model_runner = NS(drafter=proposer)
    worker.orthrus_enable_draft_mask_audit()
    with pytest.raises(RuntimeError, match="already enabled"):
        worker.orthrus_enable_draft_mask_audit()
    proposer.propose_batch([[9]], NS())
    assert worker.orthrus_draft_mask_audit() == [dict(past=3, width=4, logits_bitwise_equal=True)]
    assert proposer.history.length == 3


def test_native_feedback_uses_only_reached_rows_and_clears_old_request():
    proposer = proposer_fixture()
    with torch.inference_mode():
        candidates = proposer.propose_batch([[9]], NS())[0]
        metadata = NS(num_draft_tokens=[3], draft_token_ids=torch.tensor(candidates),
                      target_logits_indices=torch.arange(3))
        q = proposer.verification_probs(metadata).clone()
        # Native sampler accepts one candidate then rejects the next: 2 teacher rows.
        teacher = proposer.teacher_rows(torch.randn(4, 48), metadata)
        proposer.observe_verified(metadata, teacher, torch.tensor([[candidates[0], 17, -1, -1]]))
        assert proposer.learner.updates == 1
        assert proposer.learner.replay[0].valid == 2
        torch.testing.assert_close(q.sum(-1), torch.ones(3))
        assert proposer.history.length == 3  # Candidate/draft KV did not enter AR history.
        proposer.runner.input_batch.req_ids = ["r2"]
        proposer.history_reader.capture(proposer.history_reader.metadata, "r2")
        proposer.propose_batch([[9]], NS())
        assert not proposer.learner.replay
        assert proposer.pending["request_id"] == "r2"


@pytest.mark.parametrize("accepted", range(32))
def test_k32_native_teacher_alignment_at_every_rejection_position(accepted):
    proposer = Qwen38OrthrusProposer.__new__(Qwen38OrthrusProposer)
    candidates = torch.arange(31)
    q = torch.full((31, 48), 1 / 48)
    boundary, cache = object(), object()
    inputs = torch.tensor([[9] + [1] * 31])
    proposer.pending = dict(request_id="r1", candidates=candidates, q=q,
                            inputs=inputs, cache=cache, boundary=boundary)
    proposer.runner = NS(input_batch=NS(req_ids=["r1"]))
    proposer.block_size = 32
    proposer.verified = proposer.accepted = proposer.max_verified_tokens = proposer.full_blocks = 0
    feedback = []
    proposer.learner = NS(observe=lambda item: feedback.append(item))
    # 非连续行号检验按 verifier metadata 取教师，不能假设 logits 的前 31 行就是答案。
    indices = torch.arange(1, 63, 2)
    logits = torch.arange(64 * 48, dtype=torch.float32).reshape(64, 48).requires_grad_()
    metadata = NS(num_draft_tokens=[31], draft_token_ids=candidates,
                  target_logits_indices=indices)
    expected = logits.detach()[indices].clone()
    with torch.inference_mode():
        teacher = proposer.teacher_rows(logits, metadata)
        assert not teacher.requires_grad and not torch.is_inference(teacher)
        actual_q = proposer.verification_probs(metadata)
        torch.testing.assert_close(actual_q, q, rtol=0, atol=0)
        assert actual_q.data_ptr() == q.data_ptr()
        with torch.no_grad():
            logits.zero_()  # 原生采样后会原地修改 logits；教师必须提前拥有自己的副本。
        sampled = torch.full((1, 32), -1)
        sampled[0, :accepted] = candidates[:accepted]
        sampled[0, accepted] = 47  # 拒绝位置的补采样；全接受时是 bonus token。
        proposer.observe_verified(metadata, teacher, sampled)
    used = min(accepted + 1, 31)
    assert len(feedback) == 1 and feedback[0].valid == used
    torch.testing.assert_close(feedback[0].teacher_logits, expected[:used], rtol=0, atol=0)
    assert feedback[0].inputs is inputs and feedback[0].cache is cache
    assert feedback[0].boundary is boundary
    assert proposer.pending is None and proposer.accepted == accepted
    assert proposer.verified == 1 and proposer.full_blocks == 1


def test_fixed_native_replay_updates_only_suffix_and_keeps_target_cache(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from qwen38_validation_worker import ValidationWorker
    proposer = proposer_fixture()
    candidates = proposer.propose_batch([[9]], NS())[0]
    metadata = NS(num_draft_tokens=[3], draft_token_ids=torch.tensor(candidates),
                  target_logits_indices=torch.arange(3))
    teacher = torch.randn(3, 48)
    proposer.observe_verified(metadata, teacher, torch.tensor([[17, -1, -1, -1]]))
    frozen = {name: parameter.clone() for name, parameter in proposer.model.named_parameters()
              if name not in proposer.learner.execution}
    worker = ValidationWorker()
    worker.model_runner = NS(drafter=proposer)
    with torch.inference_mode():
        result = worker.orthrus_validate_online_replay(4)
    assert result["steps"] == 4 and result["final_loss"] < result["initial_loss"]
    assert result["changed_parameters"] and result["cache_unchanged"]
    for name, parameter in proposer.model.named_parameters():
        if name in frozen:
            torch.testing.assert_close(parameter, frozen[name], rtol=0, atol=0)
    for value in (0, 65, True):
        with pytest.raises(ValueError, match="1..64"):
            worker.orthrus_validate_online_replay(value)


def test_logits_audit_keeps_native_sampling_and_owns_metadata(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from qwen38_validation_worker import ValidationWorker
    full = NS(seq_lens_list=[4096], actual_seq_lengths_q=[4])
    logits, marker = torch.randn(4, 8), object()
    seen = []

    def sample(value, metadata):
        seen.append((value, metadata))
        return marker

    runner = NS(_build_attention_metadata=lambda: ({"full": full}, None), _sample=sample,
                drafter=NS(qwen38_native_proposer=False))
    worker = ValidationWorker()
    worker.model_runner = runner
    worker.orthrus_enable_logits_audit()
    assert runner._build_attention_metadata()[0]["full"] is full
    before = logits.clone()
    assert runner._sample(logits, None) is marker
    full.seq_lens_list[0] = 4097
    trace = worker.orthrus_stats()["logit_trace"]
    assert trace[0]["seq_lens"] == [4096]
    assert trace[0]["tokens"] == logits.topk(4).indices.tolist()
    assert seen[0][0] is logits and seen[0][1] is None
    torch.testing.assert_close(logits, before, rtol=0, atol=0)


def test_native_verifier_rejects_misaligned_pending_tokens():
    proposer = proposer_fixture()
    candidates = proposer.propose_batch([[9]], NS())[0]
    wrong = torch.tensor(candidates)
    wrong[0] = (wrong[0] + 1) % 48
    with pytest.raises(RuntimeError, match="do not match"):
        proposer.verification_probs(NS(num_draft_tokens=[3], draft_token_ids=wrong))


def test_native_head_checkpoint_roundtrip_and_contract(tmp_path):
    proposer = proposer_fixture()
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen3_5"}')
    (base / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    proposer.config.model_config = NS(model=str(base))
    proposer.learner.version = 1
    before = {name: p.clone() for name, p in proposer._draft_parameters().items()}
    proposer._save_head(tmp_path / "heads")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        proposer._save_head(tmp_path / "heads")
    with torch.no_grad():
        for parameter in proposer._draft_parameters().values():
            parameter.add_(1)
        proposer._load_head(tmp_path / "heads/version1")
    for name, parameter in proposer._draft_parameters().items():
        torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    worker = OrthrusWorkerExtension()
    worker.model_runner = NS(drafter=proposer)
    with pytest.raises(RuntimeError, match="checkpoint requires"):
        worker.orthrus_checkpoint()
    proposer.options["checkpoint_dir"] = str(tmp_path / "rpc")
    proposer.learner.updates = 1
    assert worker.orthrus_checkpoint()["directory"] == str(tmp_path / "rpc/version1")
    proposer.block_size = 8
    with pytest.raises(ValueError, match="head must match"):
        proposer._load_head(tmp_path / "heads/version1")


@pytest.mark.parametrize("corruption", ["missing", "extra", "shape", "dtype", "nonfinite", "tp"])
def test_native_head_rejects_invalid_shards_before_changing_weights(tmp_path, corruption):
    from safetensors.torch import load_file, save_file
    proposer = proposer_fixture()
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen3_5"}')
    (base / "model.safetensors.index.json").write_text('{"weight_map":{}}')
    proposer.config.model_config = NS(model=str(base))
    proposer.learner.version = 1
    proposer._save_head(tmp_path / "heads")
    directory = tmp_path / "heads/version1"
    shard = directory / "rank0.safetensors"
    tensors = load_file(str(shard))
    name = next(iter(tensors))
    if corruption == "missing":
        tensors.pop(name)
    elif corruption == "extra":
        tensors["unexpected.weight"] = torch.zeros(1)
    elif corruption == "shape":
        tensors[name] = tensors[name].flatten()[:-1].contiguous()
    elif corruption == "dtype":
        tensors[name] = tensors[name].double()
    elif corruption == "nonfinite":
        tensors[name].flatten()[0] = float("nan")
    else:
        proposer.tp.size = 2
    save_file(tensors, str(shard))
    before = {key: parameter.clone() for key, parameter in proposer._draft_parameters().items()}
    with pytest.raises(ValueError):
        with torch.no_grad():
            proposer._load_head(directory)
    for key, parameter in proposer._draft_parameters().items():
        torch.testing.assert_close(parameter, before[key], rtol=0, atol=0)


def test_cann_backend_layout_and_readonly_initial_state(monkeypatch):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm, torch_chunk_gated_delta_rule
    from blockspec.vllm_ascend.qwen38_gdn_backend import install_cann_gdn_prefill

    def primitive(q, k, value, *, beta, initial_state, actual_seq_lengths, scale, g):
        assert actual_seq_lengths.tolist() == [3]
        assert initial_state.dtype == torch.bfloat16
        output, final = torch_chunk_gated_delta_rule(
            q[None].repeat_interleave(3, dim=2), k[None].repeat_interleave(3, dim=2),
            value[None], g[None], beta[None], initial_state=initial_state.transpose(-1, -2).float(),
            output_final_state=True)
        initial_state.zero_()
        return output[0], final.transpose(-1, -2).bfloat16()

    module = NS(chunk_gated_delta_rule=lambda **kw: "original")
    config = NS(additional_config={"qwen38_gdn_prefill_backend": "cann"})
    monkeypatch.setitem(sys.modules, "torch_npu", NS(npu_chunk_gated_delta_rule=primitive))
    configurations = iter([config])
    monkeypatch.setitem(sys.modules, "vllm.config", NS(get_current_vllm_config=lambda: next(configurations)))
    monkeypatch.setitem(sys.modules, "vllm.third_party.flash_linear_attention.ops.l2norm", NS(l2norm_fwd=l2norm))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops", NS(gdn=module))
    install_cann_gdn_prefill()
    q, k = [torch.randn(1, 3, 2, 128).bfloat16() for _ in range(2)]
    value = torch.randn(1, 3, 6, 128).bfloat16()
    state = torch.randn(1, 6, 128, 128)
    original = state.clone()
    output, final = module.chunk_gated_delta_rule(
        q, k, value, -torch.rand(1, 3, 6), torch.rand(1, 3, 6).bfloat16(), initial_state=state,
        cu_seqlens=torch.tensor([0, 3]), output_final_state=True, use_qk_l2norm_in_kernel=True)
    assert output.shape == value.shape and final.shape == state.shape
    assert torch.isfinite(output).all() and torch.isfinite(final).all()
    torch.testing.assert_close(state, original, rtol=0, atol=0)
    config.additional_config.clear()
    assert module.chunk_gated_delta_rule(q, k, value, None, None) == "original"


@pytest.mark.parametrize("length,accepted", [(1, 32), (8, 27), (17, 1), (31, 16), (32, 31), (32, 32)])
def test_recurrent_slices_preserve_all_states_and_previous_accepted_boundary(length, accepted):
    from blockspec.vllm_ascend.qwen38_gdn_backend import recurrent_slices

    def reference(*, query, key, value, state, actual_seq_lengths, ssm_state_indices,
                  num_accepted_tokens, g, beta, scale):
        initial = 0 if num_accepted_tokens is None else int(num_accepted_tokens[0]) - 1
        hidden = state[ssm_state_indices[initial]].clone()
        outputs = []
        for index in range(query.shape[0]):
            k = key[index].repeat_interleave(2, 0)
            q = query[index].repeat_interleave(2, 0) * scale
            hidden = hidden * g[index].exp()[:, None, None]
            delta = (value[index] - (hidden * k[:, None]).sum(-1)) * beta[index, :, None]
            hidden = hidden + delta[:, :, None] * k[:, None]
            state[ssm_state_indices[index]].copy_(hidden)
            outputs.append((hidden * q[:, None]).sum(-1))
        return torch.stack(outputs)

    def short_operation(**kwargs):
        assert kwargs["query"].shape[0] <= 16
        assert kwargs["num_accepted_tokens"] is None
        return reference(**kwargs)

    torch.manual_seed(29)
    q, k = [torch.nn.functional.normalize(torch.randn(length, 2, 8), dim=-1) for _ in range(2)]
    state = torch.randn(40, 4, 8, 8)
    expected_state = state.clone()
    arguments = dict(query=q, key=k, value=torch.randn(length, 4, 8),
                     actual_seq_lengths=torch.tensor([0, length], dtype=torch.int32),
                     ssm_state_indices=torch.randperm(40)[:32].int(),
                     num_accepted_tokens=torch.tensor([accepted], dtype=torch.int32),
                     g=-torch.rand(length, 4), beta=torch.rand(length, 4), scale=8 ** -.5)
    expected = reference(**arguments, state=expected_state)
    actual = recurrent_slices(short_operation, **arguments, state=state)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


def test_recurrent_hook_only_changes_orthrus_speculative_calls(monkeypatch):
    from blockspec.vllm_ascend import qwen38_gdn_backend as backend

    original = lambda **kwargs: "native"
    monkeypatch.setattr(torch.ops._C_ascend, "npu_recurrent_gated_delta_rule", original, raising=False)
    config = NS(speculative_config=None)
    configurations = iter([config])
    monkeypatch.setitem(sys.modules, "vllm.config", NS(get_current_vllm_config=lambda: next(configurations)))
    monkeypatch.setattr(backend, "recurrent_slices", lambda operation, **kwargs: (operation, "sliced"))
    backend.install_recurrent_hook()
    hook = torch.ops._C_ascend.npu_recurrent_gated_delta_rule
    backend.install_recurrent_hook()
    assert torch.ops._C_ascend.npu_recurrent_gated_delta_rule is hook
    assert hook(num_accepted_tokens=torch.tensor([1])) == "native"
    config.speculative_config = NS(method="custom_class",
        model="blockspec.vllm_ascend.qwen38_proposer.Qwen38OrthrusProposer")
    assert hook(num_accepted_tokens=None) == "native"
    assert hook(num_accepted_tokens=torch.tensor([1])) == (original, "sliced")


@pytest.mark.parametrize("length", [1, 16, 17, 32])
def test_recurrent_slices_only_gather_states_needed_by_next_segment(monkeypatch, length):
    from blockspec.vllm_ascend.qwen38_gdn_backend import recurrent_slices

    selected = []
    original = torch.Tensor.index_select

    def gather(state, dim, index):
        selected.append(index.tolist())
        return original(state, dim, index)

    monkeypatch.setattr(torch.Tensor, "index_select", gather)
    state = torch.randn(40, 1, 2, 2)
    indices = torch.randperm(40)[:32].int()
    value = torch.randn(length, 1, 2)
    result = recurrent_slices(lambda **kw: kw["value"].clone(), query=value, key=value, value=value,
        state=state, actual_seq_lengths=torch.tensor([0, length]), ssm_state_indices=indices,
        num_accepted_tokens=torch.tensor([32]), g=None, beta=None, scale=1.)
    assert selected == [[int(indices[31])]] + ([[int(indices[15])]] if length > 16 else [])
    state.zero_()
    torch.testing.assert_close(result, value, rtol=0, atol=0)


@pytest.mark.parametrize("length", [17, 32])
def test_recurrent_slices_pack_strided_inputs_once_before_chunking(monkeypatch, length):
    from blockspec.vllm_ascend.qwen38_gdn_backend import recurrent_slices

    inputs = {name: torch.randn(length, 6, 8)[:, ::3] for name in ("query", "key", "value")}
    inputs.update({name: torch.randn(length, 4)[:, ::2] for name in ("g", "beta")})
    calls = {name: 0 for name in inputs}
    original = torch.Tensor.contiguous

    def contiguous(tensor, *args, **kwargs):
        for name, value in inputs.items():
            if tensor is value:
                calls[name] += 1
        return original(tensor, *args, **kwargs)

    def operation(**kwargs):
        assert all(kwargs[name].is_contiguous() for name in inputs)
        return kwargs["query"] + kwargs["key"] + kwargs["value"]

    monkeypatch.setattr(torch.Tensor, "contiguous", contiguous)
    actual = recurrent_slices(operation, **inputs, state=torch.zeros(32, 2, 8, 8),
        actual_seq_lengths=torch.tensor([0, length]), ssm_state_indices=torch.arange(32).int(),
        num_accepted_tokens=torch.tensor([1]), scale=1.)
    torch.testing.assert_close(actual, inputs["query"] + inputs["key"] + inputs["value"], rtol=0, atol=0)
    assert calls == dict.fromkeys(inputs, 1)


@pytest.mark.parametrize("length", [17, 31, 32])
def test_paged_query_slices_preserve_causal_attention(length):
    torch.manual_seed(2)
    past = 9
    query, key, value = (torch.randn(1, 2, n, 8) for n in (length, past + length, past + length))
    mask = torch.arange(past + length)[None] <= past + torch.arange(length)[:, None]
    expected = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask)
    metadata = NS(actual_seq_lengths_q=[length], seq_lens_list=[past + length], causal=True,
                  seq_lens=torch.tensor([past + length]), seq_lens_cpu=torch.tensor([past + length]),
                  query_start_loc=torch.tensor([0, length]))
    parts = []
    for rows, chunk in verification_chunks(metadata):
        end = chunk.seq_lens_list[0]
        assert chunk.actual_seq_lengths_q[0] <= 16
        parts.append(torch.nn.functional.scaled_dot_product_attention(
            query[:, :, rows], key[:, :, :end], value[:, :, :end], attn_mask=mask[rows, :end]))
    torch.testing.assert_close(torch.cat(parts, dim=2), expected)
    assert metadata.seq_lens_list == [past + length]


def test_attention_builder_keeps_actual_block_length_for_metadata():
    class Builder:
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.constructed_with = vllm_config.speculative_config.num_speculative_tokens + 1
            assert self.constructed_with <= 16
            self.decode_threshold = self.reorder_batch_threshold = self.constructed_with

    class Implementation:
        def forward_fused_infer_attention(self, query, key, value, attn_metadata, output, kv_cache=None):
            return output

    install_attention_hooks(Builder, Implementation, spec_state="spec")
    config = NS(speculative_config=NS(method="custom_class", num_speculative_tokens=31,
        model="blockspec.vllm_ascend.qwen38_proposer.Qwen38OrthrusProposer"))
    builder = Builder(None, [], config, "cpu")
    assert builder.constructed_with == 16
    assert builder.decode_threshold == builder.reorder_batch_threshold == 32
    assert builder.vllm_config is config and builder.speculative_config is config.speculative_config
    assert config.speculative_config.num_speculative_tokens == 31


def _tp_worker(rank, rendezvous, last_layers, checkpoint_layers=False, kind="tv"):
    import transformers.utils as utils
    import transformers.utils.import_utils as imports
    utils.is_torch_npu_available = imports.is_torch_npu_available = lambda: False
    import torch.distributed as dist
    from blockspec.parallel.qwen38 import Qwen38DualView
    from blockspec.parallel.online import SuffixLearner

    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{rendezvous}")
    try:
        hf = fixture()
        tp = TensorParallel(dist.group.WORLD, (0, 1))
        local = from_native_model(native_fixture(hf, rank, 2, inference=True), hf.config,
                                  tp=tp, block_size=4, mask_token_id=1)
        full = Qwen38DualView(hf, block_size=4, mask_token_id=1, hybrid_policy="orthrus_qwen35_reference")
        ids, block = torch.tensor([[3, 5, 8]]), torch.tensor([[9, 1, 1, 1]])
        with torch.no_grad():
            lh, fh = local(ids).cache, full(ids).cache
            ld = local(block, view="draft", cache=lh, capture_layer=4 - last_layers)
            fd = full(block, view="draft", cache=fh, capture_layer=4 - last_layers)
            torch.testing.assert_close(ld.logits, fd.logits, rtol=2e-4, atol=2e-5)
            teacher = full(torch.tensor([[9, 11, 12, 13]]), cache=fh).logits[0, :3]
        policy = SuffixConfig(last_layers=last_layers, stride=100, loss=kind, learning_rate=1e-3)
        from dataclasses import replace
        local_policy = replace(policy, checkpoint_layers=checkpoint_layers, optimizer_device="cpu")
        ll = NativeSuffixLearner(local, local_policy, tp, vocab_parallel_loss=True)
        fl = SuffixLearner(full, policy)
        ll.observe(Feedback(block, lh, teacher, 3, ld.boundary), may_update=False)
        fl.observe(Feedback(block, fh, teacher, 3, fd.boundary), may_update=False)
        ll.backward()
        fl.backward()

        def shard(name, value):
            if name in ll.replicated:
                return value
            if ".conv1d.weight" in name or ".in_proj_qkv.weight" in name:
                mixer = hf.model.layers[int(name.split(".")[1])].linear_attn
                parts = value.split((mixer.key_dim, mixer.key_dim, mixer.value_dim))
                return torch.cat([part.chunk(2)[rank] for part in parts])
            return value.chunk(2, dim=1 if ".o_proj." in name or ".out_proj." in name else 0)[rank]

        for name, parameter in ll.master.items():
            expected = shard(name, fl.master[name].grad)
            torch.testing.assert_close(parameter.grad, expected, rtol=3e-4, atol=2e-5,
                                       msg=lambda error, name=name: f"{name}: {error}")
        torch.testing.assert_close(ll.clip_gradients(), fl.clip_gradients(), rtol=3e-4, atol=2e-5)
        ll.optimizer.step()
        fl.optimizer.step()
        ll.publish()
        fl.publish()
        for name, parameter in ll.master.items():
            expected = shard(name, fl.master[name])
            torch.testing.assert_close(parameter, expected, rtol=1e-4, atol=1e-5)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform != "linux", reason="CPU distributed integration is run in the Linux image")
@pytest.mark.parametrize("last_layers", [1, 4])
@pytest.mark.parametrize("kind", ["forward_kl", "tv"])
def test_two_rank_forward_gradients_and_global_clip_match_unsharded(tmp_path, last_layers, kind):
    torch.multiprocessing.start_processes(_tp_worker, args=(str(tmp_path / "gloo"), last_layers, False, kind), nprocs=2,
                                          join=True, start_method="spawn")


def test_replicated_norm_gradients_use_one_collective(monkeypatch):
    from blockspec.parallel.online import SuffixLearner
    monkeypatch.setattr(SuffixLearner, "backward", lambda self: .25)
    parameters = {name: nn.Parameter(torch.randn(*shape))
                  for name, shape in (("a.norm", (3,)), ("b.norm", (2, 3)), ("unused.norm", (1,)),
                                      ("sharded", (4,)))}
    for name, parameter in parameters.items():
        parameter.grad = None if name == "unused.norm" else torch.randn_like(parameter)
    before = {name: p.grad.clone() for name, p in parameters.items() if p.grad is not None}
    calls = []

    def reduce(value):
        calls.append(value.numel())
        return value.mul_(2)

    learner = NativeSuffixLearner.__new__(NativeSuffixLearner)
    learner.master = learner.execution = parameters
    learner.replicated = {"a.norm", "b.norm", "unused.norm"}
    learner.tp = NS(size=2, reduce=reduce)
    assert learner.backward() == .25
    assert calls == [9]
    for name, gradient in before.items():
        torch.testing.assert_close(parameters[name].grad, gradient * (2 if name in learner.replicated else 1))


@pytest.mark.skipif(sys.platform != "linux", reason="CPU distributed integration is run in the Linux image")
def test_two_rank_all_draft_checkpoint_gradients_match_unsharded(tmp_path):
    torch.multiprocessing.start_processes(_tp_worker, args=(str(tmp_path / "gloo"), 4, True), nprocs=2,
                                          join=True, start_method="spawn")


@pytest.mark.parametrize("last_layers", [1, 4])
def test_native_cpu_fused_adamw_matches_single_tensor_steps_and_moments(last_layers):
    hf = fixture()
    model = from_native_model(native_fixture(hf), hf.config, tp=TensorParallel(),
                              block_size=4, mask_token_id=1)
    learner = NativeSuffixLearner(model, SuffixConfig(last_layers=last_layers, optimizer_device="cpu"),
                                  TensorParallel())
    reference = [nn.Parameter(p.detach().clone()) for p in learner.parameters]
    optimizer = torch.optim.AdamW(reference, lr=learner.config.learning_rate, weight_decay=0, foreach=False)
    assert learner.optimizer.defaults["fused"] is True
    for step in range(5):
        for actual, expected in zip(learner.parameters, reference, strict=True):
            gradient = torch.randn_like(actual) * (step + 1)
            actual.grad = gradient.clone()
            expected.grad = gradient.clone()
        learner.optimizer.step()
        optimizer.step()
        for actual, expected in zip(learner.parameters, reference, strict=True):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-8)
            for key in ("step", "exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(learner.optimizer.state[actual][key], optimizer.state[expected][key],
                                           rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("rank", [0, 1])
def test_native_cpu_row_norm_preserves_tp_replicated_gradient_counting(rank):
    parameters = {name: nn.Parameter(torch.zeros(shape)) for name, shape in
                  (("matrix", (256, 5120)), ("norm", (5120,)), ("unused", (4,)))}
    for name in ("matrix", "norm"):
        parameters[name].grad = torch.randn_like(parameters[name])
    expected_square = parameters["matrix"].grad.double().square().sum()
    if rank == 0:
        expected_square += parameters["norm"].grad.double().square().sum()
    expected = expected_square.sqrt().float()
    before = {name: p.grad.clone() for name, p in parameters.items() if p.grad is not None}
    learner = NS(master=parameters, parameters=list(parameters.values()), execution=parameters,
                 replicated={"norm"}, tp=NS(rank=rank, reduce=lambda value: value), config=NS(clip_norm=.5))
    actual = NativeSuffixLearner.clip_gradients(learner)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-5)
    scale = .5 / (expected + 1e-6)
    for name, gradient in before.items():
        torch.testing.assert_close(parameters[name].grad, gradient * scale, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("value", [float("inf"), float("nan")])
def test_native_cpu_row_norm_rejects_nonfinite_gradients(value):
    parameter = nn.Parameter(torch.zeros(2, 3))
    parameter.grad = torch.full_like(parameter, value)
    learner = NS(master={"matrix": parameter}, parameters=[parameter], execution={"matrix": parameter},
                 replicated=set(), tp=TensorParallel(), config=NS(clip_norm=1.))
    with pytest.raises(FloatingPointError, match="nonfinite"):
        NativeSuffixLearner.clip_gradients(learner)


@pytest.mark.parametrize("anchor", [0, 3])
@pytest.mark.parametrize("checkpoint_layers", [False, True])
def test_offline_all_draft_matches_gradients_and_preserves_frozen_target(anchor, checkpoint_layers):
    from blockspec.parallel.qwen38_training import offline_feedback
    hf = fixture()
    model = from_native_model(native_fixture(hf, inference=True), hf.config,
                              tp=TensorParallel(), block_size=4, mask_token_id=1)
    clean = torch.tensor([[3, 5, 8, 9, 11, 12, 13]])
    feedback = offline_feedback(model, clean, anchor)
    with torch.no_grad():
        expected = model(clean).logits[0, anchor:anchor + 3]
    torch.testing.assert_close(feedback.teacher_logits, expected, rtol=2e-4, atol=2e-5)
    assert feedback.valid == 3 and feedback.boundary.start_layer == 0
    assert feedback.inputs[0].tolist() == [int(clean[0, anchor]), 1, 1, 1]
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    policy = SuffixConfig(last_layers=4, stride=1, optimizer_device="cpu", checkpoint_layers=checkpoint_layers,
                          learning_rate=1e-3)
    learner = NativeSuffixLearner(model, policy, TensorParallel())
    learner.observe(feedback, may_update=False)
    learner.backward()
    gradients = {name: p.grad.clone() for name, p in learner.master.items()}
    from dataclasses import replace
    reference = NativeSuffixLearner(model, replace(policy, checkpoint_layers=False), TensorParallel())
    reference.observe(feedback, may_update=False)
    reference.backward()
    for name, parameter in reference.master.items():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        torch.testing.assert_close(gradients[name], parameter.grad)
    result = learner.update()
    assert result["version"] == 1 and result["gradient_norm"] > 0
    changed = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    assert {int(name.split(".")[1]) for name in changed} == set(range(4))
    assert all(".attention.draft." in name for name in changed)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    learner.clear_replay()
    state = learner.state_dict()
    learner.load_state_dict(state)
    assert learner.updates == 1 and all(p.device.type == "cpu" for p in learner.master.values())


def test_offline_worker_rejects_serving_mode():
    worker = OrthrusWorkerExtension()
    worker.model_runner = NS(drafter=NS(qwen38_native_proposer=True, options={"online": True}))
    with pytest.raises(RuntimeError, match="offline updates require"):
        worker.orthrus_offline_step([3, 5, 8, 9], 0)


@pytest.mark.parametrize(("candidates", "fit_width"), [(1, None), (2, None), (3, None), (2, 3)])
@torch.no_grad()
def test_offline_probe_matches_sequential_greedy_verification(candidates, fit_width):
    from blockspec.parallel.qwen38_training import offline_feedback, offline_probe

    hf = fixture()
    model = from_native_model(native_fixture(hf, inference=True), hf.config,
                              tp=TensorParallel(), block_size=4, mask_token_id=1)
    tokens = torch.tensor([[3, 5, 8, 9, 11, 12, 13]])
    anchor = 3
    history = model(tokens[:, :anchor]).cache
    noisy = torch.full((1, 1 + candidates), 1, dtype=torch.long)
    noisy[:, 0] = tokens[:, anchor]
    proposed = model(noisy, view="draft", cache=history).logits[0, :candidates].argmax(-1)
    prefix = tokens[:, :anchor + 1]
    accepted = 0
    for token in proposed.view(-1, 1):
        if token.item() != model(prefix).logits[0, -1].argmax().item():
            break
        accepted += 1
        prefix = torch.cat((prefix, token.view(1, 1)), dim=1)
    if fit_width is not None:
        feedback = offline_feedback(model, tokens, anchor, fit_width)
        assert feedback.inputs.shape == (1, fit_width)
        assert feedback.teacher_logits.shape[0] == fit_width - 1
        expected = model(tokens).logits[0, anchor:anchor + fit_width - 1]
        torch.testing.assert_close(feedback.teacher_logits, expected, rtol=2e-4, atol=2e-5)
    result = offline_probe(model, tokens, anchor, candidates, fit_width)
    assert result["accepted_candidates"] == accepted
    assert result["kl"] >= 0


def test_cpu_offload_keeps_each_mixer_parameter_dtype():
    from blockspec.parallel.qwen38_training import offline_feedback
    hf = fixture().to(torch.bfloat16)
    model = from_native_model(native_fixture(hf), hf.config,
                              tp=TensorParallel(), block_size=4, mask_token_id=1)
    for layer in model.layers[:3]:
        layer.attention.draft.A_log.data = layer.attention.draft.A_log.float()
        layer.attention.draft.dt_bias.data = layer.attention.draft.dt_bias.float()
    seen = []
    handles = [layer.attention.draft.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append((module.A_log.dtype, module.dt_bias.dtype)),
        with_kwargs=True) for layer in model.layers[:3]]
    policy = SuffixConfig(last_layers=4, stride=1, optimizer_device="cpu", checkpoint_layers=True)
    try:
        learner = NativeSuffixLearner(model, policy, TensorParallel())
        feedback = offline_feedback(model, torch.tensor([[3, 5, 8, 9, 11, 12, 13]]), 3)
        learner.observe(feedback)
    finally:
        for handle in handles:
            handle.remove()
    assert len(seen) >= 6 and set(seen) == {(torch.float32, torch.float32)}
