"""EOS clips output, feedback and rollback at the same verified boundary."""

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("serving.runtime")
from blockspec.pypto_qwen38.oneserving_tp2 import OrthrusTP2Runner, check_sampled_chunk, served_prefix
from serving.runtime import TensorParallelRunner, TP_VOCAB
from blockspec.pypto_qwen38.oneserving_tp2_online import TP2Online


@dataclass
class Slot:
    request: object
    phase: str
    position: int
    token_ids: tuple


@pytest.mark.parametrize("rows", [0, 3, 8, True])
def test_verification_chunks_stay_within_native_snapshot_capacity(rows):
    config = SimpleNamespace(speculative_tokens=0, prefix_cache=False, max_model_len=512,
                             long_prefill_token_threshold=4, max_num_batched_tokens=128, max_num_seqs=2)
    with pytest.raises(ValueError, match="verification chunk"):
        OrthrusTP2Runner(config, "unused", verify_chunk_size=rows)


def test_prefix_snapshots_require_matching_native_kernel(monkeypatch):
    from serving import model

    monkeypatch.setattr(model, "ORTHRUS_VERIFY_PREFIX_SNAPSHOTS", False, raising=False)
    config = SimpleNamespace(speculative_tokens=0, prefix_cache=False, max_model_len=512,
                             long_prefill_token_threshold=4, max_num_batched_tokens=128, max_num_seqs=2)
    with pytest.raises(ValueError, match="matching OneServing kernel patch"):
        OrthrusTP2Runner(config, "unused", verify_prefix_snapshots=True)


@pytest.mark.parametrize("stops,previous,emitted,expected,finished", [
    ((12,), 0, [11, 12, 55, 66], [11, 12], True),
    ((), 0, [11, 12, 55, 66], [11, 12, 55, 66], False),
    ((), 3, [11, 12, 55, 66], [11, 12], True),
    ((12,), 0, [11], [11], False),
])
def test_only_delivered_rows_survive_eos_or_budget(stops, previous, emitted, expected, finished):
    request = SimpleNamespace(max_tokens=6, generated=[1], stop_token_ids=frozenset(stops))
    assert served_prefix(request, previous, emitted) == (expected, finished)


def test_reached_feedback_includes_eos_and_excludes_every_row_after_it():
    trainer = TP2Online(None, device=0, last_layers=1)
    trainer.feedback = dict(complete=False, valid=0, candidates=31)
    calls = []

    def capture(batch, offset, count, *, final):
        calls.append((batch, offset, count, final))
        trainer.feedback["complete"] = final

    trainer.capture_teacher = capture
    request = SimpleNamespace(max_tokens=128, generated=[], stop_token_ids=frozenset([12]))
    slot = SimpleNamespace(request=request)
    trainer.observe_teacher(slot, 0, [11, 12, 55, 66], [], 0, 4, final=False, selected=True)
    trainer.observe_teacher(slot, 0, [77], [11, 12], 4, 1, final=True, selected=True)
    assert calls == [(0, 0, 2, True)]


def test_sampling_does_not_read_target_rows_after_an_accepted_eos():
    q = torch.nn.functional.one_hot(torch.tensor(12), 128).float()
    reads = []

    def target(row):
        reads.append(row)
        return q

    result = check_sampled_chunk([99, 12, 12, 12], 0, 4, target, [q] * 3,
                                 torch.Generator().manual_seed(743), stop_tokens={12})
    assert result == ([12], 1, 1, True)
    assert reads == [0]


@pytest.mark.parametrize("can_reject,stochastic,corrupt,prefix,phase,mode", [
    (True, False, False, False, "decode", 1),
    (True, False, True, False, "decode", 1),
    (True, True, False, False, "decode", 1),
    (False, False, False, False, "decode", 0),
    (True, False, False, True, "decode", 2),
    (True, True, False, True, "decode", 2),
    (True, False, False, True, "prefill", 1),
    (False, False, False, True, "decode", 0),
])
def test_verifier_decision_route_preserves_native_output_and_versions(
        monkeypatch, can_reject, stochastic, corrupt, prefix, phase, mode):
    runner = object.__new__(OrthrusTP2Runner)
    runner._verify_host_packet = torch.empty(2 * 16 * 16)
    runner.verify_prefix_snapshots = prefix
    runner.spec_stats = Counter()
    runner.calls = 9
    key = ("target", 4, 16)
    outputs = (object(), object(), object())
    monkeypatch.setattr(TensorParallelRunner, "_scratch", lambda *_: ({}, outputs))

    def execute(kind, slots, chunks, positions, snapshot_mode):
        _, scratch = runner._scratch(kind, 4, 16)
        assert scratch[:2] == outputs[:2] and snapshot_mode == mode
        if can_reject and not stochastic:
            packet = scratch[2]
            assert packet.data_ptr() == runner._verify_host_packet.data_ptr()
            packet.zero_()
            packet[:, :, 0] = -1
            packet[:, 4, 0] = torch.tensor([8, TP_VOCAB + 1])
            packet[:, 4, 1] = torch.tensor([3, 4])
            packet[:, 4, 2] = 2 if corrupt else 1
        else:
            assert scratch == outputs
        runner._greedy_result = None
        runner._last_layout = {"output_key": key, "decision_epoch": 2, "greedy_rows": (4,)}
        return 4, None

    runner._execute = execute
    slots = [SimpleNamespace(position=5, phase=phase)]
    if corrupt:
        with pytest.raises(ValueError, match="invalid logits"):
            runner._verify_target(slots, [[5]], can_reject=can_reject, stochastic=stochastic)
        assert "invalid logits" in runner._terminal_device_error
        assert runner._greedy_result is None
    else:
        assert runner._verify_target(slots, [[5]], can_reject=can_reject, stochastic=stochastic) == 4
        assert runner._greedy_result == (
            ((9, key, 2), {4: TP_VOCAB + 1}) if can_reject and not stochastic else None)
    assert runner._scratch("target", 4, 16)[1] == outputs


@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("parallel_restore", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 2, 4])
@pytest.mark.parametrize("guesses,selected,accepted,rejected", [
    ([11, 12, 55, 66], [11, 12, 55, 66], 2, 0),  # EOS is accepted; no later chunk is needed.
    ([11, 12, 55, 66], [11, 12, 99, 66], 2, 0),  # A rejection after EOS is not a real rejection.
    ([11, 55, 55, 66], [11, 12, 55, 66], 1, 1),  # Rejection correction itself emits EOS.
])
def test_real_runner_stops_verification_and_restores_the_eos_prefix(
        stochastic, parallel_restore, chunk_size, guesses, selected, accepted, rejected):
    runner = object.__new__(OrthrusTP2Runner)
    runner.online = None
    runner.stochastic, runner.lazy_sampling = stochastic, False
    runner.output_candidates, runner.draft_batch_size = 31, 1
    runner.verify_chunk_size = chunk_size
    runner.spec_stats = Counter()
    runner.control_ids = torch.empty((2, 32), dtype=torch.int32)
    runner.control_values = torch.empty_like(runner.control_ids)
    runner.restore, runner.runconfig, runner.resident = object(), None, [None] * 6
    if parallel_restore:
        runner.orthrus_restore = object()
    request = SimpleNamespace(request_id="r", max_tokens=128, generated=[],
                              sampling=SimpleNamespace(temperature=int(stochastic)),
                              generator=torch.Generator().manual_seed(743), stop_token_ids=frozenset([12]))
    slot = Slot(request=request, phase="decode", position=10, token_ids=(99,))
    pages = object()
    runner.requests = {"r": dict(slot=3, pages=pages)}
    committed, restored, executions = [], [], []
    runner.cache = SimpleNamespace(commit=lambda page, end: committed.append((page, end)))
    runner._reserve = lambda *_: None
    cursor = [0]
    def execute(*args, **kwargs):
        executions.append(args[2])
        cursor[0] = args[3][0] - 10
        return 1, None
    runner._execute = execute

    def proposals(items, capture=None, saved=None, **kwargs):
        result = [(guesses + [77] * 31)[:budget] for _, budget in items]
        if saved is not None:
            saved["r"] = [torch.nn.functional.one_hot(torch.tensor(token), 128).float()
                          for token in result[0]]
        return result

    runner.propose_many = proposals
    runner.propose = lambda item, budget: proposals([(item, budget)])[0]
    runner._distribution = lambda batch, index, row, req: (
        torch.nn.functional.one_hot(torch.tensor(selected[cursor[0] + row]), 128).float()
        if stochastic else selected[cursor[0] + row])
    def restore(method, program, *args, **kwargs):
        assert method == "run"
        assert program is (runner.orthrus_restore if parallel_restore else runner.restore)
        assert args[6:] == ((1,) if parallel_restore else ())
        restored.append(runner.control_values[:, 0].tolist())
    runner._worker_call = restore

    assert runner.run_batch([slot]) == [[11, 12]]
    assert len(executions) == (2 if chunk_size == 1 else 1)
    assert restored == ([[2, 2]] if chunk_size == 4 else [])
    assert committed == ([(pages, 11), (pages, 12)] if chunk_size == 1 else [(pages, 12)])
    assert runner.spec_stats["accepted"] == accepted
    assert runner.spec_stats["rejected_rounds"] == rejected


def test_parallel_restore_receives_the_current_control_span():
    calls = []
    runner = object.__new__(OrthrusTP2Runner)
    runner.online = None
    runner.stochastic = False
    runner.output_candidates = 7
    runner.draft_batch_size = 2
    runner.spec_stats = Counter()
    runner.control_ids = torch.empty((2, 32), dtype=torch.int32)
    runner.control_values = torch.empty_like(runner.control_ids)
    runner.orthrus_restore, runner.runconfig, runner.resident = object(), None, [None] * 6
    runner.requests = {str(i): dict(slot=10 + i, pages=object()) for i in range(2)}
    runner.cache = SimpleNamespace(commit=lambda *_: None)
    runner._reserve = lambda *_: None
    runner.propose_many = lambda *_a, **_k: [[5] * 7, [5] * 7]
    runner._execute = lambda *_a, **_k: (4, None)
    runner._distribution = lambda _batch, _index, _row, _request: 6
    runner._worker_call = lambda *_a, **_k: calls.append(_a)
    slots = [
        Slot(SimpleNamespace(request_id=str(i), max_tokens=10, generated=[],
                             sampling=SimpleNamespace(temperature=0)),
             "decode", 10, (4,))
        for i in range(2)
    ]
    assert runner.run_batch(slots) == [[6], [6]]
    assert len(calls) == 1 and calls[0][1] is runner.orthrus_restore
    assert calls[0][-1] == 2
    assert runner.control_ids[0, :2].tolist() == [10, 11]
    assert runner.control_values[0, :2].tolist() == [1, 1]
