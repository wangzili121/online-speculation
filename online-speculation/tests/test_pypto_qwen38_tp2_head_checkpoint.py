"""用不同形状的小张量核对所有发布 bank 的拆分和原始参数格式。"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("serving.runtime")
from blockspec.pypto_qwen38.oneserving_tp2 import rank_weights
from blockspec.pypto_qwen38.tp2_head_checkpoint import export_served_head, restore_tensor_layout


def key(layer, name):
    return f"layers.{layer}.attention.draft.{name}"


def test_full_checkpoint_banks_keep_layer_order_and_native_padding(tmp_path):
    from safetensors.torch import save_file

    projections = ("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight",
                   "in_proj_a.weight", "in_proj_b.weight")
    tensors = {}
    for layer in (0, 4, 3, 7):
        prefix = f"layers.{layer}.attention.draft."
        if layer % 4 == 3:
            shapes = {name: (2, 2) for name in ("q_proj.weight", "k_proj.weight",
                                              "v_proj.weight", "o_proj.weight")}
            shapes.update({name: (2,) for name in ("q_norm.weight", "k_norm.weight")})
        else:
            shapes = {name: (2, 2) for name in projections}
            shapes.update({"conv1d.weight": (2, 1, 4), "A_log": (24,), "dt_bias": (24,), "norm.weight": (2,)})
        for name, shape in shapes.items():
            tensors[prefix + name] = torch.full(shape, layer + 1, dtype=torch.bfloat16)
    path = tmp_path / "rank0.safetensors"
    save_file(tensors, path)
    banks = list(rank_weights(path, (0, 4), (3, 7)))
    assert banks[0][:, 0].tolist() == [1, 1, 5, 5]
    assert banks[3][[0, 2, 128, 130], 0].tolist() == [1, 0, 5, 0]
    assert banks[5][:, 0].tolist() == [1] * 4 + [5] * 4
    assert banks[6].dtype == torch.float32 and banks[6][:, [0, 24]].tolist() == [[1, 0], [5, 0]]
    assert banks[9][:, 0].tolist() == [4, 4, 8, 8]
    assert banks[12][:, 0].tolist() == [5, 9]


def fixture():
    tensors = {}
    banks = [torch.arange(3 * n * 2, dtype=torch.bfloat16).reshape(3 * n, 2)
             for n in (5, 3, 5, 4, 4)]
    banks += [torch.arange(3 * 4 * 5, dtype=torch.bfloat16).reshape(12, 5),
              torch.arange(12, dtype=torch.float32).reshape(3, 4),
              torch.arange(12, dtype=torch.bfloat16).reshape(3, 4),
              torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)]
    for layer in (60, 61, 62):
        for name, shape in (("in_proj_qkv.weight", (5, 2)), ("in_proj_z.weight", (3, 2)),
                            ("out_proj.weight", (5, 2)), ("in_proj_a.weight", (2, 2)),
                            ("in_proj_b.weight", (2, 2)), ("conv1d.weight", (5, 1, 4)),
                            ("A_log", (2,)), ("dt_bias", (2,)), ("norm.weight", (2,))):
            tensors[key(layer, name)] = torch.zeros(shape, dtype=torch.float32 if name == "A_log" else torch.bfloat16)
    for i, name in enumerate(("q_proj.weight", "k_proj.weight", "v_proj.weight")):
        tensors[key(63, name)] = torch.zeros(2, 2, dtype=torch.bfloat16)
        banks.append(torch.full((2, 2), i + 4, dtype=torch.bfloat16))
    for name in ("q_norm.weight", "k_norm.weight"):
        tensors[key(63, name)] = torch.zeros(2, dtype=torch.bfloat16)
        banks.append(torch.tensor([[1.25, .75]], dtype=torch.float32))
    tensors[key(63, "o_proj.weight")] = torch.zeros(2, 2, dtype=torch.bfloat16)
    banks.append(torch.full((2, 2), 9, dtype=torch.bfloat16))
    return tensors, banks


def test_all_three_gdn_layers_keep_their_own_slices_and_remove_padding():
    tensors, banks = fixture()
    actual = restore_tensor_layout(tensors, banks)
    for i, layer in enumerate((60, 61, 62)):
        assert torch.equal(actual[key(layer, "in_proj_qkv.weight")], banks[0][5 * i:5 * (i + 1)])
        assert torch.equal(actual[key(layer, "in_proj_a.weight")], banks[3][4 * i:4 * i + 2])
        assert torch.equal(actual[key(layer, "conv1d.weight")].squeeze(1).T, banks[5][4 * i:4 * (i + 1)])
        assert torch.equal(actual[key(layer, "A_log")], banks[6][i, :2])
        assert torch.equal(actual[key(layer, "norm.weight")], banks[8][i])


def test_last_one_export_preserves_original_gdn_tensors():
    tensors, banks = fixture()
    original = tensors[key(61, "in_proj_qkv.weight")]
    result = restore_tensor_layout(tensors, [None] * 9 + banks[9:])
    assert result[key(61, "in_proj_qkv.weight")] is original
    assert torch.equal(result[key(63, "q_norm.weight")], torch.tensor([.25, -.25], dtype=torch.bfloat16))
    assert torch.equal(result[key(63, "o_proj.weight")], banks[14])


@pytest.mark.parametrize("active,pending,stride,published", [(True, None, None, 1),
    (False, object(), None, 1), (False, None, 16, 1), (False, None, None, 0)])
def test_export_rejects_live_or_unpublished_state_before_writing(tmp_path, active, pending, stride, published):
    trainer = SimpleNamespace(runner=SimpleNamespace(requests={"r": {}} if active else {}),
                              stride=stride, pending_update=pending, published_version=published, initial_step=0)
    with pytest.raises(RuntimeError, match="idle serving"):
        export_served_head(trainer, tmp_path / "head")
    assert not (tmp_path / "head").exists()
