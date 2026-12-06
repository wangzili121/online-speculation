"""Check the borrowed slab layout and RoPE rows at page and context boundaries."""

from itertools import accumulate
from types import SimpleNamespace

import numpy as np
from serving.runtime import TensorParallelRunner


def main():
    rng = np.random.default_rng(3827)
    table = rng.integers(0, 65536, (2, 8192, 64), dtype=np.uint16)
    fields = ("ids", "row_sequences", "counts", "row_offsets", "positions", "slots",
              "proposal_scores", "proposal_tokens")
    fake = SimpleNamespace(
        _decode_host_arrays={name: np.zeros(256, dtype=np.int32) for name in fields},
        _decode_rope_table=table, _decode_rope=np.zeros((2, 4, 2 * 128 * 64), dtype=np.uint16),
        requests={str(i): {"slot":31-i} for i in range(8)},
    )
    for counts, positions, steps in (
        ((1,), (8191,), 0),
        ((0, 1, 32, 7), (0, 1023, 255, 8192 - 7), 0),
        ((3, 2, 4), (125, 126, 8192 - 7), 3),
        ((1,), (0,), 0),
    ):
        total = sum(counts)
        rows = (total + 15) // 16 * 16
        batch = 4
        sequences = [list(range(100+i*32, 100+i*32+n)) for i,n in enumerate(counts)]
        offsets = [0, *accumulate(counts[:-1])]
        slots = [SimpleNamespace(request=SimpleNamespace(request_id=str(i))) for i in range(len(counts))]
        arrays = fake._decode_host_arrays
        for name, array in arrays.items():
            array.fill(12345)
        fake._decode_rope.fill(12345)
        TensorParallelRunner._pack_model_inputs(fake, slots, sequences, positions,
                                               counts, offsets, batch, rows, total, steps)
        sizes = dict(ids=rows, row_sequences=rows, counts=batch, row_offsets=batch,
                     positions=batch, slots=batch)
        expected = {name: np.zeros((2, width), dtype=np.int32) for name, width in sizes.items()}
        expected["row_offsets"].fill(total)
        expected["row_sequences"].fill(-1)
        rope = np.zeros((2, steps+1, 2, rows, 64), dtype=np.uint16)
        rope[0].fill(0x3f80)
        for i, (count, offset, position) in enumerate(zip(counts, offsets, positions, strict=True)):
            expected["row_offsets"][:, i] = offset
            if count == 0:
                continue
            expected["ids"][:, offset:offset+count] = sequences[i]
            expected["counts"][:, i] = count
            expected["row_sequences"][:, offset:offset+count] = i
            expected["positions"][:, i] = position
            expected["slots"][:, i] = 31-i
            for step in range(steps+1):
                rope[:, step, :, offset:offset+count] = table[:, None, position+step:position+step+count]
        for name, value in expected.items():
            np.testing.assert_array_equal(arrays[name][:value.size].reshape(value.shape), value)
        np.testing.assert_array_equal(fake._decode_rope[:, :steps+1, :2*rows*64].reshape(rope.shape), rope)
        assert np.all(arrays["proposal_tokens"] == -1)
        assert np.all(arrays["proposal_scores"] == 0)
    print("Packing bytes agree for 4 rectangular views including 8K and recycled scratch.")


if __name__ == "__main__":
    main()
