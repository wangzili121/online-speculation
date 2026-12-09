"""Device-to-device copy of one Qwen3.8 branch's convolution and GDN state."""

import pypto.language as pl


@pl.jit.inline
def copy_state_rows(source: pl.Scalar[pl.INT32], dest: pl.Scalar[pl.INT32],
                    conv: pl.Tensor, gdn: pl.Tensor):
    conv_rows = pl.reshape(conv, [32 * 48 * 4, 5120])
    gdn_rows = pl.reshape(gdn, [32 * 48 * 24 * 128, 128])
    with pl.spmd(48, name_hint="ubtree_fork_conv_and_gdn"):
        layer = pl.tile.get_block_idx()
        conv_src = (source * 48 + layer) * 4
        conv_dst = (dest * 48 + layer) * 4
        for col in pl.range(20):
            first = col * 256
            conv_rows[conv_dst:conv_dst + 4, first:first + 256] = pl.slice(
                conv_rows, [4, 256], [conv_src, first])
        gdn_src = (source * 48 + layer) * 24 * 128
        gdn_dst = (dest * 48 + layer) * 24 * 128
        for slab in pl.range(48):
            offset = slab * 64
            gdn_rows[gdn_dst + offset:gdn_dst + offset + 64, 0:128] = pl.slice(
                gdn_rows, [64, 128], [gdn_src + offset, 0])
    return conv, gdn


@pl.jit
def copy_state(slots: pl.Tensor[[32], pl.INT32],
               conv: pl.InOut[pl.Tensor[[32, 48, 4, 5120], pl.BF16]],
               gdn: pl.InOut[pl.Tensor[[32, 48, 24, 128, 128], pl.FP32]]):
    copy_state_rows(pl.read(slots, [0]), pl.read(slots, [1]), conv, gdn)


@pl.jit.host
def copy_state_host(slots: pl.Tensor[[2, 32], pl.INT32],
                    conv: pl.InOut[pl.Tensor[[2, 32, 48, 4, 5120], pl.BF16]],
                    gdn: pl.InOut[pl.Tensor[[2, 32, 48, 24, 128, 128], pl.FP32]]):
    for rank in pl.range(2):
        copy_state(slots[rank], conv[rank], gdn[rank], device=rank)
