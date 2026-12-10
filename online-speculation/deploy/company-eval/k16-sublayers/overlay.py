"""Build a draft-only PyPTO overlay for the cf702309 K16 kernel layout."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from textwrap import indent

ARMS = {
    "base": ((), ()),
    "ffn-early4": ((), (4, 5, 6, 7)),
    "ffn-middle4": ((), (28, 29, 30, 31)),
    "ffn-late4": ((), (48, 49, 50, 51)),
    "gdn-middle3": ((28, 29, 30), ()),
    "full-middle1": ((31,), ()),
    "layer-middle4": (tuple(range(28, 32)), tuple(range(28, 32))),
}


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected kernel source around {old[:85]!r}")
    return source.replace(old, new, 1)


def predicate(name, skipped):
    lines = [f"                {name} = True"]
    for layer in skipped:
        lines.extend((f"                if layer == {layer}:",
                      f"                    {name} = False"))
    return "\n".join(lines) + "\n"


def make_overlay(draft, reduce, mixer, ffn):
    if not mixer and not ffn:
        return draft, reduce
    if any(i < 0 or i >= 63 for i in (*mixer, *ffn)):
        raise ValueError("Ablations must retain layer 63 and its two final reductions")
    final_epoch = 128 - len(set(mixer)) - len(set(ffn))
    loop = "            for offset in pl.range(group_layers):\n                layer = begin + offset\n"
    draft = replace_once(draft, loop, "            epoch = pl.cast(0, pl.INT32)\n" + loop
                         + predicate("run_mixer", sorted(set(mixer))) + predicate("run_ffn", sorted(set(ffn))))
    start = draft.index("                with pl.scope():\n", draft.index(loop))
    split = draft.index("                gate_up_w = pl.slice(packed_gate_up", start)
    end = draft.index("            if begin == 64 - group_layers:", split)
    mixer_body = draft[start:split].replace("offset * 2 + 1", "epoch")
    ffn_body = draft[split:end].replace("offset * 2 + 2", "epoch")
    if mixer_body.count("rank,\n") < 2 or ffn_body.count("rank,\n") < 3:
        raise ValueError("Unsupported TP reduction layout")
    post = mixer_body.index("                post = pl.slice(post_gamma,")
    mixer_body = (
        mixer_body[:post]
        + "                if run_ffn:\n"
        + indent(mixer_body[post:], "    ")
        + "                else:\n"
          "                    reduce_and_add(partial, comm_data, comm_signals, hidden, reduced, residual, rank,\n"
          "                                   epoch, width, width_second)\n"
    )
    # Both ranks take the same model-wide branches. Epochs count only actual reductions.
    replacement = (
        "                if run_mixer:\n"
        "                    epoch = epoch + 1\n"
        + indent(mixer_body, "    ")
        + "                else:\n"
          "                    if run_ffn:\n"
          "                        copy_rows(hidden, residual)\n"
          "                        post = pl.slice(post_gamma, [1, 5120], [layer, 0])\n"
          "                        rms_norm(residual, post, post_norm, 128)\n"
          "                if run_ffn:\n"
          "                    epoch = epoch + 1\n"
        + indent(ffn_body, "    ")
        + "                else:\n"
          "                    if run_mixer:\n"
          "                        copy_rows(residual, hidden)\n"
          "                    if use_fused_post_norm and fuse_conv_qk == 4:\n"
          "                        next_gamma = pl.slice(input_gamma, [1, 5120], [layer + 1, 0])\n"
          "                        rms_norm(hidden, next_gamma, normalized, 128)\n"
    )
    draft = draft[:start] + replacement + draft[end:]
    copy_def = """    @pl.jit.inline(auto_scope=False)
    def copy_rows(source: pl.Tensor, out: pl.InOut[pl.Tensor]):
        with pl.spmd(rows_per_dispatch, name_hint="orthrus_skip_residual"):
            row = pl.tile.get_block_idx()
            pl.store(pl.load(source, [row, 0], [1, 5120]), [row, 0], out)

"""
    anchor = "    @pl.jit(auto_scope=False)\n    def predict("
    draft = replace_once(draft, anchor, copy_def + anchor)
    draft = replace_once(draft, "    capture_index = -1 if capture_layer is None else capture_layer",
                         "    if group_layers != 64 or batch_size != 1 or capture_layer is not None:\n"
                         "        raise ValueError('Sublayer ablation requires frozen single-request draft')\n"
                         "    capture_index = -1 if capture_layer is None else capture_layer")
    draft = replace_once(draft, "tp_finish(comm_signals, rank, group_layers * 2)",
                         f"tp_finish(comm_signals, rank, {final_epoch})")
    if reduce.count("if epoch == 128:") != 2:
        raise ValueError("Unexpected row and group credit reset")
    reduce = reduce.replace("if epoch == 128:", f"if epoch == {final_epoch}:")
    return draft, reduce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory with the original draft.py and row_reduce.py")
    parser.add_argument("output", type=Path)
    parser.add_argument("arm", choices=ARMS)
    args = parser.parse_args()
    originals = [(args.source / name).read_text() for name in ("draft.py", "row_reduce.py")]
    mixer, ffn = ARMS[args.arm]
    draft, reduce = make_overlay(*originals, mixer, ffn)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, source in (("draft.py", draft), ("row_reduce.py", reduce)):
        compile(source, name, "exec")
        (args.output / name).write_text(source)
    metadata = dict(arm=args.arm, skipped_mixer=mixer, skipped_ffn=ffn,
                    final_epoch=128 - len(mixer) - len(ffn),
                    original_sha256=[sha256(s.encode()).hexdigest() for s in originals])
    (args.output / "overlay.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
