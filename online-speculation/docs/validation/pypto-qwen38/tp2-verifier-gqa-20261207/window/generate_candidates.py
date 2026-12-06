"""Build the two variants from the exact deployed verifier implementations."""

import ast
from pathlib import Path
import re

from serving import model


def replace_once(source, old, new):
    assert source.count(old) == 1, old
    return source.replace(old, new)


def pack_variant(*, width, slab):
    source = source_function("gqa_decode_pack")
    source = replace_once(source, "def gqa_decode_pack(", f"def pack_q{width}_slab{slab}(")
    source = replace_once(source, "packed_row = pack_task * 32", f"packed_row = pack_task * {8 * width}")
    source = replace_once(source, "if count <= 4:", f"if count <= {width}:")
    source = replace_once(source, "for token in pl.range(4):", f"for token in pl.range({width}):")
    source = source.replace("padding = pl.tile.full([8, 256]", f"padding = pl.tile.full([{8 * width - 6 * width}, 256]")
    source = source.replace("packed_row + 24", f"packed_row + {6 * width}")
    if slab != 16:
        start = source.index("                    for slab in")
        body, tail = source[:start], source[start:]
        tail = tail.replace("for slab in pl.range(8):", f"for slab in pl.range({128 // slab}):")
        tail = tail.replace("min(16, last_count - slab * 16)", f"min({slab}, last_count - slab * {slab})")
        tail = tail.replace("slab * 16", f"slab * {slab}")
        tail = tail.replace("[16, 256]", f"[{slab}, 256]")
        source = body + tail
    return source


def source_function(name):
    path = Path(model.__file__)
    source = path.read_text()
    lines = source.splitlines()
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
    start = min(decorator.lineno for decorator in node.decorator_list)
    return "\n".join(lines[start - 1:node.end_lineno]) + "\n"


def block_variant(*, width, slab):
    source = source_function("verify_attention_groups")
    source = replace_once(source, "def verify_attention_groups(", f"def verify_q{width}_slab{slab}(")
    source = replace_once(source, "gqa_decode_pack(q, gate,", f"pack_q{width}_slab{slab}(q, gate,")
    if width == 4:
        return source
    grouping_start = source.index("    groups =")
    allocation_start = source.index("    qpacked =", grouping_start)
    source = source[:grouping_start] + "    groups = pl.tensor.dim(counts, 0)\n" + source[allocation_start:]
    source = source.replace("[groups * 64, 256]", "[groups * 128, 256]")
    source = source.replace("group_counts, group_offsets, group_positions, group_slots", "counts, offsets, positions, slots")
    source = source.replace("group_counts, group_offsets,", "counts, offsets,")
    source = source.replace("group_positions, group_slots,", "positions, slots,")
    source = source.replace("gqa_decode_page_scan(", "scan_q8(").replace("minimum_position, True, 32)", "minimum_position, True, 64)")
    return source


def pipelined_scan():
    source = source_function("gqa_paged_workers")
    source = replace_once(source, "def gqa_paged_workers(", "def pipelined_paged_workers(")
    source = replace_once(source, "decode_count <= 4", "decode_count * 6 <= decode_rows")
    source = source.replace("task * 32", "task * decode_rows")
    template = re.search(r"^ +decode_token3 =.*$", source, re.M).group()
    lines = [template]
    for token in range(4, 8):
        lines.append(template.replace("decode_token3 =", f"decode_token{token} =").replace("18.0", f"{token * 6}.0"))
    source = replace_once(source, template, "\n".join(lines))
    offset = "pl.tile.add(pl.tile.add(decode_token1, decode_token2), decode_token3)"
    offset_line = f"decode_token_offset = {offset}"
    for token in range(4, 8):
        offset = f"pl.tile.add({offset}, decode_token{token})"
    return replace_once(source, offset_line, f"decode_token_offset = {offset}")


def pipelined_variant(width):
    slab = 16 if width == 4 else 32
    source = block_variant(width=width, slab=slab)
    source = replace_once(source, f"def verify_q{width}_slab{slab}(", f"def verify_q{width}_pipeline(")
    scan_start = source.index("    gqa_decode_page_scan(" if width == 4 else "    scan_q8(")
    scan_end = source.index("    zero_tail(", scan_start)
    controls = "group_counts, group_offsets, group_positions, group_slots" if width == 4 else "counts, offsets, positions, slots"
    scan = (
        f"    pipelined_paged_workers(q, gate, ktail, vtail, {controls}, tables, kpool, vpool, out, "
        f"layer, minimum_position, qpacked, gpacked, False, True, {8 * width}, {4 * width}, False, 64, 32, striped_prefill=False)\n"
    )
    return source[:scan_start] + scan + source[scan_end:]


def baseline_per_page_mask():
    source = source_function("gqa_decode_page_scan")
    source = replace_once(source, "def gqa_decode_page_scan(", "def scan_page_local_mask(")
    full_mask = (
        "                    visible_columns = pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0)\n"
        "                    full_page_mask = pl.tile.row_expand_mul(visible_columns, query_mask)\n"
    )
    source = replace_once(source, full_mask, "")
    local_mask = (
        "                            visible_columns = pl.tile.full([query_rows, 128], dtype=pl.FP32, value=1.0)\n"
        "                            valid, = pl.yield_(pl.tile.row_expand_mul(visible_columns, query_mask))"
    )
    source = replace_once(source, "                            valid, = pl.yield_(full_page_mask)", local_mask)
    return source


def baseline_variant():
    source = block_variant(width=4, slab=16)
    source = replace_once(source, "def verify_q4_slab16(", "def verify_q4_page_local_mask(")
    return replace_once(source, "gqa_decode_page_scan(", "scan_page_local_mask(")


if __name__ == "__main__":
    variants = ((4, 16), (8, 32))
    module = [
        "import pypto.language as pl\n"
        "from serving.model import MAX_MIXED_LAUNCH_BLOCKS, gqa_decode_page_scan, zero_tail\n"
        "from serving.model import GQA_SCORE_READY, GQA_PROBABILITY_READY, GQA_PV_READY\n",
        *(pack_variant(width=width, slab=slab) for width, slab in variants),
        baseline_per_page_mask(),
        baseline_variant(),
        pipelined_scan(),
        pipelined_variant(4),
        pipelined_variant(8),
    ]
    path = Path("gqa_candidates.py")
    path.write_text("\n\n".join(module))
