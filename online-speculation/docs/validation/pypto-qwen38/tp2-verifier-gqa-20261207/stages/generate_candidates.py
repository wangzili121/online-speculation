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
    source = source.replace("padding = pl.tile.full([8, 256]", f"padding = pl.tile.full([{2 * width}, 256]")
    source = source.replace("packed_row + 24", f"packed_row + {6 * width}")
    if slab != 16:
        source = source.replace("for slab in pl.range(8):", f"for slab in pl.range({128 // slab}):")
        source = source.replace("min(16, last_count - slab * 16)", f"min({slab}, last_count - slab * {slab})")
        source = source.replace("slab * 16", f"slab * {slab}")
        source = source.replace("[16, 256]", f"[{slab}, 256]")
    return source


def source_function(name):
    path = Path(model.__file__)
    source = path.read_text()
    lines = source.splitlines()
    node = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == name)
    start = min(decorator.lineno for decorator in node.decorator_list)
    return "\n".join(lines[start - 1:node.end_lineno]) + "\n"


def wide_scan():
    source = source_function("gqa_decode_page_scan")
    source = replace_once(source, "def gqa_decode_page_scan(", "def scan_q8(")
    source = replace_once(source, "packed_row = scan_task * 32", "packed_row = scan_task * query_rows")
    template = re.search(r"^\s+token3 =.*$", source, re.M).group()
    replacements = [template]
    for position in range(4, 8):
        replacements.append(template.replace("token3 =", f"token{position} =").replace("18.0", f"{6 * position}.0"))
    source = replace_once(source, template, "\n".join(replacements))
    lane = "pl.tile.add(pl.tile.add(token1, token2), token3)"
    for position in range(4, 8):
        lane = f"pl.tile.add({lane}, token{position})"
    return replace_once(source, "lane_token = pl.tile.add(pl.tile.add(token1, token2), token3)", f"lane_token = {lane}")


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
    source = replace_once(source, offset_line, f"decode_token_offset = {offset}")
    return replace_once(source, "\n    return out", "\n    return out, score_exchange, probability_exchange, value_exchange")


def instrumented_variant():
    source = block_variant(width=8, slab=32)
    source = replace_once(source, "def verify_q8_slab32(", "def verify_q8_stages(")
    source = replace_once(source, "out: pl.Tensor,", "out: pl.Tensor, trace: pl.Tensor,")
    scan_start = source.index("    scan_q8(")
    scan_end = source.index("    zero_tail(", scan_start)
    scan = """    out, scores, probability, values = pipelined_paged_workers(
        q, gate, ktail, vtail, counts, offsets, positions, slots, tables, kpool, vpool, out,
        layer, minimum_position, qpacked, gpacked, False, True, 64, 32, False, 64, 32, striped_prefill=False)
    # A single page per head means the first exchange slot is never recycled.
    with pl.spmd(4, name_hint="trace_gqa_first_page"):
        part = pl.tile.get_block_idx()
        task = part // 2
        lane_offset = part % 2 * 32
        qrow = task * 64 + lane_offset
        xrow = task * 192 + lane_offset
        for value_index in pl.range(5):
            trace_row = (value_index * 2 + task) * 64 + lane_offset
            if value_index == 0:
                pl.store(pl.cast(pl.load(qpacked, [qrow, 0], [32, 256]), pl.FP32), [trace_row, 0], trace)
            elif value_index == 1:
                pl.store(pl.cast(pl.load(gpacked, [qrow, 0], [32, 256]), pl.FP32), [trace_row, 0], trace)
            elif value_index == 2:
                pl.store(pl.cast(pl.load(scores, [xrow, 0], [32, 128]), pl.FP32), [trace_row, 0], trace)
            elif value_index == 3:
                pl.store(pl.cast(pl.load(probability, [xrow, 0], [32, 128]), pl.FP32), [trace_row, 0], trace)
            else:
                pl.store(pl.load(values, [xrow, 0], [32, 256]), [trace_row, 0], trace)
"""
    return source[:scan_start] + scan + source[scan_end:]


if __name__ == "__main__":
    variants = ((8, 32),)
    module = [
        "import pypto.language as pl\n"
        "from serving.model import MAX_MIXED_LAUNCH_BLOCKS, gqa_decode_page_scan, zero_tail\n"
        "from serving.model import GQA_SCORE_READY, GQA_PROBABILITY_READY, GQA_PV_READY\n",
        *(pack_variant(width=width, slab=slab) for width, slab in variants),
        pipelined_scan(),
        instrumented_variant(),
    ]
    path = Path("gqa_candidates.py")
    path.write_text("\n\n".join(module))
