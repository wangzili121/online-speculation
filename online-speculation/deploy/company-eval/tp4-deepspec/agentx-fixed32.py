"""Validate actual complete custom 32-tree replay and compare frozen source requests."""
from collections import Counter
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text())


def record_identity(record):
    meta = record["metadata"]
    values = [meta.get(key) for key in ("source_trace_id", "source_kind", "source_outer_idx",
                                       "source_inner_idx", "agent_depth", "turn_index")]
    if values[0] is None or values[-1] is None:
        raise ValueError("Missing source identity/turn in fixed-tree record")
    return tuple(values)


def check(cell, profile):
    manifest = load(cell / "fixed-trees.json")
    roots, children, sources = set(), set(), Counter()
    output_tokens = 0
    errors = cancellations = warmup_records = 0
    with (cell / "aiperf/profile_export.jsonl").open() as stream:
        for line in stream:
            record=json.loads(line)
            meta=record["metadata"]
            phase=str(meta.get("phase_kind") or meta.get("benchmark_phase") or "").lower()
            if "warmup" in phase:
                warmup_records += 1
                continue
            if "profil" not in phase:
                continue
            root=meta.get("root_correlation_id")
            depth=meta.get("agent_depth")
            corr=meta.get("x_correlation_id")
            if not root or depth is None or not corr:
                raise ValueError("Fixed-tree record lacks tree/session identity")
            roots.add(root)
            if depth>0:
                children.add(corr)
            errors += bool(record.get("error"))
            cancellations += bool(meta.get("was_cancelled"))
            output=record.get("metrics",{}).get("output_sequence_length",{}).get("value")
            if not isinstance(output,(float,int)):
                raise ValueError("Fixed-tree request lacks output token count")
            sources[(record_identity(record),int(output))]+=1
            output_tokens+=int(output)
    events=profile.get("agentx_tree_drains",[])
    drains=[d["root_correlation_id"] for d in events]
    before=load(cell/"metrics-before.txt")["_agentx_capture"]["boundary_ns"]
    after=load(cell/"metrics-after.txt")["_agentx_capture"]["boundary_ns"]
    last=max((event["time_ns"] for event in events),default=before)
    drain_wall_s=(last-before)/1e9
    complete=(before<last<=after and len(roots)==manifest["roots"]==32 and len(children)==manifest["children"]==187
              and sum(sources.values())==manifest["requests"]==4198 and len(drains)==32 and set(drains)==roots
              and not errors and not cancellations and not warmup_records
              and not profile.get("was_cancelled"))
    result=dict(complete=complete,roots=len(roots),children=len(children),requests=sum(sources.values()),
                output_tokens=output_tokens,drained=len(set(drains)),errors=errors,
                cancelled=cancellations,warmup_requests=warmup_records,
                drain_wall_s=drain_wall_s,
                output_tok_s=output_tokens/drain_wall_s if drain_wall_s>0 else None)
    return result,sources


def compare(a,b):
    a_manifest=load(a/"fixed-trees.json")
    b_manifest=load(b/"fixed-trees.json")
    if a_manifest!=b_manifest:
        raise ValueError("Fixed-tree plans differ")
    a_result,a_sources=check(a,load(a/"aiperf/profile_export_aiperf.json"))
    b_result,b_sources=check(b,load(b/"aiperf/profile_export_aiperf.json"))
    if not a_result["complete"] or not b_result["complete"] or a_sources!=b_sources:
        raise ValueError("Fixed-tree replays do not contain the same completed source requests and output lengths")
    return dict(orth=a_result,mtp3=b_result,matched_requests=sum(a_sources.values()))


if __name__=="__main__":
    a,b=map(Path,sys.argv[1:3])
    result=compare(a,b)
    print(json.dumps(result,indent=2))
