"""Read formal AgentX C32 artifacts and distinguish workload, KV pressure and decode tails."""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def value(record, key):
    x = record.get('metrics', {}).get(key, {}).get('value')
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def delta(before, after, key):
    a, b = before.get(key), after.get(key)
    return b - a if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b >= a else None


def ratio(a, b, scale=1):
    return scale * a / b if a is not None and b else None


def fmt(x):
    return '—' if x is None else (f'{x:.2f}' if isinstance(x, float) else str(x))


def emit(label, fields):
    print(label, ' '.join(f'{k}={fmt(v)}' for k, v in fields.items()))


def arm(root, backend):
    cell = root / 'formal-c32' / backend / 'c32'
    before, after = (read(cell / f'metrics-{boundary}.txt') for boundary in ('before', 'after'))
    left, right = before['tp4'], after['tp4']
    ca, cb = left['cache'], right['cache']
    start = before['_agentx_capture']['boundary_ns']
    end = after['_agentx_capture']['boundary_ns']
    if end <= start:
        raise ValueError(f'Invalid formal window {cell}')
    wall = (end - start) / 1e9
    rows = []
    for line in (cell / 'aiperf/profile_export.jsonl').open():
        r = json.loads(line)
        meta = r.get('metadata', {})
        phase = str(meta.get('phase_kind') or meta.get('benchmark_phase') or '').lower()
        if (phase and 'profil' not in phase) or r.get('error') or meta.get('was_cancelled'):
            continue
        s, e = meta.get('request_start_ns'), meta.get('request_end_ns')
        ttft, out, ninput = (value(r, key) for key in ('time_to_first_token','output_sequence_length','input_sequence_length'))
        if not all(isinstance(x, (float, int)) for x in (s, e, ttft, out)) or e < s or out <= 0:
            continue
        first = min(e, max(s, s + int(ttft * 1e6)))
        duration = value(r, 'decode_duration')
        tpot = ratio(duration, out - 1) if out > 1 else None
        key = tuple(meta.get(k) for k in ('source_trace_id','source_kind','source_outer_idx','source_inner_idx','turn_index','agent_depth'))
        rows.append(dict(start=s, end=e, first=first, ttft=ttft, output=out, input=ninput,
                         duration=duration, tpot=tpot, key=key if key[0] else None))
    if not rows:
        raise ValueError(f'No completed formal records {cell}')
    def overlap(a, b):
        return max(0, min(b, end) - max(a, start)) / 1e9
    pre = sum(overlap(r['start'], r['first']) for r in rows)
    post = sum(overlap(r['first'], r['end']) for r in rows)
    output = sum(r['output'] for r in rows)
    prefill = delta(ca, cb, 'prefill_tokens_computed')
    queries = delta(ca, cb, 'prefix_cache_queries_tokens')
    hits = delta(ca, cb, 'prefix_cache_hits_tokens')
    decoded = [r for r in rows if r['tpot'] is not None]
    slow = [r for r in decoded if r['tpot'] > 200]
    weighted_tpot = ratio(sum(r['duration'] for r in decoded), sum(r['output'] - 1 for r in decoded))
    sample_path = cell / 'runtime-samples.jsonl'
    samples = [json.loads(line) for line in sample_path.open()] if sample_path.is_file() else []
    active = [r['active'] for r in samples if isinstance(r.get('active'), (int,float))]
    queued = [r['queued'] for r in samples if isinstance(r.get('queued'), (int,float))]
    occupancy = [r['kv_admitted_tokens'] / r['kv_admission_budget_tokens'] for r in samples
                 if isinstance(r.get('kv_admitted_tokens'), (int,float)) and r.get('kv_admission_budget_tokens',0)>0]
    la, lb = left.get('speculative', {}), right.get('speculative', {})
    verify, draft = delta(la,lb,'verify_ms'), delta(la,lb,'draft_ms')
    calls = delta(la,lb,'closed_loop_calls')
    rounds = delta(la,lb,'rounds')
    deployment = read(cell.parent / 'deployment.json')
    label = deployment['software'].split('/')[0][:7] + '/' + backend
    emit(label+' workload',dict(window_s=wall,completed=len(rows),out=output,out_per_req=output/len(rows),
                                prefill=prefill,prefill_per_out=ratio(prefill,output),server_hit_pct=ratio(hits,queries,100)))
    emit(label+' latency',dict(ttft_mean_ms=mean(r['ttft'] for r in rows),weighted_tpot_ms=weighted_tpot,
                               slow_out_pct=ratio(sum(r['output'] for r in slow),sum(r['output'] for r in decoded),100),
                               pre_slots=pre/wall,decode_slots=post/wall,decode_req_s=post))
    emit(label+' KV',dict(samples=len(occupancy),active_mean=mean(active) if active else None,
                          queued_mean=mean(queued) if queued else None,admitted_peak_pct=100*max(occupancy) if occupancy else None,
                          admitted_ge95_pct=ratio(sum(v>=.95 for v in occupancy),len(occupancy),100),
                          stalls=delta(ca,cb,'decode_grant_stalls'),closed_loop_s=(verify+draft)/1000 if verify is not None and draft is not None else None,
                          rounds_per_call=ratio(rounds,calls),calls=calls))
    return rows


def unique(rows):
    groups = defaultdict(list)
    for row in rows:
        if row['key'] is not None:
            groups[row['key']].append(row)
    return {k:v[0] for k,v in groups.items() if len(v)==1}


def compare(base, new):
    a,b=unique(base),unique(new)
    pairs=[(a[k],b[k]) for k in a.keys() & b.keys() if a[k]['input'] is not None and a[k]['input']==b[k]['input']
           and a[k]['output']==b[k]['output'] and a[k]['tpot'] is not None and b[k]['tpot'] is not None]
    emit('Matched source/same input+output length',dict(n=len(pairs),
        tpot_median_delta_ms=median(y['tpot']-x['tpot'] for x,y in pairs) if pairs else None,
        tpot_win_pct=ratio(sum(y['tpot']<x['tpot'] for x,y in pairs),len(pairs),100),
        ttft_median_delta_ms=median(y['ttft']-x['ttft'] for x,y in pairs) if pairs else None))


if __name__ == '__main__':
    current=Path(sys.argv[1])
    baseline=arm(current,'mtp3')
    if len(sys.argv)>2:
        arm(Path(sys.argv[2]),'orthrus')
    latest=arm(current,'orthrus')
    compare(baseline,latest)
