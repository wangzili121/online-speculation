"""PR27 smoke gate and same-cohort historical vLLM comparison."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def smoke(root):
    for c, minimum in ((1, 60), (4, 120)):
        result = read(root / 'mtp3' / 'gsm8k' / f'c{c}.json')
        s = result['summary']
        p = result['provenance']
        if (not p.get('launch', '').startswith('6b92820d710279e443614bd197ee8af150765760/')
                or p.get('concurrency') != c or (os.getenv('NPU_DEVICES') and p.get('cards') != os.environ['NPU_DEVICES'])
                or p.get('diagnostic_sample_count') != 8 or s['requests'] != 8
                or s['tok_s'] <= minimum or s.get('errors', 0) or s.get('cancelled', 0)
                or s.get('target_replay_mismatches', 0) or s.get('target_batch_launches', 0) <= 0
                or s.get('prefix_fallbacks') != 0):
            raise SystemExit(f'PR27 smoke FAILED C{c}: {s}')
        print(f'PR27 smoke PASS C{c}: {s["tok_s"]:.2f} tok/s, batch launches={s.get("target_batch_launches")}')


def baseline_index(roots):
    index = {}
    for root in roots:
        for path in root.glob('**/mtp3/*/c*.json'):
            try:
                r = read(path)
                p = r['provenance']
                if (p['launch'].startswith('quay.io/ascend/vllm-ascend:v0.32.0rc1/sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1/mtp3/tp4/')
                        and p['output_policy'] == 'natural' and not p['smoke'] and 'core_profile' in p
                        and r['summary']['requests'] > 0 and r['summary']['tok_s'] > 0
                        and r['summary'].get('preemptions') == 0
                        and r['summary'].get('client_peak_in_flight') == p['concurrency']
                        and not r.get('resources', {}).get('sample_errors')):
                    key = tuple(p[k] for k in ('fixture_sha256', 'host', 'cards', 'dataset', 'concurrency', 'context', 'max_tokens', 'temperature', 'top_p'))
                    index.setdefault(key, []).append((path, r))
            except (OSError, KeyError, ValueError, TypeError):
                continue
    return index


def match(index, orth):
    p = orth['provenance']
    key = tuple(p[k] for k in ('fixture_sha256', 'host', 'cards', 'dataset', 'concurrency', 'context', 'max_tokens', 'temperature', 'top_p'))
    for path, base in index.get(key, []):
        b = base['provenance']
        if (b['model_files'] != p['model_files'] or
                [(r['id'], r['prompt_tokens']) for r in base['requests']] != [(r['id'], r['prompt_tokens']) for r in orth['requests']]):
            continue
        old, new = b['core_profile'], p['core_profile']
        if any(old.get(f) != new.get(f) for f in ('slots', 'context', 'output', 'vllm_step')):
            continue
        return path, base['summary']['tok_s']
    return None, None


def report(root, roots, suite):
    index = baseline_index(roots)
    output = root / f'{suite}-summary.tsv'
    columns = ['mode','dataset','C','native_mtp3_tok/s','orth_tok/s','orth_vs_native_pct',
               'native_TTFT_ms','orth_TTFT_ms','native_TPOT_ms','orth_TPOT_ms','native_accept','orth_accept',
               'vllm_mtp3_tok/s','orth_vs_vllm_pct','vllm_source','output_length_differences','native_errors',
               'native_cancelled','native_replay_mismatches','native_batch_requests','native_pool_pages','page_tokens','native_available_KV_tokens',
               'native_sampled_active','native_sampled_waiting','native_preemptions','orth_capacity_fallback','orth_KV_wait','status']
    def fmt(value):
        return '—' if value is None or value == '' else f'{float(value):.2f}'
    tmp = output.with_suffix('.tmp')
    with tmp.open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(columns)
        for stage in sorted((root/suite).glob('*/*-full*/c*')):
            mode = stage.parent.parent.name
            done = set()
            csv_path = stage/'summary.csv'
            if csv_path.is_file():
                with csv_path.open() as f:
                    for row in csv.DictReader(f):
                        d, c = row['dataset'], row['concurrency']
                        done.add(f'{d}/c{c}')
                        orth = read(stage/'orthrus'/d/f'c{c}.json')
                        path, rate = match(index, orth)
                        fields = ['mtp3_tok_s','orthrus_tok_s','orthrus_vs_mtp3_pct','mtp3_ttft_ms_mean','orthrus_ttft_ms_mean','mtp3_tpot_ms_mean','orthrus_tpot_ms_mean','mtp3_draft_accepted_per_round','orthrus_draft_accepted_per_round']
                        extras = ['output_length_differences','mtp3_errors','mtp3_cancelled','mtp3_target_replay_mismatches','mtp3_target_batch_requests','mtp3_pool_pages','pypto_page','mtp3_available_tokens','mtp3_sampled_running','mtp3_sampled_waiting','mtp3_preemptions','orthrus_capacity_fallbacks','orthrus_decode_grant_stalls']
                        gain = (float(row['orthrus_tok_s'])/rate-1)*100 if rate and row.get('resource_status') == 'PASS' else None
                        writer.writerow([mode,d,c,*[fmt(row.get(k)) for k in fields],fmt(rate),fmt(gain),str(path) if path else '—',*[fmt(row.get(k)) for k in extras],(row.get('resource_status','')+' '+row.get('resource_notes','')).strip()])
            plan = stage/'kv-effective.json'
            if not plan.is_file(): plan = stage/'kv-plan.json'
            if plan.is_file():
                for cell, value in read(plan).items():
                    if cell in done: continue
                    d,c = cell.rsplit('/c',1)
                    status = f"{value['status']} {value.get('reason','')} ({value['required_tokens']}/{value['budget']})"
                    writer.writerow([mode,d,c,*['—']*(len(columns)-4),status])
    tmp.replace(output)
    print(output.read_text(), end='')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--suite',choices=('deepspec','longswe','speed'))
    parser.add_argument('--historical',type=Path,nargs='*',default=[])
    args = parser.parse_args()
    if args.smoke: smoke(args.root)
    else: report(args.root,args.historical,args.suite)
