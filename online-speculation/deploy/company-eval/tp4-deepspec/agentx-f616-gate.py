"""Validate an exploratory capacity probe or the 1800s fixed-tree launch gate."""
import argparse
import json
from importlib import import_module
from pathlib import Path

from blueprint import read_json

reuse = import_module('agentx-pr28-reuse')
REV = 'f616e3ea593e14153bee23790890d04f0ee1c03c'


def clean_window(cell):
    before, after = (read_json(cell / f'metrics-{b}.txt')['tp4']['speculative']
                     for b in ('before', 'after'))
    delta = {key: after[key] - before[key] for key in ('nonfinite_fallbacks', 'capacity_fallbacks')}
    profile = read_json(cell / 'aiperf/profile_export_aiperf.json')
    errors = dict(errors=0, cancelled=0, overflow=0, missing_output=0)
    completed = 0
    with (cell / 'aiperf/profile_export.jsonl').open() as stream:
        for line in stream:
            record = json.loads(line)
            meta = record['metadata']
            phase = str(meta.get('phase_kind') or meta.get('benchmark_phase') or '').lower()
            if 'profil' not in phase:
                continue
            errors['errors'] += bool(record.get('error'))
            errors['cancelled'] += bool(meta.get('was_cancelled'))
            errors['overflow'] += bool(meta.get('context_overflow_skip'))
            output = record.get('metrics', {}).get('output_sequence_length', {}).get('value')
            errors['missing_output'] += not isinstance(output, (int, float))
            completed += 1
    if not completed:
        raise ValueError('No formal request records to validate')
    for key in ('error_request_count', 'cancelled_request_count', 'context_overflow_count'):
        errors[key] = profile.get(key, {}).get('avg') or 0
    return dict(fallbacks=delta, errors=errors,
                clean=not any(delta.values()) and not any(errors.values()) and not profile.get('was_cancelled'))


def check(arm, slots, kv, probe=False):
    deployment = read_json(arm / 'deployment.json')
    expected = dict(max_active=slots, model_context=262144, step_budget=4096,
                    pypto_kv_admission_tokens=kv, physical_cards=[4, 5, 6, 7] if probe else [0, 1, 2, 3])
    graph = dict(block_size=16, verify_max_candidates=15, dual_view=False,
                 draft_window_tokens=8192, draft_window_policy='mean', compact_heap=True, reserve_prefill=False)
    if (not deployment['software'].startswith(REV + '/') or
            any(deployment.get(k) != v for k, v in expected.items()) or
            any(deployment['orthrus_config'].get(k) != v for k, v in graph.items())):
        raise ValueError('Unexpected Orthrus deployment')
    cell = arm / 'c32'
    receipt = read_json(cell / 'validation.json')
    window = clean_window(cell)
    passed = window['clean'] and (receipt.get('probe_pass') is True if probe else
                                   receipt.get('valid') is True and receipt.get('submission_valid') is True)
    return {**window, 'pass': passed, 'peak_hbm_gib': receipt.get('peak_hbm_gib')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--probe', action='store_true')
    p.add_argument('--kv', type=int, default=1638400)
    p.add_argument('--baseline', type=Path)
    p.add_argument('--trace', type=Path)
    p.add_argument('--model', type=Path)
    a = p.parse_args()
    result = check(a.arm, 8 if a.probe else 32, a.kv, a.probe)
    if not a.probe:
        if reuse.verify_baseline(a.baseline, a.trace, a.model, 32) != reuse.verify_formal(a.arm, 32):
            raise ValueError('Historical MTP3 invocation differs')
        if read_json(a.arm / 'trace.json') != read_json(a.trace):
            raise ValueError('Historical MTP3 trace differs')
    a.out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['pass'] else 1)


if __name__ == '__main__':
    main()
