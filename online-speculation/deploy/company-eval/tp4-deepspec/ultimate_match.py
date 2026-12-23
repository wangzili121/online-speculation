"""One immutable native-MTP3 length vector per dataset, shared by every C and both arms."""
import json
from pathlib import Path

import core_profile
from prepare import digest, write_json

PR28 = '27b5d34e7ba4cc5dcc472c8e8fd0e436c82d43bf'
POLICY = 'fixed_native_mtp_reference'


def ref_path(root, dataset):
    return root/'mtp3-natural'/dataset/'reference.json'


def validate_reference(path, dataset, rows, header, mtp_launch=None):
    raw = path.read_bytes()
    payload = json.loads(raw)
    p = payload['provenance']
    fields = ('fixture_sha256','model_files','host','cards','context','max_tokens','temperature','top_p','core_profile')
    if (p.get('dataset') != dataset or p.get('arm') != 'mtp3' or p.get('output_policy') != 'natural'
            or p.get('smoke') is not False or not p.get('launch','').startswith(PR28+'/')
            or '/native-mtp3/tp4/' not in p['launch'] or any(p.get(k) != header.get(k) for k in fields)
            or (mtp_launch is not None and p['launch'] != mtp_launch)):
        raise ValueError(f'Mismatched frozen native-MTP3 length reference: {path}')
    records = payload['requests']
    if [(r['id'],len(r['tokens'])) for r in rows] != [(r['id'],r['prompt_tokens']) for r in records]:
        raise ValueError(f'Length reference prompt IDs or token counts differ: {path}')
    lengths = [r['completion_tokens'] for r in records]
    if any(type(n) is not int or not 1 <= n <= header['max_tokens'] for n in lengths):
        raise ValueError(f'Invalid fixed output lengths: {path}')
    return [dict(row,fixed_output_tokens=n) for row,n in zip(rows,lengths)], digest(raw)


def fixed_plan(fixture, profile, counts, rows_by_dataset, available):
    """Use per-question fixed output lengths and the shared usable pool."""
    matched = dict(fixture,rows=dict(fixture['rows'],**rows_by_dataset))
    plan = core_profile.capacity_plan(matched,dict(profile,kv=available),counts)
    for cell, entry in plan.items():
        dataset = cell.rsplit('/c',1)[0]
        if dataset not in rows_by_dataset:
            if entry['status'] == 'READY':
                raise ValueError(f'No native natural length reference for {cell}')
    return plan


def check_results(base, orthrus, rows, reference_hash):
    expected = [(r['id'],r['fixed_output_tokens']) for r in rows]
    for arm in (base, orthrus):
        p = arm['provenance']
        if (p.get('output_policy') != POLICY or p.get('length_reference_sha256') != reference_hash or
                [(r['id'],r['completion_tokens']) for r in arm['requests']] != expected):
            raise ValueError('Both arms must exactly match the frozen native-MTP3 length vector')


def seed_baseline(source, dest, fixture, profile, host, cards, image):
    """Import only matching equal-length native results; the live runner rechecks exact launch identity."""
    if not source.is_dir() or not (source/'fixture.json').is_file() or (source/'fixture.json').read_bytes() != fixture.read_bytes():
        return 0
    data = json.loads(fixture.read_bytes())
    header = dict(fixture_sha256=digest(fixture.read_bytes()), model_files=data['model_files'],host=host,cards=cards,
                  context=data['context'],max_tokens=data['max_tokens'],temperature=0,top_p=1,core_profile=profile)
    imported = 0
    receipt_path = dest/"ultimate-mtp3-reuse.json"
    receipt = json.loads(receipt_path.read_bytes()) if receipt_path.is_file() else {}
    for dataset, rows in data['rows'].items():
        ref = ref_path(source,dataset)
        if not ref.is_file():
            continue
        try:
            fixed, h = validate_reference(ref,dataset,rows,header)
            ref_prov = json.loads(ref.read_bytes())['provenance']
            if not ref_prov['launch'].startswith(f'{PR28}/{image}/native-mtp3/tp4/'):
                continue
        except (OSError, ValueError, KeyError, TypeError):
            continue
        candidates = []
        for f in (source/'mtp3'/dataset).glob('c*.json'):
            try:
                payload = json.loads(f.read_bytes()); p = payload['provenance']
                if (any(p.get(k)!=v for k,v in header.items()) or p.get('launch')!=ref_prov['launch'] or
                        p.get('output_policy')!=POLICY or p.get('length_reference_sha256')!=h or
                        p.get('arm')!='mtp3' or p.get('dataset')!=dataset or p.get('smoke') is not False or
                        f.stem != 'c'+str(p.get('concurrency')) or
                        [(r['id'],r['completion_tokens']) for r in payload['requests']] != [(r['id'],r['fixed_output_tokens']) for r in fixed] or
                        not payload['summary'].get('wall_s') or not payload.get('resources')):
                    continue
                candidates.append(f)
            except (OSError,ValueError,KeyError,TypeError):
                continue
        if not candidates:
            continue
        target = ref_path(dest,dataset)
        if target.exists() and target.read_bytes()!=ref.read_bytes():
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            pending=target.with_suffix('.tmp')
            pending.write_bytes(ref.read_bytes())
            pending.replace(target)
        for f in candidates:
            t = dest/'mtp3'/dataset/f.name
            t.parent.mkdir(parents=True,exist_ok=True)
            if not t.exists():
                pending=t.with_suffix('.tmp');pending.write_bytes(f.read_bytes());pending.replace(t)
                receipt[str(t.relative_to(dest))] = dict(source=str(f), sha256=digest(f.read_bytes()))
                write_json(receipt_path,receipt)
                imported+=1
    return imported
