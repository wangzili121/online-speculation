"""Compact two-stage report. Reads only the assigned campaign's artifacts."""
import argparse
import csv
import json
from pathlib import Path
import time

REV = '6780b521cfa401716e449afa08ff73c43d777699'
PREVIOUS = 'f616e3ea593e14153bee23790890d04f0ee1c03c'
CELLS = [('alpaca-c8', 'deepspec-full/c8', 'alpaca', 8),
         ('alpaca-c16', 'deepspec-full/c16', 'alpaca', 16),
         ('alpaca-c32', 'deepspec-full/c32', 'alpaca', 32),
         ('speed-high', 'speed-full-w16/c4-8', 'throughput_32k-high_entropy', 4),
         ('speed-high', 'speed-full-w16/c4-8', 'throughput_32k-high_entropy', 8),
         ('speed-low', 'speed-full-w16/c8', 'throughput_32k-low_entropy', 8)]


def read(path):
    return json.loads(path.read_text())


def delta_waves(before, after):
    values = []
    for width in (4, 8, 16):
        b = before['dynamic_width']['executed_waves'][str(width)]
        a = after['dynamic_width']['executed_waves'][str(width)]
        n = sum(a.values()) - sum(b.values())
        if n < 0:
            raise ValueError('Dynamic wave counter decreased')
        values.append(n)
    if sum(values) <= 0:
        raise ValueError('No dynamic waves in the formal window')
    return [100*n/sum(values) for n in values]


def fmt(value):
    return f'{value:.2f}' if isinstance(value, (int, float)) else '—'


def ratio(n, d):
    return 100*(n/d-1) if n is not None and d else None


def write_table(path, rows):
    if not rows:
        return
    with path.open('w') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: fmt(v) if isinstance(v, float) or v is None else v for k,v in row.items()})


def agentx_row(formal, summary, arm, label):
    cell = formal / arm / 'c32'
    info = summary['cells']['c32'][arm]
    m = info['metrics']
    receipt = info['validation']
    b, a = (read(cell/f'metrics-{x}.txt') for x in ('before', 'after'))
    def metric(name, field='avg'):
        return m.get(name, {}).get(field)
    def diff(part, key):
        old, new = (x.get('tp4', {}).get(part, {}) for x in (b, a))
        return new[key]-old[key] if key in old and key in new else None
    share = [None]*3
    if label == '6780b52':
        spec_b, spec_a = b['tp4']['speculative'], a['tp4']['speculative']
        if spec_a.get('entropy_wave_packing') is not True or spec_a.get('dynamic_width',{}).get('widths') != [4,8,16]:
            raise ValueError('Dynamic-width runtime or entropy packing not active')
        share = delta_waves(spec_b, spec_a)
    requests = [x.get('requests', {}) for x in (b,a)]
    errors = requests[1].get('errors')
    errors = errors-requests[0]['errors'] if errors is not None and 'errors' in requests[0] else metric('error_request_count')
    row = dict(version=label, cards=','.join(map(str, summary['deployments'][arm]['physical_cards'])),
               tok_s=metric('output_token_throughput'), TTFT_p50_ms=metric('time_to_first_token','p50'),
               TTFT_p95_ms=metric('time_to_first_token','p95'), TPOT_p50_ms=metric('time_per_output_token','p50'),
               TPOT_p95_ms=metric('time_per_output_token','p95'), accepted_round=(info.get('acceptance') or {}).get('accepted_per_request_round'),
               K4_wave_pct=share[0], K8_wave_pct=share[1], K16_wave_pct=share[2], HBM_GiB=receipt.get('peak_hbm_gib'),
               errors=errors, stalls=diff('cache','decode_grant_stalls'),
               capacity_fallbacks=diff('speculative','capacity_fallbacks'), nonfinite_fallbacks=diff('speculative','nonfinite_fallbacks'),
               valid=receipt.get('submission_valid'))
    return row


def agentx_report(root, previous):
    from importlib import import_module
    reuse = import_module('agentx-pr28-reuse')
    current = root/'agentx/formal-c32'
    old, new = read(previous/'summary.json'), read(current/'summary.json')
    d0, d1 = (x['deployments']['orthrus'] for x in (old,new))
    if not d0['software'].startswith(PREVIOUS+'/') or not d1['software'].startswith(REV+'/'):
        raise ValueError('Unexpected AgentX serving revision')
    if d0['software'].split('/')[1:3] != d1['software'].split('/')[1:3]:
        raise ValueError('AgentX runtime image or head differs')
    for key in ('host','physical_cards','model_index_sha256','tokenizer_sha256','head_sha256','max_active','model_context','step_budget','pypto_kv_admission_tokens','prefix_cache'):
        if d0[key] != d1[key]:
            raise ValueError(f'Changed AgentX setting {key}')
    graph0, graph1 = d0['orthrus_config'], d1['orthrus_config']
    for key in ('block_size','verify_max_candidates','dual_view','compact_heap','reserve_prefill','draft_window_tokens','draft_window_policy'):
        if graph0[key] != graph1[key]:
            raise ValueError(f'Changed AgentX graph setting {key}')
    if not (graph1.get('dynamic_block') is True and graph1.get('entropy_wave_packing') is True):
        raise ValueError('Dynamic configuration missing from effective launcher settings')
    if old['trace'] != new['trace'] or new['deployments']['mtp3'] != old['deployments']['mtp3']:
        raise ValueError('Historical PR28 baseline or trace changed')
    for arm in ('mtp3','orthrus'):
        a = reuse.command_options(read(previous/arm/'c32/command.json'), 32)
        b = reuse.command_options(read(current/arm/'c32/command.json'), 32)
        if a != b:
            raise ValueError('AgentX invocation changed')
    rows = [agentx_row(current,new,'mtp3','PR28 MTP3'),agentx_row(previous,old,'orthrus','f616e3e'),
            agentx_row(current,new,'orthrus','6780b52')]
    for r in rows:
        r.update(vs_mtp3_pct=ratio(r['tok_s'], rows[0]['tok_s']), vs_f616_pct=ratio(r['tok_s'], rows[1]['tok_s']))
    write_table(root/'agentx-comparison.tsv',rows)
    for r in rows:
        print(r['version'],fmt(r['tok_s']),fmt(r['vs_mtp3_pct']), fmt(r['vs_f616_pct']))


def cell_rows(root):
    for name, subpath, dataset, c in CELLS:
        stage = root/'cells'/name/subpath
        paths = [stage/arm/dataset/f'c{c}.json' for arm in ('mtp3','orthrus')]
        if not all(p.is_file() for p in paths):
            continue
        try:
            m,o = (read(p)['summary'] for p in paths)
        except (OSError, ValueError, KeyError):
            continue
        waves = [o.get(f'dynamic_k{width}_waves',0) for width in (4,8,16)]
        n=sum(waves)
        share = [100*v/n for v in waves] if n else [None]*3
        yield dict(dataset=dataset,C=c,mtp_tok_s=m['tok_s'],orth_tok_s=o['tok_s'],gain_pct=ratio(o['tok_s'],m['tok_s']),
                   mtp_accept=m.get('draft_accepted_per_round'),orth_accept=o.get('draft_accepted_per_round'),
                   mtp_TTFT_ms=m.get('ttft_ms_mean'),orth_TTFT_ms=o.get('ttft_ms_mean'),
                   mtp_TPOT_ms=m.get('tpot_ms_mean'),orth_TPOT_ms=o.get('tpot_ms_mean'),
                   K4_wave_pct=share[0],K8_wave_pct=share[1],K16_wave_pct=share[2],
                   capacity_fallbacks=o.get('capacity_fallbacks'),nonfinite_fallbacks=o.get('nonfinite_fallbacks'),
                   stalls=o.get('decode_grant_stalls'),mtp_source='reused' if (stage/'retake-mtp-reuse.json').is_file() else 'fresh')


def progress(root):
    try:
        status=(root/'status.tsv').read_text().splitlines()[-1]
    except (OSError,IndexError):
        status='setup pending'
    print('进度:',status)
    table=root/'agentx-comparison.tsv'
    if table.is_file():
        for r in csv.DictReader(table.open(), delimiter='\t'):
            print(f"AgentX {r['version']} {r['cards']}: {r['tok_s']}t/s vsMTP3 {r['vs_mtp3_pct']}% vsf616 {r['vs_f616_pct']}% "
                  f"TTFT {r['TTFT_p50_ms']}/{r['TTFT_p95_ms']}ms TPOT {r['TPOT_p50_ms']}/{r['TPOT_p95_ms']}ms "
                  f"接受 {r['accepted_round']} K4/8/16 {r['K4_wave_pct']}/{r['K8_wave_pct']}/{r['K16_wave_pct']}% "
                  f"HBM {r['HBM_GiB']}GiB 错误/stalls {r['errors']}/{r['stalls']} valid={r['valid']}")
    else:
        path=root/'agentx/formal-c32/orthrus/c32'
        try:
            start=read(path/'metrics-before.txt')['_agentx_capture']['boundary_ns']/1e9
            e=time.time()-start
            if (path/'metrics-after.txt').is_file():
                print('AgentX 正式窗口已结束，等待汇总或查看失败状态')
            else:
                print(f'AgentX 正式窗口 {e/60:.1f}min，剩余 {max(0,1800-e)/60:.1f}min')
        except (OSError,ValueError,KeyError):
            print('AgentX 尚未进入正式窗口')
    for r in cell_rows(root):
        print(f"{r['dataset'].replace('throughput_','')} C{r['C']}: {fmt(r['mtp_tok_s'])}→{fmt(r['orth_tok_s'])}t/s "
              f"{fmt(r['gain_pct'])}% 接受 {fmt(r['mtp_accept'])}→{fmt(r['orth_accept'])} "
              f"K4/8/16 {fmt(r['K4_wave_pct'])}/{fmt(r['K8_wave_pct'])}/{fmt(r['K16_wave_pct'])}% MTP3={r['mtp_source']}")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--agentx',type=Path)
    p.add_argument('--cells',action='store_true')
    a=p.parse_args()
    if a.agentx: agentx_report(a.root,a.agentx)
    elif a.cells: write_table(a.root/'shortboard-comparison.tsv',list(cell_rows(a.root)))
    else: progress(a.root)
