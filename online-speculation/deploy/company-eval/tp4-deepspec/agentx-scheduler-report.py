"""Read the node7 scheduling comparison or publish its four-row TSV."""
import argparse
import os
from importlib import import_module
from pathlib import Path
import time

from prepare import write_json

agentx = import_module('blueprint-agentx')
final = import_module('agentx-final-report')
reuse = import_module('agentx-pr28-reuse')
REV = 'd0d9bedcfefc0dae38b5cef63567d7c047f042f9' if os.getenv('AGENTX_DIAG') == '1' else 'ac7ee494bce4509615f5b7d04e78c7ac9f1a9084'
if os.getenv('AGENTX_SEALED') == '1':
    REV = "b3bfd0815d5e1f2fe687b5290888f1532bbd25cb"
if os.getenv('AGENTX_FIFO_COMPARE') == '1':
    REV = "8688d8337de4c776bf4818ff343775e0ffd3b249"
GROUPS = {'0123': ('ac7ee49 bounded', [0,1,2,3], 'bounded'),
          '4567': ('ac7ee49 FIFO', [4,5,6,7], 'fifo')}
COMMON = ('host','tp','dp','pd_mode','model_context','max_active','prefix_cache','step_budget',
          'pypto_kv_admission_tokens','model_index_sha256','tokenizer_sha256')


def parts(formal, arm):
    path = formal / arm
    data = final.read(formal/'summary.json')
    return data['deployments'][arm], final.read(path/'trace.json'), path/'c32'


def prepare(root, base, old):
    m, mt, _ = parts(base,'mtp3')
    o, ot, _ = parts(old,'orthrus')
    if (m['physical_cards'] != [4,5,6,7] or o['physical_cards'] != [0,1,2,3]
            or not m['software'].startswith(reuse.PR28+'/') or not o['software'].startswith(final.REV+'/')
            or any(m[k] != o[k] for k in COMMON) or mt != ot
            or reuse.verify_formal(base/'mtp3',32) != reuse.verify_formal(old/'orthrus',32)):
        raise ValueError('Historical AgentX launch or request contract differs')
    for path, label, arm, expected in ((base,'PR28 MTP3','mtp3',84.22),(old,'1a54268','orthrus',88.92)):
        result=final.row(path,label,arm)
        if not result['valid'] or abs(result['tok_s'] - expected) > .02:
            raise ValueError(f'Unexpected historical result for {label}')
    write_json(root/'historical-formals.json',[str(base),str(old)])


def current(root, group, previous):
    formal=root/group/'formal-c32'
    label,cards,schedule=GROUPS[group]
    o,ot,cell=parts(formal,'orthrus')
    p,pt,pcell=parts(previous,'orthrus')
    command=lambda path: reuse.command_options(final.read(path/'command.json'),32)
    if (o['physical_cards'] != cards or ot != pt or command(cell) != command(pcell)
            or o['head_sha256'] != p['head_sha256']
            or o['software'].split('/')[:3] != [REV,*p['software'].split('/')[1:3]]
            or any(o[k]!=p[k] for k in COMMON) or (os.getenv('AGENTX_SEALED') != '1' and o['orthrus_config']!=p['orthrus_config'])):
        raise ValueError(f'{group}: Orthrus model, trace or deployment contract differs')
    for boundary in ('before','after'):
        agentx.check_ultimate_agentx(final.read(cell/f'metrics-{boundary}.txt'),o,schedule_arm=schedule)
    if os.getenv('AGENTX_DIAG') == '1': label='d0d9bed '+schedule
    if os.getenv('AGENTX_SEALED') == '1': label=REV[:7]+' '+group
    result=final.row(formal,label,'orthrus')
    result['valid'] = (result['valid'] and result['host_spills'] == result['host_restores'] == 0)
    return result


def status(path):
    try:
        return (path/'status.tsv').read_text().splitlines()[-1]
    except (OSError, IndexError):
        return 'SETUP'


def waiting(path):
    cell=path/'formal-c32/orthrus-run/orthrus/c32'
    if (cell/'metrics-after.txt').is_file():
        return '正式窗已结束，汇总中'
    try:
        elapsed=max(0,time.time()-final.read(cell/'metrics-before.txt')['_agentx_capture']['boundary_ns']/1e9)
        return f'已跑 {elapsed/60:.1f} 分钟，剩 {max(0,1800-elapsed)/60:.1f} 分钟'
    except (OSError, KeyError, ValueError):
        return '尚未进入正式窗口'


def report(root, write=False):
    print(f"总进度 {status(root)} | 0123 {status(root/'0123')} | 4567 {status(root/'4567')}")
    history=root/'historical-formals.json'
    if not history.is_file():
        return
    base,old=map(Path,final.read(history))
    rows=[final.row(base,'PR28 MTP3','mtp3'),final.row(old,'1a54268','orthrus')]
    baseline,previous=(x['tok_s'] for x in rows)
    print('版本(卡组) | tok/s (vs MTP3) | TTFT 均/p50/p95 ms | TPOT 均/p50/p95 ms | 接受/轮 | K4/8/16% | 前缀% | HBM GiB | 错误/stall/spill/restore | 有效')
    for group in GROUPS:
        path=root/group
        if (path/'formal-c32/summary.json').is_file():
            rows.append(current(root,group,old))
        else:
            print(f'{GROUPS[group][0]} ({group}) {status(path)} · {waiting(path)}')
    f=final.fmt
    for r in rows:
        for name,rate in (('vs_mtp3_pct',baseline),('vs_1a54268_pct',previous)):
            r[name]=100*(r['tok_s']/rate-1) if r['valid'] else None
        def latency(key):
            return '/'.join(f(r[f'{key}_{q}_ms']) for q in ('mean','p50','p95'))
        tpot = latency('TPOT') + (' ITL' if r['TPOT_metric']=='inter_token_latency' else '')
        counters='/'.join(f(r[k]) for k in ('errors','stalls','host_spills','host_restores'))
        wave='/'.join(f(r[f'K{k}_wave_pct']) for k in (4,8,16))
        print(f"{r['version']}({r['cards']}) | {f(r['tok_s'])} ({f(r['vs_mtp3_pct'])}%) | "
              f"{latency('TTFT')} | {tpot} | {f(r['accepted_round'])} | {wave} | "
              f"{f(r['prefix_hit_pct'])} | {f(r['HBM_GiB'])} | {counters} | {r['valid']}")
    if write:
        final.write_table(root,rows)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--prepare',type=Path,nargs=2)
    parser.add_argument('--summarize',choices=GROUPS)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        prepare(args.root,*args.prepare)
    elif args.summarize:
        formal=args.root/args.summarize/'formal-c32'
        agentx.summarize(formal,orth_only=True)
        previous=Path(final.read(args.root/'historical-formals.json')[1])
        current(args.root,args.summarize,previous)
    else:
        report(args.root,args.write)
