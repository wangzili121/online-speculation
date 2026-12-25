"""Verify reused PR28 pairs and write compact 8688d83 acceptance results."""
import argparse
from importlib import import_module
import json
from pathlib import Path
from statistics import mean

from prepare import write_json

REV = '8688d8337de4c776bf4818ff343775e0ffd3b249'


def read(path):
    return json.loads(path.read_bytes())


def seed(dest, prior):
    plan = read(prior/'kv-effective.json')
    ready = [k for k,v in plan.items() if v['status']=='READY']
    if not ready or len(ready) != sum(1 for _ in (dest/'mtp3').glob('*/c*.json')):
        raise ValueError(f'Incomplete matching PR28 MTP3 baseline at {dest}')
    for key in ready:
        name, count = key.split('/')
        rel = Path('mtp3')/name/(count+'.json')
        if (dest/rel).read_bytes() != (prior/rel).read_bytes():
            raise ValueError(f'PR28 baseline changed: {key}')
    write_json(dest/'kv-effective.json',plan)
    print(f'Validated {len(ready)} same-card MTP3 cells and frozen output lengths')


def agentx(root):
    cell=root/'formal-c32/orthrus/c32'
    v=read(cell/'validation.json')
    run=v['fixed_validation']
    if not v['valid'] or not run['complete'] or run['warmup_requests'] != 0:
        raise ValueError('Fixed-tree contract failed')
    hours=run['request_wall_s']/3600
    lines=[f"AgentX 8688d83 | {run['drained']}/32 树 | {run['requests']} 请求 | {run['output_tokens']} tokens",
           f"Orthrus {hours:.3f}h | {run['output_tok_s']:.2f} tok/s | PR28 MTP3 18.17h | 加速 {18.17/hours:.3f}× | 节省 {100*(1-hours/18.17):.2f}%",
           f"错误/取消/预热 {run['errors']}/{run['cancelled']}/{run['warmup_requests']} | HBM {v['peak_hbm_gib']:.2f} GiB",
           str(root/'agentx-32trees.html')]
    publish(root, lines)


def static(root):
    report=import_module('ultimate-report')
    rows=list(report.all_rows(root))
    if len(rows)!=80:
        raise ValueError('Expected the complete static matrix')
    for group in ('0123','4567'):
        if (root/group/'revision.txt').read_text().strip()!=REV:
            raise ValueError('Unexpected Orthrus revision')
    lines=['8688d83 vs PR28 MTP3 | 胜出/有效 | 平均加速比 | 平均提升']
    for suite in (*report.SUITES, '合计'):
        cells=[r for r in rows if suite=='合计' or r['suite']==suite]
        gains=[r['gain_pct'] for r in cells if r['status']=='PASS' and r['output_len_diff']==0]
        if gains:
            lines.append(f"{suite} | {sum(x>0 for x in gains)}/{len(gains)} | {1+mean(gains)/100:.4f}× | {mean(gains):+.2f}%")
        else:
            lines.append(f'{suite} | 无有效测点')
    target=next(r for r in rows if r['dataset']=='longswe-32k' and r['C']==32)
    lines.append(f"LongSWE 32K C32 | {target['status']} | {report.fmt(target.get('gain_pct'))} | {target.get('reason') or '—'}")
    lines.append('未计入测点 '+str(sum(r['status']!='PASS' for r in rows)))
    lines.append(str(root/'ultimate-summary.tsv'))
    publish(root,lines)
    if any(r['status'] not in ('PASS','REVIEW','SKIPPED_KV') for r in rows):
        raise ValueError('Static matrix contains pending or mismatched pairs')


def publish(root, lines):
    text='\n'.join(lines)+'\n'
    (root/'acceptance-summary.txt').write_text(text)
    print(text,end='')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('agentx','static','seed'))
    p.add_argument('root',type=Path)
    p.add_argument('prior',type=Path,nargs='?')
    a=p.parse_args()
    if a.mode=='seed':
        seed(a.root,a.prior)
    else:
        {'agentx':agentx,'static':static}[a.mode](a.root)
