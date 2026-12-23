"""Live compact whole-matrix status and export for the final equal-length runs."""
import argparse
from collections import deque
import csv
import hashlib
import json
from pathlib import Path

SUITES=('speed','deepspec','longswe')
COUNTS=(32,16,8,4,1)
NAMES={
 'speed':('throughput_100k-high_entropy','throughput_32k-high_entropy','throughput_100k-low_entropy','throughput_32k-low_entropy'),
 'deepspec':('alpaca','livecodebench','arena-hard-v2','mt-bench','aime25','gsm8k','math500','humaneval','mbpp'),
 'longswe':('longswe-128k','longswe-64k','longswe-32k'),
}


def read(path):
    try: return json.loads(path.read_bytes())
    except (OSError,ValueError): return None


def stage_dir(root,suite):
    suffix='-w16' if suite!='deepspec' else ''
    return root/suite/f'{suite}-full{suffix}'/'c32-16-8-4-1'


def assigned_group(suite,dataset):
    if suite=='deepspec' or (suite=='speed' and '32k-' in dataset):
        return '0123'
    return '4567'


def all_rows(root):
    dual=(root/'dual-node8').is_file()
    own=(root/'group.txt').read_text().strip() if (root/'group.txt').is_file() else None
    for suite in SUITES:
        for dataset in NAMES[suite]:
            group=assigned_group(suite,dataset)
            if own and own!=group: continue
            stage=stage_dir(root/group if dual else root,suite)
            effective=read(stage/'kv-effective.json')
            plan=effective or read(stage/'kv-plan.json') or {}
            audits={}
            reused=read(stage/"ultimate-mtp3-reuse.json") or {}
            if (stage/'summary.csv').is_file():
                with (stage/'summary.csv').open() as f:
                    audits={(r['dataset'],int(r['concurrency'])):r for r in csv.DictReader(f) if str(r.get('concurrency','')).isdigit()}
            ref_path=stage/'mtp3-natural'/dataset/'reference.json'
            ref=read(ref_path)
            for c in COUNTS:
                cell=f'{dataset}/c{c}'
                entry=plan.get(cell,{})
                row=dict(suite=suite,dataset=dataset,C=c,status='PENDING',required_tokens=entry.get('required_tokens'),budget=entry.get('budget'),reason=entry.get('reason'),reference_ready=bool(ref),mtp_ready=False,orth_ready=False,physical_cards=('0,1,2,3' if group=='0123' else '4,5,6,7') if dual or own else None)
                if effective and entry.get('status')=='SKIPPED_KV':
                    row['status']='SKIPPED_KV';yield row;continue
                m=read(stage/'mtp3'/dataset/f'c{c}.json');o=read(stage/'orthrus'/dataset/f'c{c}.json')
                row.update(mtp_ready=bool(m),orth_ready=bool(o))
                if m and o and ref:
                    expected=[(r['id'],r['completion_tokens']) for r in ref['requests']]
                    if m['provenance'].get('cards')!=o['provenance'].get('cards') or ((dual or own) and m['provenance'].get('cards')!=row['physical_cards']):
                        row.update(status='INVALID_CARDS',reason='Paired physical cards differ');yield row;continue
                    row['physical_cards']=m['provenance'].get('cards')
                    h=hashlib.sha256(ref_path.read_bytes()).hexdigest()
                    length_diff=sum(a.get('completion_tokens')!=b.get('completion_tokens') for a,b in zip(m['requests'],o['requests']))
                    valid=all(x['provenance'].get('length_reference_sha256')==h and x['provenance'].get('output_policy')=='fixed_native_mtp_reference' and [(r['id'],r['completion_tokens']) for r in x['requests']]==expected for x in (m,o))
                    row['output_len_diff']=length_diff
                    if not valid:
                        row.update(status='INVALID_LENGTH',reason='Both arms must use frozen equal lengths');yield row;continue
                    receipt=reused.get(f"mtp3/{dataset}/c{c}.json")
                    row["mtp3_source"]=receipt["source"] if receipt else "current campaign"
                    ms,os=m['summary'],o['summary']
                    audit=audits.get((dataset,c))
                    row['status']=audit.get('resource_status','REVIEW') if audit else 'MEASURED'
                    if audit and audit.get('resource_notes'): row['reason']=audit['resource_notes']
                    for arm,s in (('mtp3',ms),('orthrus',os)):
                        for key in ('tok_s','ttft_ms_p50','tpot_ms_p50','tpot_ms_mean','draft_accepted_per_round','output_tokens','decode_grant_stalls','capacity_fallbacks','nonfinite_fallbacks','errors','cancelled','host_snapshot_spills','host_snapshot_restores'):
                            row[f'{arm}_{key}']=s.get(key)
                    waves=[os.get(f'dynamic_k{k}_waves',0) for k in (4,8,16)]
                    for k,v in zip((4,8,16),waves): row[f'K{k}_wave_pct']=100*v/sum(waves) if sum(waves) else None
                    row['gain_pct']=100*(os['tok_s']/ms['tok_s']-1) if row['status'] in ('PASS','MEASURED') else None
                yield row


def fmt(v):
    return f'{v:.2f}' if isinstance(v,float) else ('—' if v is None else v)


def export(root,rows):
    fields=['suite','dataset','C','physical_cards','status','required_tokens','budget','reason','output_len_diff','gain_pct']
    fields+=list(dict.fromkeys(k for row in rows for k in row if k not in fields))
    target=root/'ultimate-summary.tsv';tmp=target.with_suffix('.tmp')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fields,delimiter='\t',lineterminator='\n');writer.writeheader()
        for row in rows: writer.writerow({k:fmt(v) for k,v in row.items()})
    tmp.replace(target)
    return target


def progress(root,rows):
    try: status=(root/'status.tsv').read_text().splitlines()[-1]
    except (OSError,IndexError): status='setup pending'
    print('状态:',status)
    if (root/'dual-node8').is_file():
        for label in ('0123','4567'):
            p=root/label/'status.tsv'
            lines=p.read_text().splitlines() if p.is_file() else []
            log=root/label/'driver.log'
            last=[]
            if log.is_file():
                with log.open(errors='replace') as handle: last=deque(handle,maxlen=1)
            print(f"{label}: {lines[-1] if lines else '等待启动'}"+(f" | {last[0].strip()[:145]}" if last else ''))
    for suite in SUITES:
        group=[r for r in rows if r['suite']==suite]
        if not group: continue
        paired=[r for r in group if r['status'] in ('MEASURED','PASS','REVIEW','INVALID_LENGTH','INVALID_CARDS')]
        refs=len({r['dataset'] for r in group if r['reference_ready']})
        skipped=[r for r in group if r['status']=='SKIPPED_KV']
        print(f"{suite}: 自然长度 {refs}/{len({r['dataset'] for r in group})} MTP3 {sum(r['mtp_ready'] for r in group)} 配对 {len(paired)}/{len(group)-len(skipped)} 跳过 {len(skipped)}")
        measured=[r for r in paired if r.get('gain_pct') is not None]
        if measured:
            gains=[f"C{c} {sum(r['gain_pct'] for r in measured if r['C']==c)/sum(r['C']==c for r in measured):+.1f}%" for c in COUNTS if any(r['C']==c for r in measured)]
            print(f"  平均提升: {' / '.join(gains)} 复核 {sum(r['status']=='REVIEW' for r in paired)}")
        if skipped:
            short=[f"{r['dataset'].replace('throughput_','')}/C{r['C']}" for r in skipped]
            print(f"  跳过: {', '.join(short[:5])}"+ (f' 等{len(short)}项' if len(short)>5 else ''))
    log=root/'driver.log'
    if log.is_file() and not (root/'dual-node8').is_file():
        with log.open(errors='replace') as handle: lines=deque(handle,maxlen=1)
        if lines: print('最新:',lines[0].strip()[:180])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--write',action='store_true');a=p.parse_args()
    rows=list(all_rows(a.root))
    if a.write: print(export(a.root,rows))
    progress(a.root,rows)
