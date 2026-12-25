"""Official AgentX historical and current AgentX comparison and <=10-line read-only progress."""
import argparse
import csv
import json
from pathlib import Path
import time

REV = '1a5426883d7820c0ebd17d40c92b8218718e0e89'
VERSIONS = ('PR28 MTP3', 'f616e3e', '6780b52', '1599444', '1a54268')
EXPECTED_REVS = ('27b5d34', 'f616e3e', '6780b52', '1599444f05bd27aab0f8a77937d3750bc61671e8', REV)


def read(path):
    return json.loads(path.read_text())


def fmt(value):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return str(value)
    return f'{value:.2f}' if isinstance(value, (int, float)) else str(value)


def delta(before, after, key):
    if key not in before or key not in after:
        return None
    value = after[key] - before[key]
    if value < 0:
        raise ValueError(f'Metrics counter decreased: {key}')
    return value


def row(formal, label, arm):
    from importlib import import_module
    shares = import_module('agentx-dynamic-quick-report').delta_waves
    summary = read(formal/'summary.json')
    deployment = summary['deployments'][arm]
    info = summary['cells']['c32'][arm]
    cell = formal/arm/'c32'
    metrics = info['metrics']
    receipt = info['validation']
    before, after = (read(cell/f'metrics-{b}.txt') for b in ('before','after'))
    def metric(key, field='avg'):
        return metrics.get(key,{}).get(field)
    tpot = 'time_per_output_token' if metrics.get('time_per_output_token') else 'inter_token_latency'
    widths = [None]*3
    if label == 'f616e3e':
        if deployment['orthrus_config'].get('dynamic_block') or deployment['orthrus_config']['verify_max_candidates'] != 15:
            raise ValueError('Historical f616 comparison is not fixed W16')
        widths = [0,0,100]
    elif label in ('6780b52','1599444','1a54268') or label.startswith(('ac7ee49 ', 'd0d9bed ', 'b3bfd08 ', '8688d83 ')):
        b,a = (x['tp4']['speculative'] for x in (before,after))
        if a.get('entropy_wave_packing') is not True or a.get('dynamic_width',{}).get('widths') != [4,8,16]:
            raise ValueError('Dynamic block metrics missing')
        widths = shares(b,a)
    errors = delta(before.get('requests',{}),after.get('requests',{}),'errors')
    if errors is None:
        errors = metric('error_request_count')
    checks = info.get('runtime_checks',{})
    result = dict(version=label, cards=','.join(map(str,deployment['physical_cards'])),
                  kv_tokens=deployment['pypto_kv_admission_tokens'],tok_s=metric('output_token_throughput'),
                  TTFT_mean_ms=metric('time_to_first_token'), TTFT_p50_ms=metric('time_to_first_token','p50'),
                  TTFT_p95_ms=metric('time_to_first_token','p95'), TPOT_mean_ms=metric(tpot),
                  TPOT_p50_ms=metric(tpot,'p50'), TPOT_p95_ms=metric(tpot,'p95'),
                  TPOT_metric=tpot, accepted_round=(info.get('acceptance') or {}).get('accepted_per_request_round'),
                  K4_wave_pct=widths[0],K8_wave_pct=widths[1],K16_wave_pct=widths[2],
                  prefix_hit_pct=metric('overall_usage_prompt_cache_read_pct'),HBM_GiB=receipt.get('peak_hbm_gib'),
                  errors=errors,stalls=delta(before['tp4']['cache'],after['tp4']['cache'],'decode_grant_stalls'),
                  host_spills=delta(before['tp4']['cache'],after['tp4']['cache'],'host_snapshot_spills'),
                  host_restores=delta(before['tp4']['cache'],after['tp4']['cache'],'host_snapshot_restores'),
                  effective_prefix_entries=after['tp4'].get('speculative',{}).get('effective_prefix_entries'),
                  capacity_fallbacks=checks.get('capacity_fallbacks'),nonfinite_fallbacks=checks.get('nonfinite_fallbacks'),
                  valid=receipt.get('valid') is True and receipt.get('submission_valid') is True,source=str(cell))
    if any(result[k] is None for k in ('tok_s','TTFT_mean_ms','TTFT_p50_ms','TTFT_p95_ms','TPOT_mean_ms','TPOT_p50_ms','TPOT_p95_ms','accepted_round','prefix_hit_pct','HBM_GiB')):
        raise ValueError(f'Incomplete required AgentX metrics: {cell}')
    if label == '1a54268':
        result['valid'] = (result['valid'] and result['host_spills'] == result['host_restores'] == 0
                           and result['effective_prefix_entries'] == 32 and receipt.get('host_prefix_mirror_zero') is True)
    return result


def verified_rows(formals):
    from importlib import import_module
    reuse = import_module('agentx-pr28-reuse')
    rows=[]
    reference_command=None
    reference_deployment=None
    reference_trace=None
    orth_identity=None
    for i, formal in enumerate(formals):
        arm='mtp3' if i==0 else 'orthrus'
        summary=read(formal/'summary.json')
        deployment=summary['deployments'][arm]
        trace=read(formal/arm/'trace.json')
        command=reuse.verify_formal(formal/arm,32) if i<4 else reuse.command_options(read(formal/arm/'c32/command.json'),32)
        if not deployment['software'].startswith(EXPECTED_REVS[i]):
            raise ValueError(f'Wrong serving revision: {formal}')
        if deployment['physical_cards'] != ([4,5,6,7] if i==0 else [0,1,2,3]):
            raise ValueError(f'Unexpected historical quartet: {formal}')
        kv=1835008 if i in (0,3,4) else 1638400
        if deployment['pypto_kv_admission_tokens'] != kv:
            raise ValueError(f'Unexpected KV capacity: {formal}')
        common=('host','tp','dp','model_context','max_active','prefix_cache','step_budget','model_index_sha256','tokenizer_sha256')
        if i == 0:
            reference_command,reference_deployment,reference_trace=command,deployment,trace
        elif command!=reference_command or trace!=reference_trace or any(deployment[k]!=reference_deployment[k] for k in common):
            raise ValueError(f'Historical AgentX request or serving contract differs: {formal}')
        if i:
            identity=(deployment['head_sha256'],deployment['software'].split('/')[1])
            if orth_identity is None: orth_identity=identity
            elif identity!=orth_identity: raise ValueError(f'Orthrus head or runtime image differs: {formal}')
        result=row(formal,VERSIONS[i],arm)
        if i<4 and abs(result['tok_s']-(84.22,83.04,84.54,65.09)[i])>.02:
            raise ValueError(f'Unexpected historical throughput: {formal}')
        result['vs_mtp3_pct']=100*(result['tok_s']/rows[0]['tok_s']-1) if rows and result['valid'] else 0 if not rows else None
        rows.append(result)
    return rows


def write_table(root, rows):
    out=root/'agentx-comparison.tsv'
    pending=out.with_suffix('.tmp')
    with pending.open('w') as stream:
        writer=csv.DictWriter(stream,list(rows[0]),delimiter='\t',lineterminator='\n')
        writer.writeheader()
        writer.writerows({k:fmt(v) for k,v in r.items()} for r in rows)
    pending.replace(out)


def progress(root):
    status=root/'status.tsv'
    print('进度: '+(status.read_text().splitlines()[-1] if status.is_file() and status.stat().st_size else 'SETUP'))
    table=root/'agentx-comparison.tsv'
    if table.is_file():
        print('版本(物理卡) | tok/s(较MTP3%) | TTFT mean/p50/p95 ms | TPOT mean/p50/p95 ms | 接受/轮 | K4/8/16% | 前缀命中% | HBM GiB | 错误/stalls | Host spill/restore | valid')
        with table.open() as stream:
            for r in csv.DictReader(stream,delimiter='\t'):
                fields=lambda prefix: '/'.join(r[f'{prefix}_{x}_ms'] for x in ('mean','p50','p95'))
                k='/'.join(r[f'K{i}_wave_pct'] for i in (4,8,16))
                label='TPOT' if r['TPOT_metric']=='time_per_output_token' else 'ITL'
                print(f"{r['version']}({r['cards']}) | {r['tok_s']}({r['vs_mtp3_pct']}%) | {fields('TTFT')} | {fields('TPOT')} {label} | {r['accepted_round']} | {k} | {r['prefix_hit_pct']} | {r['HBM_GiB']} | {r['errors']}/{r['stalls']} | {r['host_spills']}/{r['host_restores']} | {r['valid']}")
    cell=root/'formal-c32/orthrus-run/orthrus/c32'
    try:
        before=read(cell/'metrics-before.txt')['_agentx_capture']['boundary_ns']/1e9
        if (cell/'metrics-after.txt').is_file():
            print('正式窗口已结束；结果以 valid 和最终状态为准')
        else:
            elapsed=time.time()-before
            print(f'正式窗口已运行 {elapsed/60:.1f} 分钟，剩余 {max(0,1800-elapsed)/60:.1f} 分钟')
    except (OSError,ValueError,KeyError):
        print('尚未进入正式窗口（启动或预热）')
    log=root/'driver.log'
    if log.is_file():
        from collections import deque
        with log.open(errors='replace') as handle:
            last=deque(handle,maxlen=1)
        if last: print('日志:',last[-1].strip()[:180])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--prepare',type=Path,nargs=4);p.add_argument('--write',action='store_true');a=p.parse_args()
    if a.prepare:
        rows=verified_rows(a.prepare)
        (a.root/'historical-formals.json').write_text(json.dumps([str(x) for x in a.prepare]))
        write_table(a.root,rows)
    elif a.write:
        paths=list(map(Path,read(a.root/'historical-formals.json')))+[a.root/'formal-c32']
        write_table(a.root,verified_rows(paths))
        progress(a.root)
    else:
        progress(a.root)
