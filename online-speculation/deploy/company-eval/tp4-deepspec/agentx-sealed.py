"""Report formal-window deltas for the two b3bfd08 quota settings."""
import os
from collections import deque
from importlib import import_module
from pathlib import Path
import sys

if __name__ == '__main__':
    if (Path(sys.argv[1])/'fifo-compare').is_file():
        os.environ['AGENTX_FIFO_COMPARE']='1'
    os.environ.update(AGENTX_SEALED='1', AGENTX_DIAG='1', CORE_PR28='1',
                      CORE_PR27='1', CORE_MTP_BACKEND='pypto')
report = import_module('agentx-scheduler-report')
read = report.final.read


def diff(a, b, k):
    v = b[k]-a[k]
    if v < 0:
        raise ValueError(f'Counter decreased: {k}')
    return v


def bins(a,b):
    out = {int(k):b.get(k,0)-a.get(k,0) for k in set(a)|set(b)}
    if any(v<0 for v in out.values()):
        raise ValueError('Histogram counter decreased')
    return out


def brief(path):
    if not path.is_file():
        return ''
    with path.open(errors='replace') as stream:
        lines=deque(stream,maxlen=80)
    for line in reversed(lines):
        if any(word in line.lower() for word in ('error','timeout','failed','oom','exception','cannot bind')):
            return line.strip()[:180]
    return lines[-1].strip()[:150] if lines else ''


def group_report(root, group):
    run=root/group
    formal=run/'formal-c32'
    if not (formal/'summary.json').is_file():
        print(group,report.status(run),report.waiting(run),brief(run/'driver.log'))
        if report.status(run)=='FAILED':
            print('  服务日志',brief(formal/'orthrus-run/orthrus-server.log'))
        return
    previous=Path(read(root/'historical-formals.json')[1])
    r=report.current(root,group,previous)
    cell=formal/'orthrus/c32'
    a,b=[read(cell/f'metrics-{phase}.txt')['tp4'] for phase in ('before','after')]
    x,y=a['speculative'],b['speculative']
    h=[v-u for u,v in zip(x['accepted_histogram'],y['accepted_histogram'])]
    accepted=sum(i*v for i,v in enumerate(h))
    if (len(h)!=16 or min(h)<0 or not sum(h) or sum(h)!=diff(x,y,'rounds')
            or accepted!=diff(x,y,'accepted')):
        raise ValueError('Accepted histogram differs from counters')
    waves=[sum(bins(x['dynamic_width']['executed_waves'][k],
                    y['dynamic_width']['executed_waves'][k]).values()) for k in ('4','8','16')]
    hist=bins(a['decode_batch_size_hist'],b['decode_batch_size_hist'])
    total=sum(hist.values())
    large=sum(v for k,v in hist.items() if k>16)
    split=diff(a,b,'split_wave_rounds')
    pre,dec=[diff(a,b,k) for k in ('prefill_wall_ms','decode_wall_ms')]
    if not total or not pre+dec:
        raise ValueError('Missing timed batches')
    def latency(name):
        return '/'.join(f"{r[name+'_'+q+'_ms']:.1f}" for q in ('mean','p50','p95'))
    rate=r['tok_s']
    compare = os.getenv("AGENTX_FIFO_COMPARE") == "1"
    quota = ('mtp_parity' if group=='0123' else 'strict_fifo') if compare else ('q=0.40' if group=='0123' else 'q=0')
    reference = 105.85 if compare else 79.60
    print(f"{group} {quota} | {rate:.2f} | {100*(rate/84.22-1):+.2f}% / {100*(rate/reference-1):+.2f}% | {latency('TTFT')} | {latency('TPOT')} | {r['valid']}")
    print(f"  前缀 {r['prefix_hit_pct']:.2f}% 镜像 {r['effective_prefix_entries']} | spills/restores {r['host_spills']}/{r['host_restores']} | stalls {r['stalls']} | fallback 容量/非有限 {r['capacity_fallbacks']}/{r['nonfinite_fallbacks']} | HBM {r['HBM_GiB']:.2f} GiB")
    print(f"  接受/轮 {accepted/sum(h):.3f} | K4/8/16 波次 {waves}")
    print(f"  Prefill/Decode {pre:.0f}/{dec:.0f} ms | 占比 {100*pre/(pre+dec):.1f}%/{100*dec/(pre+dec):.1f}%")
    print(f"  Decode B>16 {large}/{total} ({100*large/total:.2f}%) | 拆波 {split} | B×次数 "+' '.join(f'{k}×{n}' for k,n in sorted(hist.items()) if n))
    if not r['valid'] or any(r[k] for k in ('errors','stalls','host_spills','host_restores','capacity_fallbacks','nonfinite_fallbacks')) or rate<84.22:
        print(f"  复核 错误 {r['errors']}，较 MTP3 {100*(rate/84.22-1):+.2f}%，拆波 {split}/{total}，未据此推断因果")


def main(root):
    reference = 'b3bfd08 105.85' if os.getenv('AGENTX_FIFO_COMPARE') == '1' else 'd0d9bed 79.60'
    print(f'{report.REV[:7]} | tok/s | vs MTP3 84.22 / {reference} | TTFT | TPOT 均/p50/p95 ms | valid')
    for group in report.GROUPS:
        if not (root/group).is_dir():
            print(group,report.status(root),brief(root/'driver.log'))
            continue
        try:
            group_report(root,group)
        except (OSError,KeyError,ValueError,TypeError,ZeroDivisionError) as err:
            print(group,'复核失败',str(err)[:180])


if __name__=='__main__':
    main(Path(sys.argv[1]))
