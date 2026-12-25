"""Read the official d0d9bed windows. Wave sizes are not scheduler concurrency."""
from collections import Counter, deque
from importlib import import_module
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ.update(AGENTX_DIAG='1', CORE_PR28='1', CORE_PR27='1', CORE_MTP_BACKEND='pypto')
report = import_module('agentx-scheduler-report')
read = report.final.read


def summarize(root, group):
    run = root/group
    formal = run/'formal-c32'
    if not (formal/'summary.json').is_file():
        log = run/'driver.log'
        lines = deque(log.open(errors='replace'),maxlen=6) if log.is_file() else []
        print(group,report.status(run),report.waiting(run), ' '.join(lines).strip()[-170:].replace('\n',' '))
        return
    previous = Path(read(root/'historical-formals.json')[1])
    r = report.current(root,group,previous)
    cell = formal/'orthrus/c32'
    b,e = [read(cell/f'metrics-{x}.txt')['tp4'] for x in ('before','after')]
    s,t = b['speculative'],e['speculative']
    hist = [y-x for x,y in zip(s['accepted_histogram'],t['accepted_histogram'])]
    if len(hist)!=16 or min(hist)<0 or sum(hist)!=t['rounds']-s['rounds'] or not sum(hist):
        raise ValueError('Invalid acceptance histogram')
    mean = sum(i*n for i,n in enumerate(hist))/sum(hist)
    if sum(i*n for i,n in enumerate(hist))!=t['accepted']-s['accepted']:
        raise ValueError('Acceptance histogram differs from accepted counter')
    buckets=Counter()
    waves=[]
    for k in ('4','8','16'):
        old,new = [v['dynamic_width']['executed_waves'][k] for v in (s,t)]
        counts = {int(n):new.get(n,0)-old.get(n,0) for n in set(old)|set(new)}
        if any(v<0 for v in counts.values()):
            raise ValueError('Wave counter decreased')
        waves.append(sum(counts.values()))
        buckets.update(counts)
    def latency(k):
        return '/'.join(f"{r[k+'_'+q+'_ms']:.2f}" for q in ('mean','p50','p95'))
    label='默认' if group=='0123' else 'FIFO'
    print(f"{group} {label} | {r['tok_s']:.2f} ({100*(r['tok_s']/84.22-1):+.2f}%) | {latency('TTFT')} | {latency('TPOT')} | {r['valid']}")
    print(f"  镜像 {r['effective_prefix_entries']} | 前缀 {r['prefix_hit_pct']:.2f}% | spills/restores {r['host_spills']}/{r['host_restores']} | stalls {r['stalls']} | fallback 容量/非有限 {r['capacity_fallbacks']}/{r['nonfinite_fallbacks']} | HBM {r['HBM_GiB']:.2f} GiB")
    print(f"  K4/8/16 波次 {'/'.join(map(str,waves))} | 每波请求数×次数 "+' '.join(f'{n}×{v}' for n,v in sorted(buckets.items()) if v))
    print(f"  接受/轮 {mean:.3f} | 0–15 {hist} | 前缀淘汰 {report.final.delta(b['cache'],e['cache'],'evictions')}")
    if not r['valid'] or any(r[k] for k in ('errors','stalls','host_spills','host_restores','capacity_fallbacks','nonfinite_fallbacks')) or r['tok_s']<84.22:
        print(f"  复核 错误 {r['errors']}，较 MTP3 {100*(r['tok_s']/84.22-1):+.2f}%，核对上行缓存与回退计数")


def main(root):
    print('d0d9bed | tok/s (vs MTP3 84.22) | TTFT | TPOT 均/p50/p95 ms | valid')
    found=False
    for group in report.GROUPS:
        if (root/group).is_dir():
            found=True
            try:
                summarize(root,group)
            except (KeyError,ValueError,OSError,TypeError) as exc:
                print(group,'诊断失败',str(exc)[:160])
    if not found:
        print(report.status(root))
        if (root/'driver.log').exists():
            for line in deque((root/'driver.log').open(errors='replace'),maxlen=3):
                print(line.strip()[:160])
    print('现有快照无分阶段墙钟、拆波及整批 Decode >16 轮次计数，单波宽度不能代替整批并发。')


if __name__=='__main__':
    main(Path(sys.argv[1]))
