"""Read-only dual campaign progress, no Python 3.10-only zip options."""
import csv
from collections import deque
import json
import sys
import time
from pathlib import Path


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def elapsed(cell):
    start = read(cell / 'metrics-before.txt').get('_agentx_capture', {}).get('boundary_ns')
    end = read(cell / 'metrics-after.txt').get('_agentx_capture', {}).get('boundary_ns')
    return (end or time.time_ns()) / 1e9 - start / 1e9 if start else None


def status(group):
    try:
        return (group / 'status.tsv').read_text().splitlines()[-1]
    except (OSError, IndexError):
        return '等待公共预检'


def samples(cell):
    active = queued = '—'
    peak = 0
    path = cell / 'runtime-samples.jsonl'
    if path.is_file():
        for line in path.open():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            active, queued = row.get('active', active), row.get('queued', queued)
            peak = max([peak] + [v for v in row.get('hbm_mib', {}).values() if isinstance(v, (int, float))])
    return f'{active}/{queued}', f'{peak/1024:.2f}' if peak else '—'


def last_log(path):
    try:
        return deque(path.open(errors='replace'), maxlen=1)[0].strip()[:170]
    except (OSError, IndexError):
        return ''


def main(root):
    if not any((root / name / 'status.tsv').exists() for name in ('0123', '4567')):
        print('公共预检:', last_log(root / 'driver.log') or '等待启动')
    a = root / '0123'
    formal = a / 'official/formal-c32'
    table = formal / 'summary.tsv'
    if table.is_file():
        for row in csv.DictReader(table.open(), delimiter='\t'):
            name = '历史 MTP3(4–7)' if row['backend'] == 'mtp3' else 'Orthrus(0–3)'
            print(f"1800s {name}: {row['output_tok/s']} tok/s, vs MTP3 {row['vs_MTP3_pct']}%, "
                  f"TTFT p50/p95 {row['TTFT_p50_ms']}/{row['TTFT_p95_ms']}ms, TPOT "
                  f"{row['TPOT_p50_ms']}/{row['TPOT_p95_ms']}ms, 接受 {row['accepted/round']}, valid={row['submission_valid']}")
        print('接力门控:', read(formal / 'gate.json').get('pass', '待验收'))
    else:
        e = elapsed(formal / 'orthrus-run/orthrus/c32')
        print('0–3 1800s:', f'已运行 {e/60:.1f} 分钟 / 剩余 {max(0,1800-e)/60:.1f} 分钟' if e is not None else status(a))
    for name, slots in (('0123', 32), ('4567', 8)):
        group = root / name
        cell = group / 'fixed/formal-c32/orthrus-run/orthrus/c32'
        print(f'{name} slots={slots}: {status(group)}')
        if not cell.exists():
            log = last_log(group / "driver.log")
            if log:
                print("  " + log)
            continue
        p = read(cell / 'request-progress.json')
        t = read(cell / 'tree-progress.json')
        v = read(cell / 'validation.json').get('fixed_validation') or {}
        e = elapsed(cell)
        out = v.get('output_tokens', p.get('output_tokens', 0))
        rate = v.get('output_tok_s', out/e if e and e > 0 else 0)
        print(f"  树 {v.get('drained',t.get('drained',0))}/32 请求 {v.get('requests',p.get('completed',0))}/4198 token {out}/4072677 吞吐 {rate:.2f} tok/s")
        aq, peak = samples(cell)
        print(f"  活跃/排队 {aq} HBM峰值 {peak} GiB 错误/取消/超长/缺输出 "
              f"{p.get('errors',0)}/{p.get('cancelled',0)}/{p.get('overflow',0)}/{p.get('missing_output',0)}")


if __name__ == '__main__':
    main(Path(sys.argv[1]))
