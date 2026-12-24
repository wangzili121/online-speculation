"""Fail-closed hard gate and compact progress for the bounded node7 relay."""
import argparse
from collections import deque
from importlib import import_module
import math
import os
from pathlib import Path

from prepare import write_json

# The relay is a separate process from the server launcher. Resolve the
# PR28 dataset and metric schema before importing the comparison modules.
if __name__ == '__main__':
    os.environ.update(CORE_PR28='1', CORE_PR27='1', CORE_MTP_BACKEND='pypto')
scheduler = import_module('agentx-scheduler-report')
final = scheduler.final
COUNTERS = ('errors', 'stalls', 'host_spills', 'host_restores')


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def blockers(row):
    problem = []
    if row.get('valid') is not True:
        problem.append('valid 必须为 True')
    for k in COUNTERS:
        value = row.get(k)
        if not number(value) or value != 0:
            problem.append(f'{k}={value}（要求 0）')
    for key, test, limit in (('HBM_GiB', lambda n: n < 63.5, '<63.5 GiB'),
                             ('tok_s', lambda n: n >= 84.5, '≥84.5 tok/s')):
        value = row.get(key)
        if not number(value) or not test(value):
            problem.append(f'{key}={value}（要求 {limit}）')
    return problem


def gate(root, rc):
    official = root/'official'
    result, problems = {}, []
    if rc:
        problems.append(f'1800s 流程退出码 {rc}')
    try:
        prior = Path(final.read(official/'historical-formals.json')[1])
        result = scheduler.current(official, '0123', prior)
        cell = official/'0123/formal-c32/orthrus/c32'
        profile = final.read(cell/'aiperf/profile_export_aiperf.json')
        client_errors = profile.get('error_request_count', {}).get('avg', 0)
        if not number(client_errors) or client_errors != 0 or profile.get('error_summary'):
            problems.append(f'AIPerf 客户端错误数 {client_errors}，请查 error_summary')
        problems.extend(blockers(result))
    except (OSError, ValueError, IndexError, KeyError, TypeError) as exc:
        problems.append(f'缺少可核验的正式结果：{exc}')
    receipt = dict(passed=not problems, reasons=problems, result=result)
    write_json(root/'gate.json', receipt)
    print('门控通过' if receipt['passed'] else '门控未通过 | ' + '；'.join(problems))
    return receipt['passed']


def progress(root):
    official=root/'official'
    fixed=root/'fixed/0123'
    print(f'接力 {scheduler.status(root)} | 1800s {scheduler.status(official)} | 固定树 {scheduler.status(fixed)}')
    receipt=root/'gate.json'
    if receipt.is_file():
        data=final.read(receipt)
        verdict='PASS' if data['passed'] else 'FAIL · '+'；'.join(data['reasons'])
        print('门控 '+verdict)
        row=data['result']
        if row:
            f=final.fmt
            def latency(k):
                return '/'.join(f(row[f'{k}_{q}_ms']) for q in ('mean','p50','p95'))
            print(f"1800s {f(row['tok_s'])} tok/s | MTP3 84.22 | TTFT {latency('TTFT')} ms | TPOT {latency('TPOT')} ms | HBM {f(row['HBM_GiB'])} GiB")
    else:
        print('1800s '+scheduler.waiting(official/'0123'))
    if fixed.is_dir():
        cell=fixed/'formal-c32/orthrus-run/orthrus/c32'
        read=import_module('agentx-fixed32-progress').read
        result=read(cell/'validation.json').get('fixed_validation') or read(cell/'fixed-validation.json')
        trees=read(cell/'tree-progress.json')
        requests=read(cell/'request-progress.json')
        print(f"固定树 {result.get('drained',trees.get('drained',0))}/32 | 请求 {result.get('requests',requests.get('completed',0))}/4198 | tokens {result.get('output_tokens',requests.get('output_tokens',0))}/4072677 | 错误 {result.get('errors',requests.get('errors',0))}")
        before=read(cell/'metrics-before.txt')
        after=read(cell/'metrics-after.txt')
        start=before.get('_agentx_capture',{}).get('boundary_ns')
        if start:
            import time
            end=after.get('_agentx_capture',{}).get('boundary_ns') or time.time_ns()
            elapsed=max(0,(end-start)/1e9)
            output=result.get('output_tokens', requests.get('output_tokens',0))
            if elapsed:
                print(f'固定树正式窗口 {elapsed/3600:.2f}h | {output/elapsed:.2f} tok/s')
    if (root/'agentx-32trees.html').is_file():
        print(root/'agentx-32trees.html')
    log=(root/'fixed/driver.log' if (root/'fixed').is_dir() else official/'driver.log')
    if log.is_file():
        with log.open(errors='replace') as stream:
            last=deque(stream,maxlen=1)
        if last:
            print('日志 '+last[0].strip()[:200])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--gate',type=int)
    args=parser.parse_args()
    if args.gate is None:
        progress(args.root)
    else:
        raise SystemExit(0 if gate(args.root,args.gate) else 1)
