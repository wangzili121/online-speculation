"""Read only compact live receipts and the 10-second resource samples."""
import json
import sys
import time
from pathlib import Path


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def main(root):
    cell = root / 'formal-c32/orthrus-run/orthrus/c32'
    plan = read(cell / 'fixed-trees.json')
    before, after = (read(cell / f'metrics-{x}.txt') for x in ('before', 'after'))
    receipt = read(cell / 'validation.json')
    final = receipt.get('fixed_validation') or read(cell / 'fixed-validation.json')
    progress = read(cell / 'request-progress.json')
    trees = read(cell / 'tree-progress.json')
    if plan:
        print(f"计划: {plan['roots']}树/{plan['children']}子任务/{plan['requests']}请求/{plan.get('output_tokens','—')} tokens")
    else:
        print('尚未完成固定树合同预检（服务启动或数据准备）')
    start = before.get('_agentx_capture', {}).get('boundary_ns')
    finish = after.get('_agentx_capture', {}).get('boundary_ns')
    elapsed = (finish or time.time_ns())/1e9-start/1e9 if start else None
    req = final.get('requests', progress.get('completed', 0))
    out = final.get('output_tokens', progress.get('output_tokens', 0))
    drained = final.get('drained', trees.get('drained', 0))
    print(f'树: {drained}/32  请求: {req}/4198  输出tokens: {out}/4072677')
    tps = final.get('output_tok_s')
    if tps is None and elapsed and elapsed > 0:
        tps = out/elapsed
    if elapsed is not None:
        print(f'正式窗口: {elapsed/3600:.2f}h  截至当前完成吞吐: {tps:.2f} tok/s' if tps is not None else f'正式窗口: {elapsed/3600:.2f}h')
    samples = []
    f = cell/'runtime-samples.jsonl'
    if f.is_file():
        for line in f.open():
            try: sample=json.loads(line)
            except ValueError: continue
            if 'active' in sample:
                samples.append(sample)
    if samples:
        last = samples[-1]
        current = after.get('scheduler') if after else last
        peak = max((v for sample in samples for v in sample.get('hbm_mib',{}).values()
                    if isinstance(v,(int,float))), default=None)
        peak_str = f'{peak/1024:.2f} GiB' if peak is not None else '—'
        print(f"活跃/排队: {current.get('active','—')}/{current.get('queued','—')}  已采样HBM峰值: {peak_str}")
    else:
        print('尚无服务采样')
    errors=final.get('errors',progress.get('errors',0));cancel=final.get('cancelled',progress.get('cancelled',0))
    print(f"错误/取消/超上下文/缺失输出计数: {errors}/{cancel}/{progress.get('overflow',0)}/{progress.get('missing_output',0)}")
    if final:
        print('状态: '+('FIXED32_PASS' if receipt.get('valid') else '正式结果已落盘，验收未通过或尚未完成'))
        if receipt:
            print(f"自定义验收={receipt.get('valid')} 官方提交有效={receipt.get('submission_valid')} 原始退出码={receipt.get('returncode')}")
    elif finish:
        print('状态: 树回放已退出正式计时，正在汇总')
    else:
        print('状态: 运行中或准备中')
        updated=progress.get('updated_ns')
        if updated: print(f'请求累计快照距今: {(time.time_ns()-updated)/1e9:.0f}s')
    if not start:
        log=root/'driver.log'
        if log.is_file():
            from collections import deque
            for line in deque(log.open(errors='replace'),maxlen=2): print(line.rstrip()[:180])


if __name__=='__main__': main(Path(sys.argv[1]))
