"""Disjoint streaming adaptation, exact optimizer-step pauses, held-out evaluation."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import httpx
from bench import cohort, summarize
from prepare import digest, write_json

LEVELS = (1, 4, 8, 16, 32)
STEPS = (20, 50, 100, 200, 400)
SCREEN_LRS = (3e-6, 1e-5, 2e-5)
SCREEN_ACCUMS = (8, 16)


def load(path):
    return json.loads(path.read_bytes())


def split_rows(frozen, pool, count=256, normalize=None):
    held = frozen['rows']['alpaca']
    canary = frozen['rows']['gsm8k'][:16]
    if len(held) != 64 or len(canary) != 16:
        raise ValueError('expected 64 Alpaca and 16 GSM8K held-out prompts')
    key = lambda row: tuple(row['tokens'])
    used_ids = {r['id'] for r in held + canary}
    used_tokens = {key(r) for r in held + canary}
    if len(used_ids) != 80 or len(used_tokens) != 80:
        raise ValueError('held-out/canary prompts overlap or are duplicated')
    normalized = {normalize(r) for r in held+canary} if normalize else set()
    stream = []
    for name in ('alpaca', 'mt-bench', 'arena-hard-v2'):
        for row in pool['rows'].get(name, []):
            text = normalize(row) if normalize else None
            if row['id'] in used_ids or key(row) in used_tokens or (normalize and text in normalized):
                continue
            stream.append(row)
            used_ids.add(row['id']); used_tokens.add(key(row))
            if normalize: normalized.add(text)
            if len(stream) == count:
                return dict(heldout=held, canary=canary, adaptation=stream, eos=frozen['eos'])
    if len(stream) < 200:
        raise ValueError(f'only {len(stream)} disjoint adaptation prompts available')
    return dict(heldout=held, canary=canary, adaptation=stream, eos=frozen['eos'])


def prepare_split(frozen_path, pool_path, output, model=None):
    frozen, pool = load(frozen_path), load(pool_path)
    if frozen['model_files'] != pool['model_files'] or frozen['eos'] != pool['eos']:
        raise ValueError('frozen evaluation and adaptation tokenizer/model differ')
    if frozen['context'] != 4096 or frozen['max_tokens'] != 2048 or pool['context'] != 4096:
        raise ValueError('unexpected context or generation budget')
    normalize = None
    if model is not None:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
        normalize=lambda row: " ".join(tokenizer.decode(row["tokens"],skip_special_tokens=True).casefold().split())
    split = split_rows(frozen, pool, normalize=normalize)
    split.update(frozen_sha256=digest(frozen_path.read_bytes()), pool_sha256=digest(pool_path.read_bytes()))
    if output.exists() and load(output) != split:
        raise ValueError('saved split differs')
    write_json(output, split)
    print(f"Frozen split: held-out={len(split['heldout'])}, canary={len(split['canary'])}, adaptation={len(split['adaptation'])}", flush=True)


def online(payload):
    return payload['tp4']['speculative'].get('online', {})


def check_frozen(before, after):
    a, b = online(before), online(after)
    if a != b or (a and not (a.get('evaluation_paused') or a.get('stopped'))):
        raise RuntimeError('evaluation modified online state or did not run frozen')


def snapshot(payload, generated, adapt_seconds):
    o = online(payload)
    timings = o.get('timings', [])
    windows = o.get('window_timings', [])
    costs = [float(w['total_ms']) + float(w.get('snapshot_ms', 0)) for w in windows]
    update_seconds = (sum(float(w['total_ms']) for w in windows) + o.get('total_snapshot_ms',sum(float(w.get('snapshot_ms',0)) for w in windows)+o.get('skipped_snapshot_ms',0))) / 1000
    # Group by the first completed optimizer step, including measured snapshots.
    # Its cost includes real training and any in-step initialization.
    first_end = next((i+1 for i,w in enumerate(windows) if w.get('update') == 1), None)
    if first_end is None and timings and costs:
        first_end = min(len(costs), o.get('policy', {}).get('grad_accum', 1))
    first = sum(costs[:first_end])/1000 if first_end else None
    steady = costs[first_end:] if first_end else []
    steady_mean = statistics.mean(steady) if steady else None
    memory = payload['tp4'].get('memory', [])
    peak = max((m.get('sampled_peak_hbm_bytes', m.get('used_hbm_bytes', 0)) for m in memory), default=0)
    return dict(step_U=o.get('updates', 0), windows_seen=o.get('captured_windows',o.get('windows',0)+o.get('skipped_high_accept_windows',0)),
                skipped_windows=o.get('skipped_high_accept_windows', 0), tokens_generated=generated,
                cum_update_wall_s=update_seconds, adaptation_wall_s=adapt_seconds,
                first_step_update_wall_s=first,
                post_first_step_update_wall_s=update_seconds-first if first is not None else None,
                steady_mean_window_ms=steady_mean,
                cold_excess_est_s=max(0., first-first_end*steady_mean/1000) if steady_mean is not None else None,
                total_snapshot_ms=o.get('total_snapshot_ms'),
                mean_window_ms=statistics.mean(costs) if costs else None, peak_hbm_gib=peak/2**30 if peak else None,
                online_train_loss=timings[-1].get('loss') if timings else None,
                grad_norm=timings[-1].get('global_grad_norm') if timings else None,
                published=o.get('published', 0), stopped=o.get('stopped', False), registry=o.get('registry'))


def checkpoint_interval(last_n):
    # Match the upstream TP4 acceptance: only last-32 needs recomputation.
    return 4 if last_n >= 32 else 0


def break_even(t0, t1, update):
    return update/(1/t0-1/t1) if t1 > t0 > 0 else None


class Service:
    def __init__(self,args,path,n,lr,mask,gate=None,grad_accum=4,weight_decay=.01):
        self.args,self.path,self.n,self.lr,self.mask,self.gate=args,path,n,lr,mask,gate
        self.grad_accum = grad_accum
        self.weight_decay = weight_decay
        self.path.mkdir(parents=True,exist_ok=True)
        self.control=path/'control.json'; self.process=None
    def start(self,target=0,max_updates=800,initial_control=None):
        a=self.args
        command=['bash',str(a.source/'run.sh'),'--model-root',str(a.model),'--devices','0,1,2,3','--tp','4',
                 '--speculative-method','orthrus','--orthrus-head',str(a.head),'--orthrus-dual-view','0',
                 '--orthrus-verify-max-candidates','15','--max-model-len','4096','--max-num-seqs','8',
                 '--max-output-tokens','2048','--max-num-batched-tokens','2048','--kv-page-tokens','128',
                 '--kv-admission-budget-tokens','32768','--kv-pool-tokens','32768','--prefix-cache','0',
                 '--host','127.0.0.1','--port',str(a.port),'--served-model-name','qwen38-tp4','--startup-timeout-s','2400']
        env=dict(os.environ,TP4_HBM_SAMPLE_BATCHES='16',ORTHRUS_ONLINE_MAX_UPDATES='0')
        if self.n:
            write_json(self.control,initial_control if initial_control is not None else {'target':target})
            env['ORTHRUS_EVAL_CONTROL']=str(self.control)
            # First captures can establish many persistent TP collectives.
            # The inference default of 120s may terminate the first update.
            command += ['--device-timeout-s','900','--orthrus-online-last-n',str(self.n),'--orthrus-online-max-updates',str(max_updates),
                        '--orthrus-online-update-interval','1','--orthrus-online-publish-every','1',
                        '--orthrus-online-lr',str(self.lr),'--orthrus-online-mask',self.mask,
                        '--orthrus-online-grad-accum',str(self.grad_accum),'--orthrus-online-loss','nemotron_lk',
                        '--orthrus-online-loss-top-k','200','--orthrus-online-lk-eta','0.5',
                        '--orthrus-online-checkpoint-every',str(checkpoint_interval(self.n)),'--orthrus-online-clip-norm','1',
                        '--orthrus-online-beta2','0.95','--orthrus-online-weight-decay',str(self.weight_decay)]
            if self.gate is not None: command += ['--orthrus-online-max-accept-for-update',str(self.gate)]
        write_json(self.path/'command.json',command)
        log=(self.path/'server.log').open('w')
        self.process=subprocess.Popen(command,cwd=a.source,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        log.close()
        self.client=httpx.AsyncClient(base_url=f'http://127.0.0.1:{a.port}',trust_env=False,timeout=3600)
    async def ready(self):
        deadline=time.monotonic()+2400
        while time.monotonic()<deadline:
            if self.process.poll() is not None: raise RuntimeError(f'service exited: {self.path}/server.log')
            try:
                r=await self.client.get('/health',timeout=2)
                if r.is_success and r.json().get('status')=='ready':
                    write_json(self.path/'health.json',r.json());return
            except (httpx.HTTPError, ValueError): pass
            await asyncio.sleep(3)
        raise TimeoutError(f'service health timed out: {self.path}')
    async def metrics(self):
        r=await self.client.get('/metrics');r.raise_for_status();return r.json()
    async def measure(self,rows,eos,concurrency=4):
        before=await self.metrics()
        records,seconds,peak=await cohort(self.client,SimpleNamespace(model_name='qwen38-tp4',arm='orthrus'),rows,concurrency,2048,eos,False)
        after=await self.metrics()
        b,a=before['tp4']['speculative'],after['tp4']['speculative']
        counters={k:a[k]-b[k] for k in ('rounds','accepted','proposed','capacity_fallbacks','nonfinite_fallbacks')}
        if min(counters.values())<0 or counters['nonfinite_fallbacks'] or not counters['rounds']:
            raise RuntimeError(f'invalid generation counters: {counters}')
        return dict(summary=summarize(records,seconds,counters),requests=records,before=before,after=after,peak=peak)
    async def close(self):
        if hasattr(self,'client'): await self.client.aclose()
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGTERM)
            try: self.process.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid,signal.SIGKILL);self.process.wait(timeout=10)


async def frozen_eval(service,split,filename,with_canary=True):
    held=await service.measure(split['heldout'],split['eos']);check_frozen(held['before'],held['after'])
    canary=None
    if with_canary:
        canary=await service.measure(split['canary'],split['eos']);check_frozen(canary['before'],canary['after'])
    write_json(filename,dict(heldout=held,canary=canary))
    h=held['summary']
    return dict(heldout_accept_len=h['draft_accepted_per_round'],heldout_tps_frozen=h['tok_s'],
                canary_gsm8k_accept_len=canary['summary']['draft_accepted_per_round'] if canary else None)


async def arm(args,split,name,n,lr,mask,steps,base=None,gate=None,same_requests=None,grad_accum=4,weight_decay=.01,extend=True):
    path=args.output/name
    done=path/'complete.json'
    if done.is_file(): return load(done)
    if path.exists(): path.rename(path.with_name(path.name+f'.incomplete-{time.time_ns()}'))
    s=Service(args,path,n,lr,mask,gate,grad_accum,weight_decay)
    screening=name.startswith("screen-")
    stream=split['adaptation']; eos=split['eos']; points=[]; used=generated=0; elapsed=0.0
    try:
        started = time.monotonic()
        s.start(steps[0] if n else 0, steps[0] if screening else (800 if extend else steps[-1]))
        await s.ready()
        startup_wall_s = time.monotonic()-started
        first_cohort_wall_s = None
        print(name, "service ready", flush=True)
        if not n:
            await s.measure(stream[:4],eos)
            result=dict(last_n=0,**snapshot(await s.metrics(),0,0),**await frozen_eval(s,split,path/'baseline.json'))
            write_json(done,[result]);return [result]
        async def train(target,limit=None):
            nonlocal used,generated,elapsed,first_cohort_wall_s
            while (limit is None or used<limit):
                current=online(await s.metrics())
                if current.get('evaluation_paused') and current['evaluation_target']==target:
                    if limit is None: break
                if used>=len(stream)*16: raise RuntimeError('adaptation stream exhausted 16 deterministic passes')
                count=min(4,limit-used) if limit is not None else 4
                rows=[stream[(used+i)%len(stream)] for i in range(count)]
                if used == 0:
                    print(name, 'first adaptation cohort started', flush=True)
                try:
                    r=await s.measure(rows,eos)
                except Exception:
                    print(name, 'adaptation cohort failed at completed requests', used,
                          'target step', target, 'prompt IDs', [row['id'] for row in rows], flush=True)
                    try:
                        response=await s.client.get('/metrics', timeout=5)
                        response.raise_for_status()
                        write_json(path/'failure-metrics.json',response.json())
                    except Exception:
                        pass
                    raise
                if used == 0: first_cohort_wall_s = r['summary']['wall_s']
                used+=count;generated+=r['summary']['output_tokens'];elapsed+=r['summary']['wall_s']
                if used == count or used%32==0:
                    print(name,'requests',used,'optimizer steps',online(r['after']).get('updates'),flush=True)
            m=await s.metrics();o=online(m)
            if limit is None and (o['updates']!=target or not (o.get('evaluation_paused') or o.get('stopped'))):
                raise RuntimeError(f'expected published paused step {target}, got {o}')
            return m
        targets=list(steps)
        for target in targets:
            if points: write_json(s.control,{'target':target})
            m=await train(target,same_requests)
            if same_requests is not None:
                # The gated arm sees the identical request prefix; fewer steps
                # may finish. Discard partial accumulation before evaluation.
                if not online(m).get('stopped'):
                    write_json(s.control,{'detach':True});await s.measure(stream[:4],eos)
                m=await s.metrics()
            result=dict(last_n=n,lr=lr,mask=mask,gate=gate,grad_accum=grad_accum,
                        checkpoint_every=checkpoint_interval(n),weight_decay=weight_decay,
                        adaptation_requests=used,startup_wall_s=startup_wall_s,
                        first_adaptation_cohort_wall_s=first_cohort_wall_s,**snapshot(m,generated,elapsed))
            result.update(await frozen_eval(s,split,path/f'eval-u{result["step_U"]}.json',with_canary=not screening))
            result['break_even_tokens']=break_even(base['heldout_tps_frozen'],result['heldout_tps_frozen'],result['cum_update_wall_s'])
            points.append(result);write_json(path/'checkpoints.json',points)
            print(name,'checkpoint',result,flush=True)
            if extend and target==400 and same_requests is None and result['heldout_accept_len']-points[-2]['heldout_accept_len']>=.10:
                targets.extend([600,800])
            if extend and target>=400 and same_requests is None and len(points)>=3:
                gains=[points[i]['heldout_accept_len']-points[i-1]['heldout_accept_len'] for i in (-2,-1)]
                if gains[-1]<0 or all(g<.05 for g in gains):
                    break
        detached_before_eval=points[-1]['stopped']
        if not online(await s.metrics()).get('stopped'):
            write_json(s.control,{'detach':True});await s.measure(stream[:4],eos)
        end=await s.metrics()
        if not online(end).get('stopped'): raise RuntimeError('Freeze & Detach failed')
        registry=online(end).get('registry') or {}
        if registry.get('native_callables') is None or registry.get('final_callables')!=registry['native_callables']:
            raise RuntimeError('Online callable registry did not return to native count')
        final=({k:points[-1][k] for k in ('heldout_accept_len','heldout_tps_frozen','canary_gsm8k_accept_len')} if detached_before_eval else await frozen_eval(s,split,path/'detached.json'))
        points[-1]['resident_frozen_accept_len']=points[-1]['heldout_accept_len']
        points[-1]['resident_frozen_tps']=points[-1]['heldout_tps_frozen']
        points[-1].update(final,detached=True,stopped=True,registry=online(end).get('registry'))
        points[-1]['break_even_tokens']=break_even(base['heldout_tps_frozen'],final['heldout_tps_frozen'],points[-1]['cum_update_wall_s'])
        if screening and points[-1]['heldout_accept_len'] >= base['heldout_accept_len']:
            repeat = await frozen_eval(s,split,path/'confirm-u100.json',with_canary=False)
            points[-1]['heldout_accept_len_confirm'] = repeat['heldout_accept_len']
            points[-1]['heldout_tps_frozen_confirm'] = repeat['heldout_tps_frozen']
        write_json(done,points);return points
    finally: await s.close()


def choose(points,baseline):
    # Prefer a positive-throughput point without measured canary regression.
    valid=[p for p in points if p['canary_gsm8k_accept_len']>=baseline['canary_gsm8k_accept_len']-.05 and p['break_even_tokens'] is not None]
    if valid:
        def dominates(q,p):
            qv=(-q['cum_update_wall_s'],q['heldout_accept_len'],q['heldout_tps_frozen'])
            pv=(-p['cum_update_wall_s'],p['heldout_accept_len'],p['heldout_tps_frozen'])
            return all(x>=y for x,y in zip(qv,pv)) and qv!=pv
        frontier=[p for p in valid if not any(dominates(q,p) for q in valid)]
        return min(frontier,key=lambda p:p['break_even_tokens'])
    return max(points,key=lambda p:(p['heldout_accept_len'],-p['cum_update_wall_s']))


def confirmed_score(point):
    values = (point.get('heldout_accept_len'), point.get('heldout_accept_len_confirm'))
    if any(v is None or not math.isfinite(v) for v in values):
        return -math.inf
    return min(values)


def screening_report(output, baseline, points, complete=True):
    threshold = baseline['heldout_accept_len']
    eligible = [p for p in points if confirmed_score(p) >= threshold and p.get('detached')]
    winner = max(eligible, key=lambda p:(confirmed_score(p), -p['cum_update_wall_s']), default=None)
    status = ('PASS' if winner else 'NO_GO') if complete else 'RUNNING'
    write_json(output/'screening-v3.json',dict(status=status,baseline=baseline,winner=winner,points=points))
    columns = ('lr','grad_accum','mask','checkpoint_every','heldout_accept_len','heldout_accept_len_confirm',
               'cum_update_wall_s','first_step_update_wall_s','post_first_step_update_wall_s',
               'steady_mean_window_ms','cold_excess_est_s','startup_wall_s','first_adaptation_cohort_wall_s')
    lines = ['\t'.join((*columns,'eligible'))]
    for p in points:
        lines.append('\t'.join(str(p.get(k,'—')) for k in columns) + '\t' + str(p in eligible))
    (output/'screening-v3.tsv').write_text('\n'.join(lines)+'\n')
    return winner


async def main(args):
    split=load(args.split)
    baseline=(await arm(args,split,'baseline',0,0,'all_valid',(0,)))[0]
    screenings=[]
    for accum in SCREEN_ACCUMS:
        for lr in SCREEN_LRS:
            mask='accepted_plus_one'
            screenings.extend(await arm(args,split,f'screen-{lr:g}-a{accum}-{mask}-ckpt{checkpoint_interval(4)}',4,lr,mask,(100,),baseline,grad_accum=accum))
            screening_report(args.output,baseline,screenings,complete=False)
    winner=screening_report(args.output,baseline,screenings)
    if winner is None:
        print('SCREENING NO_GO: no candidate matched baseline twice; main matrix withheld',flush=True)
        return
    print('SCREENING PASS:',winner,flush=True)
    lr, mask, accum = winner['lr'],winner['mask'],winner['grad_accum']
    suffix = f'-lr{lr:g}-a{accum}-{mask}'
    all_points={}
    for n in LEVELS:
        all_points[str(n)]=await arm(args,split,f'last-{n}{suffix}-ckpt{checkpoint_interval(n)}',n,lr,mask,STEPS,baseline,grad_accum=accum)
        write_json(args.output/'progress-v3.json',dict(baseline=baseline,levels=all_points))
    best=choose([points[-1] for points in all_points.values()],baseline)
    all_points['SpeCo']=await arm(args,split,f'speco-last-{best["last_n"]}{suffix}-ckpt{checkpoint_interval(best["last_n"])}-gate{args.gate}-r{best["adaptation_requests"]}',best['last_n'],lr,mask,(best['step_U'],),baseline,gate=args.gate,same_requests=best['adaptation_requests'],grad_accum=accum)
    write_json(args.output/'results-v3.json',dict(baseline=baseline,levels=all_points,screening=winner,speco_control=best))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('source','model','head','split','output'): p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--gate',type=int,choices=(6,7),default=6)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);asyncio.run(main(args))
