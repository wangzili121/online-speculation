"""Same-prompt learning diagnosis, followed by capacity and domain tests on success."""
import argparse
import asyncio
import math
from pathlib import Path
from statistics import mean
import time

from experiment import Service, arm, check_frozen, frozen_eval, load, online, snapshot
from prepare import write_json

MASK = "accepted_plus_one"
MIN_GAIN = .50
MAX_ROUNDS = 8
MIN_ROUNDS = 6
MIN_STEPS = 100
MAX_STEPS = 150


def prompt_keys(rows):
    return {tuple(row["tokens"]) for row in rows}


def domain_split(original,pool,normalize=None):
    if original["eos"] != pool["eos"]:
        raise ValueError("Code fixture has different EOS")
    rows, ids, tokens, texts = [], set(), prompt_keys(original["canary"]), set()
    for row in pool["rows"]["livecodebench"]:
        key=tuple(row["tokens"])
        text=normalize(row) if normalize else None
        if row["id"] in ids or key in tokens or (normalize and text in texts):
            continue
        rows.append(row)
        ids.add(row["id"])
        tokens.add(key)
        if normalize:texts.add(text)
    cut=int(len(rows)*.7)
    if cut<50 or len(rows)-cut<16:
        raise ValueError("Insufficient LiveCodeBench domain samples")
    return dict(adaptation=rows[:cut],heldout=rows[cut:],canary=original["canary"],eos=original["eos"])


def matched_loss(before, after):
    def key(row):
        return tuple(row[x] for x in ("prompt","anchor","prefix","teacher","valid"))
    a,b={},{}
    for records,dest in ((before,a),(after,b)):
        for row in records:
            k=key(row)
            if k in dest:
                raise ValueError("Duplicate identical probe window")
            dest[k]=row["loss"]
    shared=a.keys() & b.keys()
    am,bm=(mean(values[k] for k in shared) for values in (a,b)) if shared else (None,None)
    return dict(before_windows=len(a),after_windows=len(b),matched_windows=len(shared),
                before_all_mean=mean(a.values()),after_all_mean=mean(b.values()),
                matched_before_mean=am,matched_after_mean=bm,
                matched_loss_change_pct=(bm/am-1)*100 if am else None,
                matched_prompts=len({k[0] for k in shared}))


def eligible(before, after, repeat):
    return (after-before>=MIN_GAIN and repeat is not None and repeat-before>=MIN_GAIN)


def write_status(root, phase, **fields):
    write_json(root/"diagnosis-status.json",dict(phase=phase,**fields))
    print("DIAGNOSIS",phase,fields,flush=True)


async def probe(s, rows, eos, path):
    before=online(await s.metrics())
    write_json(s.control,{"probe":True})
    result=await s.measure(rows,eos,concurrency=1)
    after=online(result["after"])
    if any(after.get(k)!=before.get(k) for k in ("updates","published","windows")):
        raise RuntimeError("Frozen loss probe changed training state")
    records=after.get("diagnostic_probe_records",[])
    if not records or not after.get("diagnostic_probing"):
        raise RuntimeError("Frozen loss probe did not capture teacher windows")
    write_json(path,dict(records=records,summary=result["summary"],requests=result["requests"],
                         updates=after["updates"],published=after["published"]))
    return records


async def overfit(args, original):
    root=args.output/"overfit-last16"
    done=root/"complete.json"
    if done.exists():
        return load(done)
    if root.exists():
        root.rename(root.with_name(root.name+f".incomplete-{time.time_ns()}"))
    rows=[r for r in original["adaptation"] if r["id"].startswith("alpaca:")][:16]
    if len(rows)!=16 or len(prompt_keys(rows))!=16 or prompt_keys(rows)&prompt_keys(original["heldout"]):
        raise ValueError("Expected 16 disjoint unique Alpaca adaptation prompts")
    root.mkdir(parents=True)
    write_json(root/"prompts.json",rows)
    eos=original["eos"]
    s=Service(args,root,16,2e-5,MASK,grad_accum=8,weight_decay=0)
    try:
        s.start(MAX_STEPS,MAX_STEPS+1,initial_control={"pause":True})
        await s.ready()
        print("OVERFIT service ready",flush=True)
        baseline=await s.measure(rows,eos)
        check_frozen(baseline["before"],baseline["after"])
        write_json(root/"baseline.json",baseline)
        before_tau=baseline["summary"]["draft_accepted_per_round"]
        print("OVERFIT before acceptance",before_tau,flush=True)
        before_records=await probe(s,rows,eos,root/"loss-before.json")
        pre=online(await s.metrics())
        write_json(s.control,{"target":MAX_STEPS})
        elapsed=0.0;generated=0;requests=0;rounds=[];training=None
        for epoch in range(1,MAX_ROUNDS+1):
            for i in range(0,len(rows),4):
                r=await s.measure(rows[i:i+4],eos)
                generated+=r["summary"]["output_tokens"]
                elapsed+=r["summary"]["wall_s"]
                requests+=4
                training=online(r["after"])
            rounds.append(dict(epoch=epoch,requests=requests,updates=training["updates"],published=training["published"]))
            write_json(root/"training-progress.json",rounds)
            print("OVERFIT pass",epoch,"updates",training["updates"],"requests",requests,flush=True)
            if training["updates"]>=MAX_STEPS or (epoch>=MIN_ROUNDS and training["updates"]>=MIN_STEPS):
                break
        if training["updates"]!=training["published"] or training["updates"]==0:
            raise RuntimeError("Overfit training did not publish complete updates")
        train_metrics=await s.metrics()
        timing=snapshot(train_metrics,generated,elapsed)
        probe_snapshot_ms=pre.get("total_snapshot_ms",0)
        timing["cum_update_wall_s"] -= probe_snapshot_ms/1000
        if timing["post_first_step_update_wall_s"] is not None:
            timing["post_first_step_update_wall_s"] -= probe_snapshot_ms/1000
        timing["total_snapshot_ms"] -= probe_snapshot_ms
        timing["windows_seen"] -= pre.get("captured_windows",0)
        write_json(root/"training-metrics.json",train_metrics)
        after_records=await probe(s,rows,eos,root/"loss-after.json")
        loss=matched_loss(before_records,after_records)
        write_json(s.control,{"detach":True})
        await s.measure(rows[:1],eos,concurrency=1)
        final_stats=online(await s.metrics())
        registry=final_stats.get("registry") or {}
        if not final_stats.get("stopped") or registry.get("native_callables") is None or registry.get("final_callables")!=registry["native_callables"]:
            raise RuntimeError("Freeze & Detach failed")
        if final_stats["updates"]!=training["updates"] or final_stats["published"]!=training["published"]:
            raise RuntimeError("Frozen probe/detach changed published optimizer steps")
        final=await s.measure(rows,eos)
        check_frozen(final["before"],final["after"])
        write_json(root/"after.json",final)
        after_tau=final["summary"]["draft_accepted_per_round"]
        repeat_tau=None
        if after_tau-before_tau>=MIN_GAIN:
            repeat=await s.measure(rows,eos)
            check_frozen(repeat["before"],repeat["after"])
            write_json(root/"after-repeat.json",repeat)
            repeat_tau=repeat["summary"]["draft_accepted_per_round"]
        result=dict(before_accept=before_tau,after_accept=after_tau,repeat_accept=repeat_tau,
                    delta_accept=after_tau-before_tau,eligible=eligible(before_tau,after_tau,repeat_tau),
                    min_gain=MIN_GAIN,passes=len(rounds),adaptation_requests=requests,loss=loss,
                    before_tps=baseline["summary"]["tok_s"],after_tps=final["summary"]["tok_s"],
                    loss_before_wall_s=load(root/"loss-before.json")["summary"]["wall_s"],
                    loss_after_wall_s=load(root/"loss-after.json")["summary"]["wall_s"],
                    last_n=16,lr=2e-5,grad_accum=8,weight_decay=0,detached=True,**timing)
        # The timing snapshot precedes detach, so replace its resident registry.
        result.update(registry=registry,stopped=True)
        write_json(done,result)
        print("OVERFIT result",result,flush=True)
        return result
    finally:
        await s.close()


def report(root, overfit_result, baseline, levels, code_baseline=None, code_points=None):
    v=overfit_result
    lines=["# Online diagnosis — step 750", "",
           f"Same 16 Alpaca prompts, last-16, {v['passes']} passes, {v['step_U']} updates, lr=2e-5, accum=8, weight decay=0.",
           f"Acceptance {v['before_accept']:.4f} → {v['after_accept']:.4f} ({v['delta_accept']:+.4f}); confirmation {v['repeat_accept']}; gate {v['eligible']}.",
           f"Frozen loss-probe windows: {v['loss']['before_windows']} before, {v['loss']['after_windows']} after, {v['loss']['matched_windows']} exactly matched across {v['loss']['matched_prompts']} prompts.",
           f"All-probe mean loss {v['loss']['before_all_mean']:.4f} → {v['loss']['after_all_mean']:.4f}; matched-window mean {v['loss']['matched_before_mean']} → {v['loss']['matched_after_mean']}.",
           "Loss probes use resident weights without optimizer collect or publication. Matching includes prompt, absolute anchor, prefix and teacher token hashes. All-window loss need not have identical positions.",
           "", f"Alpaca reference acceptance: {baseline['heldout_accept_len']:.4f}.", "",
           "| Arm | Steps | Held-out acceptance | Δ | Frozen tok/s | GSM8K acceptance | Update seconds |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    def add(name,points,base):
        for p in points:
            lines.append(f"| {name} | {p['step_U']} | {p['heldout_accept_len']:.4f} | {p['heldout_accept_len']-base['heldout_accept_len']:+.4f} | {p['heldout_tps_frozen']:.2f} | {p['canary_gsm8k_accept_len']:.4f} | {p['cum_update_wall_s']:.2f} |")
    for name,points in levels.items():add(name,points,baseline)
    if code_baseline is not None:
        add("LiveCodeBench baseline",[code_baseline],code_baseline)
        if code_points:add("LiveCodeBench last-16",code_points,code_baseline)
    (root/"DIAGNOSIS.md").write_text("\n".join(lines)+"\n")


async def main(args):
    original=load(args.split)
    baseline=load(args.baseline)[0]
    if len(original["heldout"])!=64 or len(original["canary"])!=16 or baseline["step_U"]!=0:
        raise ValueError("Original baseline or split invalid")
    write_status(args.output,"OVERFIT")
    v=await overfit(args,original)
    report(args.output,v,baseline,{})
    if not v["eligible"]:
        write_status(args.output,"NO_GO",overfit=v)
        return
    write_status(args.output,"OVERFIT_PASS",delta=v["delta_accept"])
    levels={}
    for n in (16,32):
        name=f"alpaca-last-{n}-wd0"
        write_status(args.output,name)
        levels[name]=await arm(args,original,name,n,1e-5,MASK,(200,400),baseline,
                               grad_accum=16,weight_decay=0,extend=False)
        report(args.output,v,baseline,levels)
    domain=load(args.domain)
    write_status(args.output,"LIVECodeBench_BASELINE",train=len(domain["adaptation"]),heldout=len(domain["heldout"]))
    code_base=(await arm(args,domain,"code-baseline",0,0,"all_valid",(0,)))[0]
    report(args.output,v,baseline,levels,code_base)
    write_status(args.output,"LIVECodeBench_LAST16")
    code_points=await arm(args,domain,"code-last-16-wd0",16,1e-5,MASK,(200,),code_base,
                          grad_accum=16,weight_decay=0,extend=False)
    report(args.output,v,baseline,levels,code_base,code_points)
    write_status(args.output,"COMPLETE",overfit_delta=v["delta_accept"],
                 alpaca={k:ps[-1]["heldout_accept_len"] for k,ps in levels.items()},
                 code_delta=code_points[-1]["heldout_accept_len"]-code_base["heldout_accept_len"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("source","model","head","split","output","baseline","domain"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);asyncio.run(main(args))
