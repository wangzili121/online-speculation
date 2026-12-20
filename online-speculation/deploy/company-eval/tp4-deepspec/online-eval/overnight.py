"""Two independent online adaptation suites with frozen checkpoint loss probes."""
import argparse
import asyncio
import gzip
import json
from pathlib import Path
import time
import unicodedata

from diagnosis import matched_loss, probe
from experiment import Service, arm, break_even, frozen_eval, load, online, snapshot
from prepare import DATASETS, digest, read_source, write_json
from overnight_report import report

LEVELS=(32,16,8,4)
STEPS=(50,100,200,400)
LR=2e-5
ACCUM=16
MASK="accepted_plus_one"


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC",text).casefold().split())


def tokenize(tokenizer,text):
    chat=tokenizer.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                      add_generation_prompt=True,enable_thinking=False)
    return tokenizer(chat,add_special_tokens=False)["input_ids"]


def alpaca_split(original,pack,data,tokenizer):
    blob=(pack/"alpaca-2000.jsonl.gz").read_bytes()
    manifest=load(pack/"alpaca-2000-manifest.json")
    if digest(blob)!=manifest["pack_sha256"] or manifest["training_rows"]!=2000:
        raise ValueError("Pack checksum/count mismatch")
    raw=dict(read_source(data,"alpaca",DATASETS["alpaca"][1]))
    held=original["heldout"]
    if len(held)!=64 or len(original["canary"])!=16:
        raise ValueError("Expected the original 64/16 evaluation split")
    if [r["id"] for r in held]!=manifest["predicted_heldout_ids"]:
        raise ValueError("The actual frozen 64 prompt IDs differ from the offline pack's exclusion set")
    pool_ids=set(manifest["deepspec_pool_ids"])
    protected_text={normalized(raw[i]) for i in pool_ids}
    protected_tokens=set()
    protected_decoded=set()
    for row in held+original["canary"]:
        if row["id"].startswith("alpaca:") and tokenize(tokenizer,raw[int(row["id"].split(":")[1])])!=row["tokens"]:
            raise ValueError("Actual frozen Alpaca token IDs disagree with source text")
        protected_tokens.add(tuple(row["tokens"]))
        protected_decoded.add(normalized(tokenizer.decode(row["tokens"],skip_special_tokens=True)))
    stream=[]
    ids=set()
    for line in gzip.decompress(blob).decode().splitlines():
        row=json.loads(line)
        index=int(row["id"].split(":")[1])
        text=row["prompt"]
        if index in pool_ids or normalized(text) in protected_text or normalized(text)!=normalized(raw[index]):
            raise ValueError("Packed prompt overlaps DeepSpec evaluation pool or source identity differs")
        tokens=tokenize(tokenizer,text)
        key=tuple(tokens)
        decoded=normalized(tokenizer.decode(tokens,skip_special_tokens=True))
        if not tokens or len(tokens)+2048>4096 or key in protected_tokens or decoded in protected_decoded or row["id"] in ids:
            raise ValueError(f"Duplicate or oversized prompt: {row['id']}")
        protected_tokens.add(key);protected_decoded.add(decoded);ids.add(row["id"])
        stream.append(dict(id=row["id"],tokens=tokens))
    if len(stream)!=2000:
        raise ValueError("Expected exactly 2,000 usable prompts")
    return dict(adaptation=stream,heldout=held,canary=original["canary"],eos=original["eos"])


def stopping(points,n):
    """Return the stop reason, or whether the next checkpoint should run."""
    u=points[-1]["step_U"]
    if u<200:return None
    if points[0]["canary_gsm8k_accept_len"]-points[-1]["canary_gsm8k_accept_len"]>.20:
        return "canary_drop"
    gains=[b["heldout_accept_len"]-a["heldout_accept_len"] for a,b in zip(points,points[1:])]
    if gains[-1]<0:return "acceptance_drop"
    if len(gains)>=2 and all(g<.03 for g in gains[-2:]):return "converged"
    if u==400 and (n not in (32,16) or gains[-1]<.08):return "400_step_endpoint"
    if u==800:return "800_step_endpoint"
    return None


def make_probe_rows(split,baseline):
    counts={r["id"]:r["completion_tokens"] for r in baseline["heldout"]["requests"]}
    # Fixed positions/length ceiling keeps the extra frozen loss probe affordable.
    rows=[dict(r,fixed_output_tokens=min(256,counts[r["id"]])) for r in split["heldout"] if counts[r["id"]]>=32][:16]
    if len(rows)!=16:raise ValueError("Not enough held-out prompts with at least 32 generated tokens")
    return rows


def checked_write(path,obj):
    if path.exists() and load(path)!=obj:raise ValueError(f"Frozen input mismatch: {path}")
    write_json(path,obj)


async def evaluate_arm(args,split,root,n,probe_rows):
    name=f"last-{n}";path=root/name;done=path/"complete.json"
    if done.exists():return load(done)
    if path.exists():path.rename(path.with_name(path.name+f".incomplete-{time.time_ns()}"))
    s=Service(args,path,n,LR,MASK,grad_accum=ACCUM,weight_decay=0)
    points=[];used=generated=0;elapsed=0.;probe_ms=0.;probe_windows=0;probe_wall=0.
    try:
        started=time.monotonic();s.start(50,801,initial_control={"pause":True});await s.ready()
        startup=time.monotonic()-started
        print(root.name,name,"ready",flush=True)

        async def frozen_probe(u):
            nonlocal probe_ms,probe_windows,probe_wall
            before=online(await s.metrics())
            f=path/f"loss-u{u}.json"
            records=await probe(s,probe_rows,split["eos"],f)
            after=online(await s.metrics())
            probe_ms+=after.get("total_snapshot_ms",0)-before.get("total_snapshot_ms",0)
            probe_windows+=after.get("captured_windows",0)-before.get("captured_windows",0)
            probe_wall+=load(f)["summary"]["wall_s"]
            return records

        # Per-arm U0 control and a fixed, read-only loss probe.
        base=dict(last_n=n,lr=LR,grad_accum=ACCUM,weight_decay=0,mask=MASK,checkpoint_every=4 if n==32 else 0,
                  **snapshot(await s.metrics(),0,0),
                  **await frozen_eval(s,split,path/"eval-u0.json"))
        first_records=await frozen_probe(0)
        base.update(loss=matched_loss(first_records,first_records),startup_wall_s=startup,
                    probe_wall_s=probe_wall,adaptation_requests=0,unique_adaptation_prompts=0,stream_size=len(split["adaptation"]),break_even_tokens=None,steady_update_wall_s=0)
        points.append(base);write_json(path/"checkpoints.json",points)
        targets=list(STEPS)
        for target in targets:
            write_json(s.control,{"target":target})
            while True:
                r=await s.measure([split["adaptation"][(used+i)%len(split["adaptation"])] for i in range(4)],split["eos"])
                used+=4;generated+=r["summary"]["output_tokens"];elapsed+=r["summary"]["wall_s"]
                o=online(r["after"])
                if used%32==0:print(root.name,name,"requests",used,"updates",o["updates"],flush=True)
                if o["updates"]==target and o.get("evaluation_paused"):break
                if o["updates"]>target or o.get("stopped") or used>=len(split["adaptation"])*16:
                    raise RuntimeError(f"{name} could not reach target {target}")
            m=await s.metrics()
            p=dict(last_n=n,lr=LR,grad_accum=ACCUM,weight_decay=0,mask=MASK,checkpoint_every=4 if n==32 else 0,
                   **snapshot(m,generated,elapsed),
                   **await frozen_eval(s,split,path/f"eval-u{target}.json"))
            # Training timing counters include snapshot calls also made by loss probes.
            p["cum_update_wall_s"]-=probe_ms/1000
            p["post_first_step_update_wall_s"]-=probe_ms/1000
            p["total_snapshot_ms"]-=probe_ms
            p["windows_seen"]-=probe_windows
            p.update(steady_update_wall_s=p["post_first_step_update_wall_s"],adaptation_requests=used,
                     unique_adaptation_prompts=min(used,len(split["adaptation"])),stream_size=len(split["adaptation"]),startup_wall_s=startup,
                     break_even_tokens=break_even(base["heldout_tps_frozen"],p["heldout_tps_frozen"],p["cum_update_wall_s"]))
            records=await frozen_probe(target)
            p.update(loss=matched_loss(first_records,records),probe_wall_s=probe_wall)
            points.append(p)
            reason=stopping(points,n)
            p["stop_reason"]=reason
            write_json(path/"checkpoints.json",points)
            print(root.name,name,"checkpoint",target,"acceptance",p["heldout_accept_len"],
                  "matched_loss_change_pct",p["loss"]["matched_loss_change_pct"],"canary",p["canary_gsm8k_accept_len"],
                  "stop",reason,flush=True)
            if reason:break
            if target==400:targets.extend([600,800])

        # The completed final checkpoint must be remeasured after detaching.
        write_json(s.control,{"detach":True})
        await s.measure(split["adaptation"][:1],split["eos"],concurrency=1)
        detached=online(await s.metrics())
        registry=detached.get("registry") or {}
        if (not detached.get("stopped") or detached["updates"]!=points[-1]["step_U"]
                or detached["published"]!=points[-1]["step_U"]
                or registry.get("native_callables") is None or registry.get("final_callables")!=registry["native_callables"]):
            raise RuntimeError("Freeze & Detach did not restore native registry at exact step")
        final=await frozen_eval(s,split,path/"detached.json")
        points[-1]["resident_frozen_tps"]=points[-1]["heldout_tps_frozen"]
        points[-1]["resident_frozen_accept"]=points[-1]["heldout_accept_len"]
        points[-1].update(final,detached=True,stopped=True,registry=registry)
        points[-1]["break_even_tokens"]=break_even(base["heldout_tps_frozen"],final["heldout_tps_frozen"],points[-1]["cum_update_wall_s"])
        write_json(path/"checkpoints.json",points);write_json(done,points)
        return points
    finally:
        await s.close()


async def suite(args,name,split):
    root=args.output/name;root.mkdir(parents=True,exist_ok=True)
    checked_write(root/"split.json",split)
    from types import SimpleNamespace
    baseline_args=SimpleNamespace(**vars(args));baseline_args.output=root
    baseline=(await arm(baseline_args,split,"baseline",0,0,"all_valid",(0,)))[0]
    probe_rows=make_probe_rows(split,load(root/"baseline"/"baseline.json"))
    checked_write(root/"probe-prompts.json",probe_rows)
    levels={}
    for n in LEVELS:
        write_json(args.output/"overnight-status.json",dict(suite=name,arm=f"last-{n}",phase="RUNNING"))
        levels[str(n)]=await evaluate_arm(args,split,root,n,probe_rows)
        report(root,name,baseline,levels)
    write_json(root/"SUITE_COMPLETE.json",dict(suite=name,levels=list(levels)))
    print("SUITE COMPLETE",name,root,flush=True)


async def main(args):
    from transformers import AutoTokenizer
    original=load(args.split);code=load(args.domain)
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    alpaca=alpaca_split(original,args.pack,args.data,tokenizer)
    if len(code["adaptation"])!=350 or len(code["heldout"])!=150 or code["canary"]!=original["canary"]:
        raise ValueError("LiveCodeBench split differs from frozen 350/150")
    print("Verified expanded Alpaca split: train=2000 held-out=64 overlap=0",flush=True)
    print("Verified LiveCodeBench split: train=350 held-out=150",flush=True)
    await suite(args,"alpaca-2000",alpaca)
    await suite(args,"livecodebench",code)
    write_json(args.output/"overnight-status.json",dict(phase="COMPLETE"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("source","model","head","split","output","domain","pack","data"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--port",type=int,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True);asyncio.run(main(args))
