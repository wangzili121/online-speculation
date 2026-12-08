"""Run an isolated same-card test of exact categorical sampling with a different RNG stream."""

import json
import os
from pathlib import Path
import random
import socket
from threading import Thread
from time import monotonic_ns, sleep
from types import MethodType

import uvicorn

from serving import api, runtime
from serving.distributed import ServingConfig
from serving.engine import InferenceEngine
from serving.orthrus import runner as runner_mod
from serving.runtime import TensorParallelRunner
from benchmark import fetch, stream
from cdf_draw import inverse_cdf
from width_sources import local_prompts


def main():
    config=ServingConfig.from_env()
    assert config.max_model_len==4096 and config.max_num_seqs==1 and config.draft_width==8
    engine=InferenceEngine(config)
    runner=engine.runner
    if os.getenv("BENCH_COMPILE_ONLY")=="1":
        print(f"Compiled {len(runner.compile_programs())} programs",flush=True)
        return
    api.InferenceEngine=lambda _:engine
    baseline_draw=runner_mod.draw
    orth=runner._run_batch
    ar=MethodType(TensorParallelRunner._run_batch,runner)
    prompts=local_prompts(engine, Path(os.environ["BENCH_DATA"]),1)
    runs=[("fixed",name, values[0]) for name, values in prompts.items() if name!="mt-bench"]
    runs += [("eos",name,p) for _,name,p in runs]
    report=dict(complete=False,context=4096,tp=2,cards=os.environ["BENCH_PHYSICAL_CARDS"],
                source=os.environ["BENCH_SOURCE"],temperature=1.0, rows=[], failures=[], repeat_mismatches=[])
    path=Path(os.environ["BENCH_OUTPUT"])/"report.json"

    def save():
        temporary=path.with_suffix(".tmp")
        temporary.write_text(json.dumps(report,separators=(",",":")))
        temporary.replace(path)

    def idle():
        deadline=monotonic_ns()+10_000_000_000
        while monotonic_ns()<deadline:
            if not runner.requests and not engine.scheduler.active:
                return
            sleep(.015)
        raise RuntimeError("Request did not retire")

    def measure(group,name,prompt,method,alternative,limit,forced):
        idle()
        sampler=inverse_cdf if alternative else baseline_draw
        runner_mod.draw=runtime.draw=sampler
        engine.scheduler.speculative_tokens=0 if method=="ar" else 7
        emitted=rounds=0

        def track(slots,publish_outputs=None,**kwargs):
            nonlocal emitted, rounds
            before=runner.spec_stats["rounds"]
            out=(ar if method=="ar" else orth)(slots,publish_outputs,**kwargs)
            delta=runner.spec_stats["rounds"]-before
            if delta:
                rounds+=delta
                emitted+=sum(map(len,out))
            return out

        runner._run_batch=track
        before=runner.spec_stats.copy()
        row=stream(url,prompt,limit,temperature=1,ignore_eos=forced)
        idle()
        stats={k:runner.spec_stats[k]-v for k,v in before.items()}
        assert rounds==stats["rounds"]
        return dict(group=group,name=name,method=method,cdf=alternative,cap=limit,stats=stats,
                    committed_in_spec_rounds=emitted, **row)

    server=uvicorn.Server(uvicorn.Config(api.app,log_level="warning",access_log=False))
    sock=socket.socket()
    sock.bind(("127.0.0.1",0))
    sock.listen(128)
    url=f"http://127.0.0.1:{sock.getsockname()[1]}"
    thread=Thread(target=server.run,kwargs={"sockets":[sock]})
    save()
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    thread.start()
    try:
        deadline=monotonic_ns()+1_200_000_000_000
        while not server.started and thread.is_alive() and monotonic_ns()<deadline:
            sleep(.1)
        assert server.started
        fetch(url,"/health")
        sample=runs[0][2]
        for method in ("ar","orthrus"):
            for fast in (False, True):
                first=measure("warmup","gsm8k",sample,method,fast,12,True)
                second=measure("warmup","gsm8k",sample,method,fast,12,True)
                if first["tokens"]!=second["tokens"]:
                    report["repeat_mismatches"].append([method,fast])
        order=random.Random(980406)
        for group,name,prompt in runs:
            options=[(m,f) for m in ("ar","orthrus") for f in (False,True)]
            order.shuffle(options)
            for method,fast in options:
                try:
                    row=measure(group,name,prompt,method,fast,128 if group=="fixed" else 2048,group=="fixed")
                except Exception as error:
                    report["failures"].append([group,name,method,fast,str(error)])
                    save()
                    raise
                report["rows"].append(row)
                save()
                print(group,name,method,fast,len(row["tokens"]),round(len(row["tokens"])*1e9/row["elapsed_ns"],2),flush=True)
        report["complete"]=True
        save()
    finally:
        server.should_exit=True
        thread.join(timeout=30)


if __name__=="__main__":
    main()
