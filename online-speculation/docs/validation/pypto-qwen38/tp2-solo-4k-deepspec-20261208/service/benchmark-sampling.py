"""Compare fixed-head 4K serving with real DeepSpec prompts at temperature 1."""

from hashlib import sha256
import json
import os
from pathlib import Path
import random
import socket
from threading import Thread
from time import monotonic_ns, sleep
from types import MethodType
from urllib.request import Request, urlopen

import uvicorn

from serving import api
from serving.distributed import ServingConfig, probabilities
from serving.orthrus import runner as runner_mod, verification as verify
from serving.engine import InferenceEngine
from serving.runtime import TensorParallelRunner

from width_sources import DraftArms, WIDTHS, local_prompts


def fetch(base, path):
    with urlopen(base + path, timeout=30) as response:
        return json.load(response)


def stream(base, prompt, cap, *, temperature=0, seed=980406, ignore_eos=False):
    payload = dict(prompt=prompt, max_tokens=cap, temperature=temperature, seed=seed,
                   ignore_eos=ignore_eos, stream=True, stream_options={"include_usage": True})
    req = Request(base + "/v1/completions", data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    start = monotonic_ns()
    tokens, times, usage, finish, done = [], [], None, None, False
    with urlopen(req, timeout=180) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            event = line[6:].strip()
            if event == b"[DONE]":
                done = True
                break
            packet = json.loads(event)
            if "error" in packet:
                raise RuntimeError(packet["error"])
            usage = packet.get("usage", usage)
            for choice in packet.get("choices", ()):
                finish = choice.get("finish_reason") or finish
                ids = choice.get("token_ids") or []
                if ids:
                    times.append(monotonic_ns() - start)
                    tokens.extend(ids)
    ns = monotonic_ns() - start
    if not (done and usage and tokens and usage["completion_tokens"] == len(tokens)
            and usage["prompt_tokens"] == len(prompt) and 0 < len(tokens) <= cap
            and (len(tokens) == cap if ignore_eos else finish in ("stop", "length"))):
        raise RuntimeError((done, usage, finish, len(tokens), cap))
    return dict(tokens=tokens, elapsed_ns=ns, usage=usage, finish_reason=finish,
                ttft_ms=times[0]/1e6, tpot_ms=(times[-1]-times[0])/max(1,len(tokens)-1)/1e6)


def main():
    config = ServingConfig.from_env()
    assert config.max_num_seqs == 1 and config.max_model_len == 4096 and config.draft_width == 32
    engine = InferenceEngine(config)
    arms = DraftArms(config, engine)
    if os.getenv("BENCH_COMPILE_ONLY") == "1":
        print(f"Compiled {len(arms.compile())} serving programs", flush=True)
        return
    api.InferenceEngine = lambda _: engine
    runner = engine.runner
    fast_probabilities = verify.proposal_probabilities

    def original_probabilities(logits, params):
        if params.temperature == 1 and params.top_p == 1 and params.top_k is None:
            return probabilities(logits, params)
        return fast_probabilities(logits, params)
    orth_step = runner._run_batch
    ar_step = MethodType(TensorParallelRunner._run_batch, runner)
    by_dataset = local_prompts(engine, Path(os.environ["BENCH_DATA"]), 3)
    prefix = [token for group in by_dataset.values() for p in group for token in p] * 8
    fixed = [(f"context-{n}", prefix[:n-len(suffix)] + suffix)
             for i,n in enumerate((1020, 1970, 2049, 3500, 4030))
             for suffix in (by_dataset["gsm8k"][i % 3],)]
    natural = [(name, group[0]) for name,group in by_dataset.items()]
    assert len(prefix) >= 4030 and all(len(p) + 64 <= 4096 for _,p in fixed)
    assert all(len(p) + 2048 <= 4096 for _,p in natural)
    order = random.Random(980406)
    report = dict(complete=False, source=os.environ["BENCH_SOURCE"], cards=os.environ["BENCH_PHYSICAL_CARDS"],
                  context=4096, tp=2, budget=config.max_num_batched_tokens,
                  prefill_chunk=config.long_prefill_token_threshold, prefix_cache=False,
                  sampling=dict(temperature=1.0, top_p=1.0, top_k=None, seed=980406, max_new_tokens=2048),
                  inputs=dict((name,len(p)) for name,p in [*fixed,*natural]), rows=[], errors=[], mismatches=[],
                  weights=sha256((config.model_root/"model.safetensors.index.json").read_bytes()).hexdigest(),
                  head=sha256((config.orthrus_head/"manifest.json").read_bytes()).hexdigest(),
                  prompts=sha256(json.dumps([fixed,natural],separators=(",",":")).encode()).hexdigest())
    dest = Path(os.environ["BENCH_OUTPUT"]) / "report.json"
    def save():
        tmp=dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, separators=(",",":"))+"\n")
        tmp.replace(dest)

    plain = socket.socket()
    plain.bind(("127.0.0.1", 0))
    plain.listen(128)
    base = f"http://127.0.0.1:{plain.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(api.app, log_level="warning", access_log=False))
    thread = Thread(target=server.run, kwargs={"sockets":[plain]})

    def settle():
        until = monotonic_ns() + 15_000_000_000
        while monotonic_ns() < until:
            metrics = fetch(base, "/metrics")
            if not runner.requests and metrics["scheduler"]["active"] == metrics["scheduler"]["queued"] == 0:
                return metrics["model_execution"]["speculative"]
            sleep(.015)
        raise RuntimeError("Request did not retire")

    def measure(name, prompt, width, changed, cap, temperature, *, fixed_output=False, seed=980406, fast_sampler=False):
        before = settle()
        selected = fast_probabilities if fast_sampler else original_probabilities
        verify.proposal_probabilities = runner_mod.proposal_probabilities = selected
        committed = 0
        measured_rounds = 0
        if width:
            arms.select(width, changed)
        else:
            arms.select(8, False)
            engine.scheduler.speculative_tokens = 0

        def track(slots, publish_outputs=None, **kwargs):
            nonlocal committed, measured_rounds
            start = runner.spec_stats["rounds"]
            step = orth_step if width else ar_step
            result = step(slots, publish_outputs, **kwargs)
            rounds = runner.spec_stats["rounds"] - start
            if rounds:
                committed += sum(map(len,result))
                measured_rounds += rounds
            return result

        runner._run_batch = track
        try:
            row = stream(base, prompt, cap, temperature=temperature, seed=seed, ignore_eos=fixed_output)
        except Exception as error:
            report["errors"].append(dict(name=name,width=width,changed=changed,error=str(error)))
            save()
            raise
        after = settle()
        stats = {k: after[k]-before[k] for k in
                 ("rounds","accepted","proposed","verify_calls","draft_ns","verify_ns","restore_ns","rejected_rounds")}
        assert stats["rounds"] == measured_rounds
        row.update(name=name, width=width, optimized=changed, temperature=temperature, cap=cap,
                   seed=seed, fast_sampler=fast_sampler, stats=stats, committed_in_spec_rounds=committed)
        return row

    save()
    Path(os.environ["ORTHRUS_DEVICE_ADMISSION"]).touch()
    thread.start()
    try:
        deadline = monotonic_ns()+1_200_000_000_000
        while not server.started and thread.is_alive() and monotonic_ns()<deadline:
            sleep(.1)
        assert server.started
        fetch(base,"/health")
        warm = by_dataset["gsm8k"][0]
        for width,flag in [(0,False), *((w,f) for w in WIDTHS for f in (False,True))]:
            measure("warmup",warm,width,flag,16,0)
        measure("warmup",warm,8,True,16,1)
        print("4K SSE variants ready",flush=True)
        for name,prompt in fixed:
            arms_to_run=[(0,False),*((w,f) for w in WIDTHS for f in (False,True))]
            order.shuffle(arms_to_run)
            rows=[measure(name,prompt,w,f,64,0,fixed_output=True) for w,f in arms_to_run]
            if any(x["tokens"]!=rows[0]["tokens"] for x in rows[1:]):
                report["mismatches"].append(dict(name=name,kind="greedy_AR"))
            for width in WIDTHS:
                old,new=[r for r in rows if r["width"]==width]
                if any(old["stats"][k]!=new["stats"][k] for k in ("rounds","accepted","proposed","verify_calls")):
                    report["mismatches"].append(dict(name=name,width=width,kind="greedy_counts"))
            report["rows"].extend(rows)
            save()
            print(name,"matched",flush=True)
        for index,(name,prompt) in enumerate(natural):
            variants=[(0,False),(8,False),(8,True),(16,False),(16,True)]
            order.shuffle(variants)
            rows=[]
            for width,flag in variants:
                with_run=measure(name,prompt,width,flag,2048,1,seed=980406+index)
                rows.append(with_run)
                report["rows"].append(with_run)
                save()
                print(name,width,flag,len(with_run["tokens"]),with_run["finish_reason"],flush=True)
            for width in (8,16):
                old,new=[r for r in rows if r["width"]==width]
                if old["tokens"]!=new["tokens"] or old["committed_in_spec_rounds"]!=new["committed_in_spec_rounds"] or any(
                        old["stats"][key]!=new["stats"][key] for key in ("rounds","accepted","verify_calls","proposed")):
                    report["mismatches"].append(dict(name=name,width=width,kind="sampled_variant"))
            save()
        sample_pair = [measure("sampling-host-ab", natural[0][1], 8, True, 2048, 1,
                               fast_sampler=opt) for opt in (False, True)]
        if any(sample_pair[0][k] != sample_pair[1][k] for k in ("tokens", "committed_in_spec_rounds")):
            report["mismatches"].append(dict(name="sampling-host-ab",kind="fast_sampler"))
        report["rows"].extend(sample_pair)
        report["complete"]=True
        save()
    finally:
        server.should_exit=True
        thread.join(timeout=30)


if __name__ == "__main__":
    main()
