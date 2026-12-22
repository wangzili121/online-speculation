"""Quick fixed-anchor, natural-EOS greedy probe on the existing native vLLM TP4 runtime."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from width_metrics import DATASETS, read_fixture, save_summary, score_anchor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ('model','head','deep-fixture','speed-fixture','output'):
        p.add_argument('--'+option,type=Path,required=True)
    p.add_argument('--offsets',default='0,8')
    p.add_argument('--time-budget',type=int,default=900)
    args=p.parse_args()
    offsets=tuple(map(int,args.offsets.split(',')))
    if not offsets or offsets[0] != 0 or len(set(offsets)) != len(offsets) or min(offsets)<0:
        p.error('Specify distinct nonnegative offsets starting with 0')
    start=time.monotonic()
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    tape=root/'draft-tape.jsonl'
    if tape.exists(): raise FileExistsError('Use a new output directory')
    samples=read_fixture(args.deep_fixture,args.model,{'alpaca':32,'livecodebench':16})
    samples.update(read_fixture(args.speed_fixture,args.model,{'throughput_32k-high_entropy':16}))
    out_tokens=max(offsets)+16
    max_len=max(len(row['tokens']) for rows in samples.values() for row in rows)+out_tokens+128
    requested=[(name,idx,samples[name][idx]) for idx in range(32) for name in DATASETS if idx<len(samples[name])]
    (root/'fixture.json').write_text(json.dumps(dict(offsets=offsets,output_tokens=out_tokens,
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (args.deep_fixture,args.speed_fixture)},
        samples=samples)))
    print(f'Fixture frozen: alpaca=32 speed32k-high=16 livecodebench=16; max prompt={max_len-out_tokens-128}',flush=True)
    import torch
    import torch_npu
    import transformers
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule
    from blockspec.vllm_ascend.qwen38_weights import from_native_model
    if not vllm.__version__.startswith('0.32.0') or torch.npu.device_count()!=4:
        raise RuntimeError(f'Expected vLLM 0.32.0 and exactly four visible NPUs, got {vllm.__version__}/{torch.npu.device_count()}')
    print(f'ENV PASS torch={torch.__version__} torch_npu={torch_npu.__version__} transformers={transformers.__version__} vllm={vllm.__version__} NPU=4',flush=True)
    opts=dict(model=str(args.model),tensor_parallel_size=4,dtype='bfloat16',enforce_eager=True,
              max_num_seqs=1,max_model_len=max(4096,max_len),max_num_batched_tokens=4096,
              gpu_memory_utilization=.88,kv_cache_memory_bytes=8<<30,enable_prefix_caching=False,
              async_scheduling=False,language_model_only=True,additional_config={},
              worker_extension_cls='width_worker.WidthWorkerExtension')
    llm=LLM(**opts)
    warm=samples['alpaca'][0]['tokens']
    llm.generate([TokensPrompt(prompt_token_ids=warm)],SamplingParams(temperature=0,max_tokens=2,ignore_eos=True),use_tqdm=False)
    initial=llm.collective_rpc('width_probe_init',args=(str(args.head),str(tape),offsets))
    if sorted(r['rank'] for r in initial)!=[0,1,2,3] or not all(r['tensors'] for r in initial):
        raise RuntimeError('Draft weights not loaded successfully on all ranks')
    identity=dict(manifest=json.loads((args.head/'manifest.json').read_text()),
                  conversion=json.loads((args.head/'conversion.json').read_text()),
                  runtime=dict(torch=torch.__version__,torch_npu=torch_npu.__version__,transformers=transformers.__version__,vllm=vllm.__version__),
                  initial=initial,options=opts,offsets=offsets)
    (root/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    print(f'MODEL + HEAD PASS; loaded {initial[0]["tensors"]} draft tensors per rank',flush=True)
    llm.collective_rpc('width_probe_enable',args=(True,))
    records=[]
    state='RUNNING'
    for dataset,index,row in requested:
        if len(records)>=3 and args.time_budget>0 and time.monotonic()-start>=args.time_budget:
            state='PARTIAL_TIME_BUDGET'; break
        before=tape.stat().st_size if tape.exists() else 0
        tick=time.monotonic()
        output=list(llm.generate([TokensPrompt(prompt_token_ids=row['tokens'])],
                    SamplingParams(temperature=0,max_tokens=out_tokens,ignore_eos=False),use_tqdm=False)[0].outputs[0].token_ids)
        raw=[]
        if tape.exists():
            with tape.open() as stream:
                stream.seek(before)
                raw=[json.loads(line) for line in stream if line.strip()]
        if len({r['position'] for r in raw})!=len(raw):
            raise ValueError('Duplicate anchors were returned for a sample')
        anchors=[a for record in raw if (a:=score_anchor(record,len(row['tokens']),output)) is not None]
        result=dict(dataset=dataset,id=row['id'],index=index,prompt_tokens=len(row['tokens']),
                    output=output,anchors=anchors,observed_anchors=len(raw),seconds=time.monotonic()-tick)
        records.append(result)
        with (root/'paired.jsonl').open('a') as stream: stream.write(json.dumps(result)+'\n')
        save_summary(root,records,'RUNNING',time.monotonic()-start)
        print(f'[{len(records)}/64] {dataset} {index+1} anchors={len(anchors)} seconds={result["seconds"]:.1f}',flush=True)
    if len(records)==64: state='PASS'
    final=llm.collective_rpc('width_probe_stats')
    if len({(r['anchors'],r['readonly_checks']) for r in final})!=1 or not all(r['readonly_checks']>0 for r in final):
        raise RuntimeError('Rank anchor counts/read-only checks differ')
    identity['final']=final
    (root/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    if not any(r['anchors'] for r in records): raise RuntimeError('No valid paired 15-token teacher windows')
    save_summary(root,records,state,time.monotonic()-start)
    print((root/'summary.tsv').read_text(),flush=True)


if __name__=='__main__': main()
