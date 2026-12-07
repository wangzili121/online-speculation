"""Same-worker TP2 comparison for a 16-row Orthrus draft."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic_ns

from serving.distributed import SamplingParams, ServingConfig
from serving.engine import InferenceEngine


def main():
    config = ServingConfig.from_env()
    engine = InferenceEngine(config)
    runner = engine.runner
    if os.getenv('BENCH_COMPILE_ONLY') == '1':
        programs = runner.compile_programs()
        print(f'Compiled {len(programs)} serving programs', flush=True)
        return
    path = Path(os.getenv('BENCH_OUTPUT', '/output')) / 'report.json'
    width = config.draft_width
    assert config.max_num_seqs == 1 and width == 16
    assert config.orthrus_verify_rows == 16 and config.speculative_tokens == width - 1
    modes = ['control', 'adaptive', 'sixteen_norm']
    data = Path(os.getenv('BENCH_DATA', '/datasets')) / 'deepspec-humaneval.jsonl'
    model_index = config.model_root / 'model.safetensors.index.json'
    head = config.orthrus_head / 'manifest.json'
    prompts = []
    for number, line in enumerate(data.read_text().splitlines()[:6]):
        messages = [{'role': 'user', 'content': json.loads(line)['turns'][0]}]
        ids = engine.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                   enable_thinking=False)
        ids = list(ids if isinstance(ids, list) else ids['input_ids'])
        assert len(ids) + 128 <= config.max_model_len
        prompts.append((number, ids))
    report = dict(complete=False, source=os.getenv('BENCH_SOURCE', 'dc892ab'), cards=os.environ['BENCH_PHYSICAL_CARDS'], tp=2, block_width=config.draft_width, candidates=config.speculative_tokens,
                  verifier_rows=config.orthrus_verify_rows,
                  context=config.max_model_len, prefill_cap=config.long_prefill_token_threshold,
                  batch_budget=config.max_num_batched_tokens, max_tokens=128, concurrency=1,
                  model_index_sha256=sha256(model_index.read_bytes()).hexdigest(),
                  head_manifest_sha256=sha256(head.read_bytes()).hexdigest(),
                  dataset_sha256=sha256(data.read_bytes()).hexdigest(),
                  input_lengths=[len(ids) for _, ids in prompts], measurements=[])

    previous = Path('/output/partial.json')
    if previous.is_file():
        saved = json.loads(previous.read_text())
        key_fields = ('source', 'cards', 'tp', 'block_width', 'context', 'batch_budget', 'prefill_cap',
                      'model_index_sha256', 'head_manifest_sha256', 'dataset_sha256')
        if all(saved[field] == report[field] for field in key_fields):
            report['measurements'] = saved['measurements']

    def save():
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(path)

    execute = runner._execute
    propose = runner._propose
    route_counts = Counter()
    replay = None
    replay_round = 0
    pattern = (7, 8, 11, 18)
    adaptive = runner._use_sixteen_rows

    def replay_proposals(requests, **kwargs):
        nonlocal replay_round
        draft = propose(requests, **kwargs)
        if replay is None:
            return draft
        ((slot, count),), ((tokens, law),) = requests, draft
        assert law is None and len(tokens) == count
        position = slot.generated_count
        keep = min(count, len(replay) - position, pattern[replay_round % len(pattern)])
        replay_round += 1
        output = replay[position:position + keep]
        if keep < count:
            if position + keep < len(replay):
                output.append((replay[position + keep] + 1) % 248320)
                output.extend(tokens[keep + 1:])
            else:
                output.extend(tokens[keep:])
        return [(output, None)]

    def observed(kind, slots, sequences, positions, *args, **kwargs):
        result = execute(kind, slots, sequences, positions, *args, **kwargs)
        if kind == 'target' and kwargs.get('snapshot_mode', 0) > 0:
            layout = runner._last_layout
            label = f'{kwargs["snapshot_mode"]}/{layout.get("qkv_mode", "host")}'
            route_counts[label] += 1
        return result

    def measure(number, ids, limit, mode, sampling=None):
        runner._fused_draft_conv_qk = mode != 'unfused_draft'
        runner._orthrus_fuse_verify_next_norm = True
        runner._orthrus_fuse_verify_gdn_gate = True
        runner._orthrus_draft_decisions_only = width == 32
        runner._orthrus_k32_fuse_draft_norm = True
        runner._orthrus_q16_fuse_gdn_gate = mode == 'sixteen_fused'
        runner._orthrus_q16_next_norm = mode == 'sixteen_norm'
        if mode in ('control', 'unfused_draft'):
            runner._use_sixteen_rows = lambda previous, offset: False
        elif mode == 'adaptive':
            runner._use_sixteen_rows = adaptive
        elif mode in ('sixteen', 'sixteen_norm', 'sixteen_fused'):
            runner._use_sixteen_rows = lambda previous, offset: True
        route_counts.clear()
        initial = runner.spec_stats.copy()
        started = monotonic_ns()
        request = engine.submit_tokens(ids, limit, sampling=sampling)
        while True:
            event, message = request.events.get(timeout=240)
            if event in ('done', 'error', 'cancelled'):
                break
        if event != 'done':
            raise RuntimeError((event, message)) from engine.scheduler.error
        elapsed = monotonic_ns() - started
        stats = {key: value-initial[key] for key, value in runner.spec_stats.items()}
        assert request.generated
        if sampling is None and len(request.generated) > 4:
            assert route_counts and (mode not in ('control', 'unfused_draft') or all(k[0] != '3' for k in route_counts)), route_counts
        return dict(prompt=number, mode=mode, ns=elapsed, output=list(request.generated),
                    stats=stats, routes=dict(route_counts), request_metrics=request.metrics(),
                    rng_sha256=(sha256(request.generator.get_state().numpy().tobytes()).hexdigest()
                                if sampling is not None else None))

    def matched(item, measured_modes=None):
        nonlocal replay_round
        measured_modes = modes if measured_modes is None else measured_modes
        shift = item[0] % len(measured_modes)
        order = measured_modes[shift:] + measured_modes[:shift]
        collected = []
        for mode in order:
            replay_round = 0
            collected.append(measure(*item, 128, mode))
        first = collected[0]
        for result in collected[1:]:
            assert result['output'] == first['output'], item[0]
            assert all(result['stats'][key] == first['stats'][key] for key in
                       ('proposed', 'accepted', 'rounds', 'rejected_rounds')), item[0]
        return collected

    def aggregate(measurements, measured_modes=None):
        result = {}
        for mode in modes if measured_modes is None else measured_modes:
            rows = [item for item in measurements if item['mode'] == mode]
            totals = Counter()
            for row in rows:
                totals.update(row['stats'])
            tokens = sum(len(row['output']) for row in rows)
            result[mode] = dict(tokens=tokens, tok_s=tokens*1e9/sum(row['ns'] for row in rows),
                accepted_per_round=totals['accepted']/totals['rounds'],
                draft_ms_per_round=totals['draft_ns']/totals['rounds']/1e6,
                verify_ms_per_round=totals['verify_ns']/totals['rounds']/1e6,
                calls=totals['verify_calls'], rounds=totals['rounds'],
                verify_calls_per_round=totals['verify_calls']/totals['rounds'],
                mean_proposals=totals['proposed']/totals['rounds'])
        return result

    save()
    engine.start()
    try:
        runner._execute = observed
        runner._propose = replay_proposals
        for mode in [*modes, 'unfused_draft', 'sixteen_fused']:
            print('Warmup:', mode, flush=True)
            measure(*prompts[0], 32, mode)
        done = {row['prompt'] for row in report['measurements']}
        if os.getenv('BENCH_REPLAY') == '1':
            for item in prompts[:3]:
                if item[0] not in done:
                    report['measurements'].extend(matched(item))
                    done.add(item[0])
                    save()
            for name, pattern in (
                ('near_replay', (3, 4, 5, 7)),
                ('higher_replay', (8, 10, 12, 15)),
            ):
                report[name] = []
                replay_modes = [*modes, 'unfused_draft', 'sixteen_fused']
                for item in prompts[:3]:
                    request_oracle = next(row['output'] for row in report['measurements']
                                          if row['prompt'] == item[0])
                    replay = request_oracle
                    collected = matched(item, replay_modes)
                    assert all(row['output'] == request_oracle for row in collected), item[0]
                    report[name].extend(collected)
                    save()
                    print('Exact', name, 'prompt', item[0], flush=True)
                report[f'{name}_summary'] = aggregate(report[name], replay_modes)
                save()
        replay = None
        for item in prompts:
            if item[0] not in done:
                collected = matched(item)
                report['measurements'].extend(collected)
                save()
                print('Exact prompt', item[0], 'generated', len(collected[0]['output']), flush=True)
        report['real_summary'] = aggregate(report['measurements'])
        replay = None
        report['sampling'] = []
        for number, ids in prompts[:2]:
            sampling = SamplingParams(temperature=1.0, top_k=8, seed=673 + number)
            control, direct = [measure(number, ids, 32, mode, sampling) for mode in ('control', 'adaptive')]
            assert control['output'] == direct['output']
            assert control['rng_sha256'] == direct['rng_sha256']
            assert all(control['stats'][key] == direct['stats'][key] for key in
                       ('proposed', 'accepted', 'rounds', 'rejected_rounds'))
            report['sampling'].extend((control, direct))
        report['complete'] = True
        save()
        print(report['real_summary'], report.get('replay_summary'), flush=True)
    finally:
        engine.stop()


if __name__ == '__main__':
    main()
