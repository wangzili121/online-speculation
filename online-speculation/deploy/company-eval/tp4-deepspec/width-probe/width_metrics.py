"""Pure Python paired prefix acceptance and confidence statistics."""
import json
import math
from pathlib import Path
from statistics import mean


WIDTHS = (16, 8, 4)
DATASETS = ('alpaca', 'throughput_32k-high_entropy', 'livecodebench')


def accepted(candidates, truth):
    count = 0
    for left, right in zip(candidates, truth):
        if left != right:
            break
        count += 1
    return count


def score_anchor(record, prompt_length, output):
    offset = record['position'] - prompt_length
    if offset == len(output):
        return None  # Some native samplers omit the final EOS from returned IDs.
    if not 0 <= offset < len(output) or output[offset] != record['anchor']:
        raise ValueError('Teacher and draft anchor are not aligned')
    truth = output[offset + 1:offset + 16]
    if len(truth) != 15:
        return None  # Natural EOS or generation cap before the entire paired target window.
    candidates = record['candidates']
    if any(len(candidates[str(width)]) != width - 1 for width in WIDTHS):
        raise ValueError('Incomplete draft candidate block')
    p = record['confidence']
    if len(p) != 15 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p):
        raise ValueError('Invalid top-1 probability')
    a16, a8, a4 = (accepted(candidates[str(width)], truth) for width in WIDTHS)
    expected, survival = 0.0, 1.0
    for value in p:
        survival *= value
        expected += survival
    return dict(offset=offset, a16=a16, a16w8=min(a16, 7), a16w4=min(a16, 3),
                a8=a8, a8w4=min(a8, 3), a4=a4, expected=expected,
                truth=truth, candidates=candidates, confidence=p)


def pearson(xs, ys):
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    dx, dy = [v - mx for v in xs], [v - my for v in ys]
    denom = math.sqrt(sum(v*v for v in dx) * sum(v*v for v in dy))
    return sum(a*b for a,b in zip(dx,dy)) / denom if denom else None


def bucket(value):
    return 0 if value <= 3 else 1 if value <= 7 else 2


def summarize(records):
    groups = {}
    for dataset in (*DATASETS, 'ALL'):
        prompts = [r for r in records if dataset == 'ALL' or r['dataset'] == dataset]
        rows = [a for r in prompts for a in r['anchors']]
        if not rows:
            continue
        means = {k: mean(r[k] for r in rows) for k in ('a16','a16w8','a16w4','a8','a8w4','a4')}
        actual, predicted = [r['a16'] for r in rows], [r['expected'] for r in rows]
        labels, guesses = list(map(bucket,actual)), list(map(bucket,predicted))
        counts = [labels.count(i) for i in range(3)]
        groups[dataset] = dict(prompts=len(prompts), scored_prompts=sum(bool(r['anchors']) for r in prompts),
                               anchors=len(rows), means=means,
                               retention_k8=100*means['a8']/means['a16w8'] if means['a16w8'] else None,
                               retention_k4=100*means['a4']/means['a16w4'] if means['a16w4'] else None,
                               retention_k8_w4=100*means['a8w4']/means['a16w4'] if means['a16w4'] else None,
                               confidence=dict(pearson=pearson(predicted, actual),
                                   accuracy_pct=100*sum(a==b for a,b in zip(labels, guesses))/len(rows),
                                   majority_pct=100*max(counts)/len(rows), actual_bins=counts,
                                   predicted_bins=[guesses.count(i) for i in range(3)],
                                   expected_mean=mean(predicted)))
    return groups


def save_summary(root, records, state, seconds):
    groups = summarize(records)
    payload = dict(state=state, seconds=seconds, groups=groups)
    def fmt(x): return '—' if x is None else f'{x:.3f}'
    lines = [f'Status={state} elapsed={seconds:.0f}s prompts={len(records)}/64',
             'dataset\trequests/scored\tanchors\tK16/W16\tK16/W8\tK16/W4\tK8/W8\tK8/W4\tK4/W4\tK8 retain%\tK4 retain%']
    for name,g in groups.items():
        m=g['means']
        lines.append('\t'.join([name, f"{g['prompts']}/{g['scored_prompts']}",str(g['anchors']),
                              *(fmt(m[k]) for k in ('a16','a16w8','a16w4','a8','a8w4','a4')),
                              fmt(g['retention_k8']),fmt(g['retention_k4'])]))
    lines.append('dataset\tE[accept]\tPearson\taccuracy%\tmajority%\tactual_bins(<=3/<=7/>7)\tpredicted_bins')
    for name,g in groups.items():
        c=g['confidence']
        lines.append('\t'.join([name,*(fmt(c[k]) for k in ('expected_mean','pearson','accuracy_pct','majority_pct')),
                              '/'.join(map(str,c['actual_bins'])),'/'.join(map(str,c['predicted_bins']))]))
    for name,content in (('summary.json',json.dumps(payload,indent=2)+'\n'),('summary.tsv','\n'.join(lines)+'\n')):
        temp=root/(name+'.tmp')
        temp.write_text(content)
        temp.replace(root/name)
    return payload


def read_fixture(path, model, names):
    import hashlib
    fixture = json.loads(Path(path).read_text())
    required = ('config.json','generation_config.json','model.safetensors.index.json')
    files = (*required, 'tokenizer.json') if 'tokenizer.json' in fixture['model_files'] else required
    for file in files:
        if fixture['model_files'][file] != hashlib.sha256((model/file).read_bytes()).hexdigest():
            raise ValueError(f'Fixture target identity differs: {file}')
    result = {}
    for dataset, count in names.items():
        rows = fixture['rows'][dataset][:count]
        if len(rows) != count or len({r['id'] for r in rows}) != count:
            raise ValueError(f'Insufficient distinct frozen samples for {dataset}')
        if any(not r['tokens'] or any(type(token) is not int or token < 0 for token in r['tokens']) for r in rows):
            raise ValueError(f'Invalid token IDs in {dataset}')
        result[dataset]=rows
    return result
