"""Freeze the exact previously used node7 prompt fixtures for a new host."""
import argparse
import json
from pathlib import Path
from prepare import digest,write_json

NAMES = {
    'deepspec': ('alpaca','livecodebench','mt-bench','arena-hard-v2','aime25','gsm8k','math500','humaneval','mbpp'),
    'speed': ('throughput_100k-high_entropy','throughput_32k-high_entropy','throughput_100k-low_entropy','throughput_32k-low_entropy'),
    'longswe': ('longswe-128k','longswe-64k','longswe-32k'),
}


def validate(suite,path):
    f=json.loads(path.read_bytes())
    expected_context, expected_out = (4096,2048) if suite=='deepspec' else (262144,4096 if suite=='longswe' else 2048)
    if (f['context'],f['max_tokens']) != (expected_context,expected_out):
        raise ValueError(f'{suite}: context or output cap differs')
    for name in NAMES[suite]:
        rows=f['rows'][name]
        count=(30 if name=='aime25' else 64) if suite=='deepspec' else 32
        if len(rows)!=count or len({r['id'] for r in rows})!=count or any(not r['tokens'] for r in rows):
            raise ValueError(f'{suite}/{name}: expected {count} distinct frozen prompts')
    return f['model_files']


def bundle(work,out):
    prior=Path((work/'results/latest-pr28-new-head.txt').read_text().strip())
    remaining=Path((work/'results/latest-pr28-remaining.txt').read_text().strip())
    sources={
        'deepspec':prior/'deepspec/weak-low/deepspec-full/c1-4-8/fixture.json',
        'speed':prior/'speed/high-32k-c4-8/speed-full-w16/c4-8/fixture.json',
        'longswe':remaining/'longswe/full64-c4-8/longswe-full-w16/c4-8/fixture.json',
    }
    out.mkdir(parents=True,exist_ok=True)
    manifest={}
    model=None
    for suite,path in sources.items():
        current=validate(suite,path)
        if model is not None and current!=model:
            raise ValueError('Fixture model identifiers differ')
        model=current
        dest=out/f'{suite}.json'
        raw=path.read_bytes()
        if dest.exists() and dest.read_bytes()!=raw:
            raise ValueError(f'Existing fixture differs: {dest}')
        if not dest.exists():
            pending=dest.with_suffix('.tmp');pending.write_bytes(raw);pending.replace(dest)
        manifest[suite]=dict(sha256=digest(raw),source=str(path),datasets=list(NAMES[suite]))
    write_json(out/'manifest.json',manifest)
    for suite in sources: print(suite,manifest[suite]['sha256'])


def seal(root):
    manifest={}
    model=None
    for suite,names in NAMES.items():
        path=root/f'{suite}.json'
        current=validate(suite,path)
        if model is not None and model!=current:
            raise ValueError('Fixture model identifiers differ')
        model=current
        manifest[suite]=dict(sha256=digest(path.read_bytes()),source='transported node7 frozen fixture',datasets=list(names))
    target=root/'manifest.json'
    if not target.exists():
        write_json(target,manifest)
    verify(root)


def verify(root):
    manifest=json.loads((root/'manifest.json').read_bytes())
    for suite in NAMES:
        path=root/f'{suite}.json'
        validate(suite,path)
        if digest(path.read_bytes())!=manifest[suite]['sha256']:
            raise ValueError(f'{suite}: transported fixture digest differs')
    print('All three frozen fixture SHA256 values verified')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--work',type=Path);p.add_argument('--verify',action='store_true');p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.verify: verify(a.out)
    elif a.seal: seal(a.out)
    else: bundle(a.work,a.out)
