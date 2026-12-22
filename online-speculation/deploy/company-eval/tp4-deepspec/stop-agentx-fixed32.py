"""Stop one fixed32 Orthrus campaign by verified result path; preserve all artifacts."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def within(path, root):
    return path == root or root in path.parents


def process_info(path):
    fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
    return fields[0], fields[19]


def processes(root):
    targets = {}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            state, started = process_info(proc)
            if state == 'Z':
                continue
            argv = [Path(os.fsdecode(x)).name for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            env = dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
            if not argv or not env.get(b'RUN_DIR'):
                continue
            directory = Path(os.fsdecode(env[b'RUN_DIR'])).resolve()
            if not within(directory, root):
                continue
            executable = argv[0]
            script = argv[1] if len(argv)>1 else ''
            if executable in ('bash','sh') and script == 'run-pr28-agentx.sh':
                if directory != root or env.get(b'AGENTX_CAMPAIGN') != b'fixed32-orthrus-only':
                    continue
            elif executable in ('bash','sh') and script in ('run-agentx.sh','run.sh','setup-aiperf.sh','setup.sh','prepare-head.sh'):
                pass
            elif executable == 'flock' or (executable.startswith('python') and script == 'agentx_capture.py'):
                pass
            else:
                continue
            targets[int(proc.name)] = started
        except (OSError, ValueError, IndexError):
            continue
    return targets


def terminate(targets):
    for pid, started in targets.items():
        try:
            if process_info(Path('/proc')/str(pid))[1] == started:
                os.kill(pid,signal.SIGTERM)
        except (FileNotFoundError,ProcessLookupError):
            pass


def containers(root):
    ids = subprocess.check_output(['docker','ps','-q'],text=True).split()
    if not ids:
        return []
    result = subprocess.run(['docker','inspect',*ids],capture_output=True,text=True)
    selected = []
    inspected=set()
    for item in json.loads(result.stdout or '[]'):
        identity=item['Id']; inspected.add(identity[:12])
        label=(item.get('Config',{}).get('Labels') or {}).get('qwen38.deepspec.run')
        if label and within(Path(label).resolve(),root):
            selected.append((1,identity)); continue
        # AIPerf client is unlabelled but mounts its own results directory.
        if any(Path(str(a)).name=='blueprint-agentx.py' for a in item.get('Args',[])) and any(
                m.get('Type')=='bind' and within(Path(m['Source']).resolve(),root) for m in item.get('Mounts',[])):
            selected.append((0,identity))
    if result.returncode:
        live=set(subprocess.check_output(['docker','ps','-q'],text=True).split())
        if (set(ids)&live)-inspected:
            raise RuntimeError('Could not inspect all live containers')
    return [identity for _,identity in sorted(selected)]


def locked(root):
    with (root/'.agentx-campaign.lock').open('rb') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path)
    args=p.parse_args(); root=args.campaign.resolve()
    if not root.name.startswith('tp4-agentx-fixed32-') or not (root/'.agentx-campaign.lock').is_file():
        p.error('Expected the exact fixed-tree Orthrus campaign directory')
    status=root/'status.tsv'
    deadline=time.monotonic()+120
    while True:
        terminate(processes(root))
        for identity in containers(root):
            subprocess.run(['docker','stop','--time','20',identity],check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if not processes(root) and not containers(root) and not locked(root):
            if status.is_file():
                rows=status.read_text().splitlines()
                if rows and rows[-1].split()[-1]=='RUNNING':
                    with status.open('a') as f: f.write('orthrus\tC32\t1638400\t172800\tSTOPPED_BY_USER\n')
            print('Stopped fixed-tree campaign; partial data retained:',root)
            return
        if time.monotonic()>=deadline:
            p.error('Campaign still holds resources; do not start the replacement yet')
        time.sleep(1)


if __name__=='__main__': main()
