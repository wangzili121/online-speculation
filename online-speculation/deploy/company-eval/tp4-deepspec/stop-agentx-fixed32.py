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


def processes(root, dual_group=False):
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
            executable = argv[0]
            script = argv[1] if len(argv)>1 else ''
            if (dual_group and directory == root.parent and executable in ('bash','sh')
                    and script == 'run-agentx-f616-dual.sh' and argv[2:3] == ['4567']):
                targets[int(proc.name)] = started
                continue
            if not within(directory, root):
                continue
            if (executable in ('bash','sh') and script == 'run-agentx-final.sh'
                    and directory == root and argv[2:3] == ['fixed']
                    and root.name.startswith('tp4-agentx-1a54268-fixed32-')):
                pass
            elif executable in ('bash','sh') and script == 'run-pr28-agentx.sh':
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
    name = '.final-agentx.lock' if root.name.startswith('tp4-agentx-1a54268-fixed32-') else '.agentx-campaign.lock'
    with (root/name).open('rb') as f:
        try: fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
    return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path)
    args=p.parse_args(); root=args.campaign.resolve()
    dual_group = root.name == '4567' and root.parent.name.startswith('tp4-agentx-f616e3e-')
    final = root.name.startswith('tp4-agentx-1a54268-fixed32-')
    if final:
        if os.uname().nodename.split('.')[0] != 'node7':
            p.error('The 1a54268 fixed-tree stop is restricted to node7')
        d = json.loads((root/'formal-c32/orthrus-run/orthrus-deployment.json').read_text())
        if (d.get('physical_cards') != [0,1,2,3] or d.get('max_active') != 32 or
                not d.get('software','').startswith('1a5426883d7820c0ebd17d40c92b8218718e0e89/')):
            p.error('Expected the 1a54268 fixed-tree campaign on physical cards 0-3')
    elif dual_group:
        deployment_path = root/'fixed/formal-c32/orthrus-run/orthrus-deployment.json'
        if not deployment_path.is_file():
            p.error('Missing deployment receipt for the old 4567 fixed-tree arm')
        deployment = json.loads(deployment_path.read_text())
        if (deployment.get('physical_cards') != [4,5,6,7] or deployment.get('max_active') != 8
                or not deployment.get('software','').startswith('f616e3e')):
            p.error('Expected only the historical f616e3e eight-slot physical 4-7 arm')
    elif not root.name.startswith('tp4-agentx-fixed32-'):
        p.error('Expected the exact fixed-tree Orthrus campaign directory')
    if not (root/('.final-agentx.lock' if final else '.agentx-campaign.lock')).is_file():
        p.error('Missing group campaign lock')
    status=root/'status.tsv'
    deadline=time.monotonic()+120
    while True:
        terminate(processes(root,dual_group))
        for identity in containers(root):
            subprocess.run(['docker','stop','--time','20',identity],check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if not processes(root,dual_group) and not containers(root) and not locked(root):
            if status.is_file():
                rows=status.read_text().splitlines()
                if rows and 'RUNNING' in rows[-1]:
                    with status.open('a') as f:
                        f.write('fixed\tSTOPPED_BY_USER\n' if final else 'FIXED32 STOPPED_BY_USER\n' if dual_group else 'orthrus\tC32\t1638400\t172800\tSTOPPED_BY_USER\n')
            print('Stopped fixed-tree campaign; partial data retained:',root)
            return
        if time.monotonic()>=deadline:
            p.error('Campaign still holds resources; do not start the replacement yet')
        time.sleep(1)


if __name__=='__main__': main()
