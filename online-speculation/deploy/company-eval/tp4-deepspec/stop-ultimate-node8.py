"""Stop only the result-directory-scoped node8 ultimate benchmark process/container tree."""
import argparse
import fcntl
from importlib import import_module
import os
from pathlib import Path
import socket
import subprocess
import time

stop = import_module('stop-plan')
SCRIPTS = {'run-ultimate.sh','run-ultimate-dual.sh','run-core.sh','run.sh','setup.sh','prepare-head.sh'}


def processes(root):
    targets={}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            state, _, started = stop.process_info(proc)
            if state=='Z': continue
            args=[Path(os.fsdecode(x)).name for x in (proc/'cmdline').read_bytes().split(b'\0') if x]
            env=dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
            if not env.get(b'RUN_DIR') or not stop.within(Path(os.fsdecode(env[b'RUN_DIR'])).resolve(),root): continue
            if args and ((args[0] in ('bash','sh') and len(args)>1 and args[1] in SCRIPTS) or args[0]=='flock'):
                targets[int(proc.name)]=started
        except (OSError, ValueError, IndexError):
            continue
    return targets


def locks_released(root):
    for directory in (root,root/'0123',root/'4567'):
        for name in ('.ultimate.lock','.dual-ultimate.lock'):
            path=directory/name
            if path.is_file():
                with path.open('rb') as handle:
                    try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError: return False
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();root=a.root.resolve()
    if socket.gethostname().split('.')[0]!='node8' or not root.is_dir() or not root.name.startswith('tp4-ultimate-'):
        p.error('Expected an existing node8 ultimate result directory')
    deadline=time.monotonic()+150
    while True:
        stop.stop_processes(processes(root))
        ids=stop.containers(root)
        if ids:
            subprocess.run(['docker','stop','--time','20',*ids],check=False,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        if not processes(root) and not stop.containers(root) and locks_released(root):
            with (root/'status.tsv').open('a') as handle: handle.write('campaign\tSTOPPED_BY_USER\n')
            print(f'Old node8 evaluation stopped: {root}');return
        if time.monotonic()>=deadline: p.error('Old campaign still holds resources; replacement not started')
        time.sleep(1)


if __name__=='__main__': main()
