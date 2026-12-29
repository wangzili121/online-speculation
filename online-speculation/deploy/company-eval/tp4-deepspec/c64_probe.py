"""Diskless preflight. Read existing files and tokenize in a networkless CPU container."""
import hashlib
import subprocess
import sys
from pathlib import Path

W = Path("/workspace/models/wangzili/orthrus-eval-work")
R = W / "results/eval-step200-v3-20261228"
E = Path((R / "night-path.txt").read_text().strip())
A = W / "tp4-deepspec/aiperf"
IMAGE = "sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1"


def code(name):
    addr = ("https://raw.githubusercontent.com/wangzili121/online-speculation/" + sys.argv[1]
            + "/online-speculation/deploy/company-eval/tp4-deepspec/" + name)
    content = subprocess.check_output(["curl", "-fsSL", "--max-time", "40", addr])
    if hashlib.sha256(content).hexdigest() != DIGESTS[name]:
        raise ValueError("checksum " + name)
    return content.decode()


def probe():
    sys.path.insert(0, str(E))
    text = code("c64_data.py")
    mod = {"__name__": "preflight"}
    exec(text, mod)
    table = code("long-sources.tsv")
    mod["sources"] = lambda: table
    mod["inventory"]()
    print("占用锁", sum("orthrus-eval-work" in ln for ln in
          subprocess.check_output(["lslocks", "-n", "-o", "PATH"], text=True).splitlines()))
    root = W / (sys.argv[2] if len(sys.argv)>2 else "data")
    client = Path((A / "client-pr28").read_text().strip())
    cmd = ["docker", "run", "--rm", "-i", "--pull=never", "--network=none",
           "-e", "HF_HUB_OFFLINE=1", "-e", "HF_DATASETS_OFFLINE=1", "-e", "HOME=/tmp",
           "-e", "TORCH_DEVICE_BACKEND_AUTOLOAD=0", "-e", "PYTHONPATH="+str(E)]
    for path in (E, A, R, W.parent / "Qwen3.8-27B", root):
        if path.is_dir():
            cmd.extend(["-v", f"{path}:{path}:ro"])
    cmd.extend(["--entrypoint", str(client / "bin/python"), IMAGE, "-B", "-"])
    for name, extra in (("agentx", "agentx()"), ("scan", "scan(Path("+repr(str(root))+"))")):
        payload = "namespace={'__name__':'probe'}\nexec("+repr(text)+",namespace)\n"
        payload += "namespace['sources']=lambda: "+repr(table)+"\n"
        if name == "scan":
            payload = ("import types, sys\nlf=types.ModuleType('long_fixture')\n"
                       + "exec("+repr(code("long_fixture.py"))+",lf.__dict__)\n"
                       + "sys.modules['long_fixture']=lf\n" + payload)
        child = subprocess.run(cmd, input=payload + "exec("+repr(extra)+",namespace)", text=True, stderr=subprocess.PIPE)
        if child.returncode:
            print(name, "核查失败", child.stderr.splitlines()[-1][:160] if child.stderr else child.returncode)
        if name == "agentx" and child.returncode:
            print("AgentX 暂停启动")


DIGESTS = {'c64_data.py': '1f27dcd4af7e94274e3a85828b07a14b252851ecff5b546101c1b331d4c6bdae', 'long_fixture.py': '0bf21e8c24c484f7363e68078da506339ac69076a40b03f450856b9e910268b1', 'long-sources.tsv': '125f9344f7b70e2fcb37017dba4710dfd23cafcef3cceab1dd2316e8ec2f1528'}
if __name__ == "__main__":
    probe()
