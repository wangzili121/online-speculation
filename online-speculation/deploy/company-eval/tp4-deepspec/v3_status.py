"""Read-only progress for the v3 Step 200 campaign, from node7."""
from collections import Counter
import json
from pathlib import Path
import subprocess

from relay import FINAL_REV, NODE8, QUICK

WORK = Path("/workspace/models/wangzili/orthrus-eval-work")
ROOT = WORK / "results/eval-step200-v3-20261228"


def read(path):
    return json.loads(path.read_text())


def progress(root):
    base = root / "night"
    if not (root / "manifest.json").is_file():
        print("node7 等待启动")
        return
    if read(root / "manifest.json")["orthrus"] != FINAL_REV:
        raise RuntimeError("Unexpected node7 revision")
    pid = (root / "night.pid").read_text().strip() if (root / "night.pid").exists() else ""
    summary = root / "summary.jsonl"
    events = [json.loads(s) for s in summary.read_text().splitlines() if s.endswith("}")] if summary.exists() else []
    last = {(e["stage"], e["group"], e["name"]): e["status"] for e in events}
    status = read(root / "progress.json") if (root / "progress.json").exists() else {"phase": "S0", "results": []}
    manifest = read(root / "manifest.json")
    print("node7", FINAL_REV[:8], "Step 200", status["phase"], "PID", pid or "—",
          "MTP3复用/补跑", len(manifest.get("reused_mtp3", [])), len(manifest.get("rerun_mtp3", [])),
          "运行中" if pid and (Path("/proc") / pid).exists() else "未见进程",
          "S0", last.get((0, "all", "S0 384/384"), "待通过"), "阶段", " ".join(f"{x['phase']}/S{x['stage']}={x['status']}" for x in status["results"]),
          "最新", events[-1]["name"] if events else "准备中")
    if not (base / "matrix.json").is_file():
        return
    plan = read(base / "matrix.json")
    for key in ("static", "fixed", "windows"):
        pairs = {}
        for x in plan[key]:
            name = x["name"]
            paths = [base / x["group"] / "done" / a / (name + ".json") for a in ("mtp3", "orthrus")]
            if all(p.is_file() for p in paths):
                m, o = map(read, paths)
                if (m["revision"] == plan["mtp3"] and o["revision"] == FINAL_REV and
                        m["training_step"] == o["training_step"] == 200 and m.get("lengths") == o.get("lengths")):
                    pairs[name] = (m, o)
        gains = {n: 100 * (o["tok_s"] / m["tok_s"] - 1) for n, (m, o) in pairs.items()}
        if key == "windows":
            print("AgentX", " | ".join(
                f"{name} {m['tok_s']:.2f}→{o['tok_s']:.2f} {gains[name]:+.2f}% "
                f"TTFT均值ms {(m.get('ttft') or {}).get('avg')}→{(o.get('ttft') or {}).get('avg')}"
                for name, (m, o) in pairs.items()) or "待配对")
            continue
        quick = [n for n in QUICK[key] if n in pairs]
        print(key, f"全量 {len(pairs)}/{len(plan[key])} 快验 {len(quick)}/{len(QUICK[key])}",
              "快验吞吐胜", sum(gains[n] > 0 for n in quick),
              f"平均 {sum(gains[n] for n in quick)/len(quick):+.2f}%" if quick else "—")
        if key == "static":
            for i in range(0, len(QUICK[key]), 7):
                print(" ".join(f"{n}={gains[n]:+.1f}%" if n in gains else n+"=—"
                               for n in QUICK[key][i:i+7]))
        else:
            checks = {n[8:]: s for (stage, _, n), s in last.items() if stage == 4 and n.startswith("compare/")}
            repaired = root / "s4-repair/summary.json"
            if repaired.is_file():
                fixes = read(repaired)["comparisons"]
                checks.update(fixes)
            print("S4 补比较" if repaired.is_file() else "S4 快验", " ".join(f"{n}={checks.get(n, '待比较')}" for n in QUICK[key]),
                  "全量", dict(Counter(checks.values())))


REMOTE = """import json,sys
from pathlib import Path
k=Path('/workspace/models/wangzili/orthrus-eval-work/article50-node8-RJyVM3')/('tools-clean-v2-'+sys.argv[1]+'-step200')
p=k/'latest-replay-v2.txt'
if not p.is_file():
    print('node8 待启动或等待锁')
else:
    r=Path(p.read_text().strip())
    print('node8 Step 200',r.name,'已汇总' if (r/'summary.json').exists() else '未汇总')
    for job in ('C1','C4','C8','C16','C32'):
        p=r/job/'pair.json'
        if not p.exists():
            print(job,'进行中' if p.parent.exists() else '待跑')
            continue
        d=json.loads(p.read_text())
        a=d['arms']
        print(job,d['status'],*(round(a.get(k,{}).get('tok_s',0),2) for k in ('mtp3','orthrus')),
              '提速',round(d['gain_pct'],2) if 'gain_pct' in d else '—',
              '等长',a.get('orthrus',{}).get('exact_len_match','—'),'/220',
              '偏差%',round(100*d['token_delta_pct'],2) if 'token_delta_pct' in d else '—')
"""


if __name__ == "__main__":
    progress(ROOT)
    subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", NODE8,
                    "python3", "-B", "-", FINAL_REV], input=REMOTE, text=True, check=True)
