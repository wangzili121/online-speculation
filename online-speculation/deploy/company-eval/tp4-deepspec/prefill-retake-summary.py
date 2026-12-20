"""Merge the exact four Wave7 long-context retakes, with immutable baseline checks."""
import argparse
import csv
import html
import json
import math
from pathlib import Path
from statistics import mean

OLD = "b12c3e7076c3a3c99ee6a46332cc6e015e344722"
NEW = "63493da436dfa375ec69951931850ff28f8f2221"
MTP = "6b92820d710279e443614bd197ee8af150765760"
SUITES = ("deepspec", "longswe", "speed")
GROUPS = {
    ("longswe", "full-c8-4"): ("longswe-32k", "longswe-64k"),
    ("longswe", "mean128-c8-4"): ("longswe-128k",),
    ("speed", "mean100-c8-4"): ("throughput_100k-low_entropy", "throughput_100k-high_entropy"),
    ("speed", "full-c8-4"): ("throughput_32k-low_entropy", "throughput_32k-high_entropy"),
}
KEYS = {(suite, mode, dataset, str(c)) for (suite, mode), datasets in GROUPS.items()
        for dataset in datasets for c in (4, 8)}
SKIP = ("longswe", "mean128-c8-4", "longswe-128k", "8")
VALID = KEYS - {SKIP}


def load(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stage(root, key):
    suite, mode = key[:2]
    return root / suite / mode / f"{suite}-full-w16" / "c8-4"


def read_rows(root, suites):
    rows = {}
    for suite in suites:
        with (root/f"{suite}-summary.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                key = (suite, row["mode"], row["dataset"], row["C"])
                require(key not in rows, f"Duplicate cell {key}")
                rows[key] = dict(suite=suite, **row)
    return rows


def cell_path(root, key, arm):
    return stage(root, key) / arm / key[2] / f"c{key[3]}.json"


def check_source(root):
    rows = read_rows(root, SUITES)
    require(sum(r["status"] == "PASS" for r in rows.values()) == 64 and len(rows) == 66,
            "Expected complete 64-cell Wave7 source with two recorded skips")
    for key in KEYS:
        folder = stage(root, key)
        require((folder/".wave7-complete").read_text().strip() == OLD, f"Invalid old stage {folder}")
        if key == SKIP:
            require(rows[key]["status"].startswith("SKIPPED_KV"), f"Unexpected skip {key}")
            continue
        require(rows[key]["status"] == "PASS", f"Invalid old cell {key}")
        for arm, rev in (("mtp3", MTP), ("orthrus", OLD)):
            p = load(cell_path(root, key, arm))["provenance"]
            require(p["launch"].startswith(rev+"/") and p["cards"] == "0,1,2,3"
                    and p["output_policy"] == "natural", f"Unexpected source {key} {arm}")
    print("Verified source: 64 valid, 13 retake cells, 128K C8 skipped", flush=True)
    return rows


def number(row, key):
    try:
        return float(row[key])
    except (ValueError, TypeError):
        return None


def percent(new, old):
    return (new/old-1)*100


def write_tsv(path, rows):
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def merge(old_root, new_root):
    old = check_source(old_root)
    new = read_rows(new_root, ("longswe", "speed"))
    require(set(new) == KEYS, "New report must contain exactly the 14 planned retake cells")
    require(new[SKIP]["status"].startswith("SKIPPED_KV"), "128K C8 must remain skipped")
    comparison = []
    merged = []
    for key, previous in old.items():
        row = dict(previous)
        if key in VALID:
            current = new[key]
            require(current["status"] == "PASS", f"New cell did not pass: {key}")
            old_stage, new_stage = stage(old_root, key), stage(new_root, key)
            for name in ("fixture.json", "core-profile.json", "head-conversion.json", "cpuset.txt", "kv-effective.json"):
                require((old_stage/name).read_bytes() == (new_stage/name).read_bytes(), f"{key} changed {name}")
            require(cell_path(old_root, key, "mtp3").read_bytes() == cell_path(new_root, key, "mtp3").read_bytes(),
                    f"MTP3 baseline differs: {key}")
            a = load(cell_path(old_root, key, "orthrus"))["provenance"]
            b = load(cell_path(new_root, key, "orthrus"))["provenance"]
            require(b["launch"] == NEW+a["launch"][len(OLD):] and
                    {k:v for k,v in a.items() if k != "launch"} == {k:v for k,v in b.items() if k != "launch"},
                    f"Orthrus deployment differs beyond serving commit: {key}")
            require((new_stage/".prefill-retake-complete").read_text().strip() == NEW,
                    f"Missing completion marker {key}")
            old_rate, new_rate = (number(r,"orth_tok/s") for r in (previous,current))
            old_ttft, new_ttft = (number(r,"orth_TTFT_ms") for r in (previous,current))
            old_tpot, new_tpot = (number(r,"orth_TPOT_ms") for r in (previous,current))
            comparison.append(dict(suite=key[0], dataset=key[2], C=key[3], mtp3_tok_s=current["native_mtp3_tok/s"],
                old_tok_s=f"{old_rate:.2f}",new_tok_s=f"{new_rate:.2f}",throughput_change_pct=f"{percent(new_rate,old_rate):+.2f}",
                old_ttft_ms=f"{old_ttft:.2f}",new_ttft_ms=f"{new_ttft:.2f}",ttft_reduction_pct=f"{-percent(new_ttft,old_ttft):+.2f}",
                old_tpot_ms=f"{old_tpot:.2f}",new_tpot_ms=f"{new_tpot:.2f}",tpot_reduction_pct=f"{-percent(new_tpot,old_tpot):+.2f}",
                old_vs_mtp3_pct=previous["orth_vs_native_pct"],new_vs_mtp3_pct=current["orth_vs_native_pct"],
                old_accept=previous["orth_accept"],new_accept=current["orth_accept"],status=current["status"]))
            row.update(current)
            # Preserve validated historical vLLM identity, if one exists.
            for field in ("vllm_mtp3_tok/s", "vllm_source"):
                row[field] = previous[field]
            historical = number(previous, "vllm_mtp3_tok/s")
            row["orth_vs_vllm_pct"] = f"{percent(new_rate,historical):.2f}" if historical else "—"
            root, revision = new_root, NEW
        else:
            root, revision = old_root, OLD
        row.update(orth_source_rev=revision if row["status"]=="PASS" else "—", source_root=str(root))
        merged.append(row)
    require(len(comparison) == 13 and sum(r["status"]=="PASS" for r in merged)==64, "Incomplete merged matrix")
    comparison.sort(key=lambda r:(r["suite"],r["dataset"],int(r["C"])))
    write_tsv(new_root/"prefill-before-after.tsv",comparison)
    write_tsv(new_root/"combined-summary.tsv",merged)
    lines = ["# Prefill scheduling retake — b12c3e7 → 63493da", "",
             "13 updated cells, 51 retained cells, 2 planned skips. PR27 MTP3 result files reused byte-for-byte.",
             "All throughput values include prefill and use natural EOS.", "",
             "| Dataset | C | MTP3 tok/s | Orthrus tok/s old → new | Δ throughput | TTFT ms old → new | TPOT ms old → new | vs MTP3 old → new | Accepted old → new |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in comparison:
        lines.append(f"| {r['dataset']} | {r['C']} | {r['mtp3_tok_s']} | {r['old_tok_s']} → {r['new_tok_s']} | {r['throughput_change_pct']}% | {r['old_ttft_ms']} → {r['new_ttft_ms']} | {r['old_tpot_ms']} → {r['new_tpot_ms']} | {r['old_vs_mtp3_pct']}% → {r['new_vs_mtp3_pct']}% | {r['old_accept']} → {r['new_accept']} |")
    lines += ["", "LongSWE 128K C8 remains skipped under the unchanged KV budget.",
              "Full merged data: combined-summary.tsv. The source revision is recorded per cell.",
              "", "## Combined arithmetic mean", "",
              "| Suite | C | Valid cells | vs PyPTO MTP3 | Inverse mean TPOT vs PyPTO |", "|---|---:|---:|---:|---:|"]
    for suite in SUITES:
        for c in sorted({int(r["C"]) for r in merged if r["suite"]==suite and r["status"]=="PASS"}):
            sub = [r for r in merged if r["suite"]==suite and int(r["C"])==c and r["status"]=="PASS"]
            gain = mean(number(r,"orth_vs_native_pct") for r in sub)
            decode = mean(percent(number(r,"native_TPOT_ms"),number(r,"orth_TPOT_ms")) for r in sub)
            lines.append(f"| {suite} | {c} | {len(sub)} | {gain:+.2f}% | {decode:+.2f}% |")
    (new_root/"prefill-before-after.md").write_text("\n".join(lines)+"\n")
    plot(merged, new_root/"combined-performance.svg")
    plot(merged, new_root/"combined-decode.svg", decode=True)
    print("\n".join(lines))
    print(f"Combined matrix and SVG: {new_root}")


def plot(rows, path, decode=False):
    """Dependency-free scalable charts for the complete updated matrix."""
    colors = ["#0878ad","#d99a09","#128c73","#b83376","#6954a2","#cf6321","#517d92","#806833","#465161"]
    names = {"gsm8k":"GSM8K","math500":"MATH-500","aime25":"AIME25","humaneval":"HumanEval","mbpp":"MBPP",
             "livecodebench":"LiveCodeBench","mt-bench":"MT-Bench","alpaca":"Alpaca","arena-hard-v2":"Arena-Hard-v2"}
    def label(name):
        return names.get(name,name.replace("throughput_","").replace("_entropy"," entropy").replace("longswe-","LongSWE "))
    if decode:
        rows = [dict(r, decode_gain=percent(number(r,"native_TPOT_ms"),number(r,"orth_TPOT_ms"))) if r["status"]=="PASS" else r for r in rows]
    panels = [("deepspec","orth_vs_native_pct","DeepSpec vs PyPTO MTP3"),
              ("deepspec","orth_vs_vllm_pct","DeepSpec vs vLLM MTP3"),
              ("longswe","orth_vs_native_pct","LongSWE vs PyPTO MTP3"),
              ("speed","orth_vs_native_pct","SPEED-Bench vs PyPTO MTP3")]
    heading = "TP4 Orthrus W16 · updated 64-cell throughput comparison"
    if decode:
        panels = [(s,"decode_gain",s.title()+" vs PyPTO MTP3") for s in SUITES]
        heading = "TP4 Orthrus W16 · inverse mean TPOT change"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="1000" viewBox="0 0 1440 1000">',
           '<rect width="1440" height="1000" fill="white"/>',
           '<g font-family="Arial, sans-serif" fill="#243247">',
           f'<text x="50" y="44" font-size="26" font-weight="bold">{heading}</text>',
           '<text x="50" y="70" font-size="14" fill="#64748b">13 long-context cells updated to 63493da · 51 retained at b12c3e7 · natural EOS</text>']
    for i,(suite,field,title) in enumerate(panels):
        sub = [r for r in rows if r["suite"]==suite and r["status"]=="PASS"]
        ds = list(dict.fromkeys(r["dataset"] for r in sub))
        # Keep each DeepSpec panel's dataset colors identical.
        cs = sorted({int(r["C"]) for r in sub})
        x0,y0 = 65+(i%2)*710,120+(i//2)*430
        l,t,w,h = x0+65,y0+33,570,255
        limits = [number(r,field) for r in sub if number(r,field) is not None]
        step = 50 if max(limits)-min(limits)>200 else 20
        lo = min(-step,step*math.floor(min(limits)/step))
        hi = max(step,step*math.ceil(max(limits)/step))
        if not decode and suite=="deepspec": lo,hi,step = -80,120,20
        def xp(c):return l+20+(w-40)*cs.index(c)/max(1,len(cs)-1)
        def yp(v):return t+h*(hi-v)/(hi-lo)
        svg.append(f'<text x="{x0}" y="{y0}" font-size="19" font-weight="bold">{html.escape(title)}</text>')
        for v in range(lo,hi+1,step):
            y=yp(v)
            svg.append(f'<line x1="{l}" x2="{l+w}" y1="{y}" y2="{y}" stroke="{("#8291a4" if v==0 else "#e2e8f0")}"/>')
            svg.append(f'<text x="{l-10}" y="{y+4}" font-size="12" text-anchor="end">{v:+d}%</text>')
        for c in cs:
            svg.append(f'<text x="{xp(c)}" y="{t+h+24}" font-size="13" text-anchor="middle">C{c}</text>')
        for j,d in enumerate(ds):
            color=colors[j%len(colors)]
            by={int(r["C"]):number(r,field) for r in sub if r["dataset"]==d}
            pts=[(xp(c),yp(by[c])) for c in cs if c in by and by[c] is not None]
            if len(pts)>1:
                svg.append(f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x,y in pts)}" fill="none" stroke="{color}" stroke-width="2.3"/>')
            for x,y in pts:svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"/>')
            lx,ly=x0+(j%3)*220,t+h+50+(j//3)*20
            svg.append(f'<line x1="{lx}" x2="{lx+20}" y1="{ly}" y2="{ly}" stroke="{color}" stroke-width="3"/>')
            svg.append(f'<text x="{lx+25}" y="{ly+4}" font-size="12">{html.escape(label(d))}</text>')
        avgs = [(xp(c),yp(mean(number(r,field) for r in sub if int(r["C"])==c and number(r,field) is not None))) for c in cs if any(int(r["C"])==c and number(r,field) is not None for r in sub)]
        if avgs:
            svg.append(f'<polyline points="{" ".join(f"{x:.2f},{y:.2f}" for x,y in avgs)}" fill="none" stroke="#182b42" stroke-width="3" stroke-dasharray="7 5"/>')
            svg.append(f'<text x="{l+w}" y="{y0+1}" text-anchor="end" font-size="12" fill="#64748b">Mean (dashed)</text>')
    svg.append('</g></svg>')
    path.write_text("\n".join(svg))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path)
    p.add_argument("new",type=Path)
    p.add_argument("--check-source",action="store_true")
    a=p.parse_args()
    if a.check_source:check_source(a.old)
    else:merge(a.old,a.new)
