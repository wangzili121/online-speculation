"""Compare three Orthrus schedules against one immutable PR27 native baseline."""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
from statistics import mean

spec=importlib.util.spec_from_file_location("prefill_report",Path(__file__).with_name("prefill-retake-summary.py"))
common=importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)

OLD=common.OLD
V2=common.NEW
BALANCED="3ead0efb085b03286be54b41b37edadde9d029a4"
VARIANTS=(OLD,V2,BALANCED)
SHORT={OLD:"b12c3e7",V2:"63493da",BALANCED:"3ead0ef"}
KEYS={k for k in common.KEYS if k[2] not in ("longswe-32k","throughput_32k-low_entropy","throughput_32k-high_entropy")}
VALID=KEYS-{common.SKIP}


def resource_rows(root,keys):
    rows={}
    for group in sorted({k[:2] for k in keys}):
        stage=common.stage(root,group)
        with (stage/"summary.csv").open() as stream:
            for row in csv.DictReader(stream):
                key=(*group,row["dataset"],str(row["concurrency"]))
                common.require(key not in rows,f"Duplicate summary row {key}")
                if key in keys:
                    common.require(row.get("resource_status")=="PASS",f"Resource review {key}")
                    rows[key]=row
    common.require(set(rows)==keys-{common.SKIP},"Incomplete retake summary cells")
    return rows


def verify(root,base,keys,rev):
    rows=resource_rows(root,keys)
    for key in keys:
        a,b=common.stage(base,key),common.stage(root,key)
        for filename in ("fixture.json","core-profile.json","head-conversion.json","cpuset.txt"):
            common.require((a/filename).read_bytes()==(b/filename).read_bytes(),f"{key} changed {filename}")
        common.require((b/".prefill-retake-complete").read_text().strip()==rev,f"{key} incomplete")
        plan=common.load(a/"kv-effective.json")
        subset=common.load(b/"kv-effective.json")
        selected={f"{k[2]}/c{k[3]}" for k in keys if k[:2]==key[:2]}
        common.require(subset=={k:plan[k] for k in selected},f"{key} changed selected capacity")
        if key==common.SKIP:
            common.require(subset[f"{key[2]}/c{key[3]}"]["status"]=="SKIPPED_KV",f"Unexpected capacity {key}")
            continue
        common.require(common.cell_path(base,key,"mtp3").read_bytes()==common.cell_path(root,key,"mtp3").read_bytes(),
                       f"MTP3 bytes changed {key}")
        left=common.load(common.cell_path(base,key,"orthrus"))["provenance"]
        right=common.load(common.cell_path(root,key,"orthrus"))["provenance"]
        common.require(right["launch"]==rev+left["launch"][len(OLD):] and
                       {k:v for k,v in left.items() if k!="launch"}=={k:v for k,v in right.items() if k!="launch"},
                       f"Serving profile differs beyond commit {key}")
    return rows


def check_prior(base,prior):
    original=common.check_source(base)
    rows=verify(prior,base,common.KEYS,V2)
    print("Predecessor verified: 13 retakes complete; 128K C8 skipped",flush=True)
    return original,rows


def measurements(path):
    s=common.load(path)["summary"]
    rates=(s["tok_s"],s["ttft_ms_mean"],s["tpot_ms_mean"])
    common.require(all(math.isfinite(x) and x>0 for x in rates),f"Invalid metric: {path}")
    return rates


def ratios(candidate,base):
    return (candidate[0]/base[0],base[1]/candidate[1],base[2]/candidate[2])


def selection(cells):
    stats={}
    for rev in VARIANTS:
        values=[ratios(cell[rev],cell["mtp3"]) for cell in cells.values()]
        wins=[(v[0]>1,v[1]>=1,v[2]>1) for v in values]
        stats[rev]=dict(triple=sum(all(w) for w in wins),individual=sum(sum(w) for w in wins),
                        throughput=sum(w[0] for w in wins),ttft=sum(w[1] for w in wins),tpot=sum(w[2] for w in wins),
                        geom=math.exp(mean(math.log(v) for valueset in values for v in valueset)))
    chosen=max(VARIANTS,key=lambda r:(stats[r]["triple"],stats[r]["individual"],stats[r]["geom"]))
    return chosen,stats


def text_metrics(payload,base=None):
    s=f"{payload[0]:.2f} / {payload[1]/1000:.2f} / {payload[2]:.2f}"
    return s if base is None else f"{s} / {(payload[0]/base[0]-1)*100:+.2f}%"


def combined_row(previous,current,root,rev):
    row=dict(previous)
    row.update(current)
    for field in ("vllm_mtp3_tok/s","vllm_source"):
        row[field]=previous[field]
    vllm=common.number(previous,"vllm_mtp3_tok/s")
    row["orth_vs_vllm_pct"]=f"{(float(row['orth_tok/s'])/vllm-1)*100:.2f}" if vllm else "—"
    row.update(orth_source_rev=rev,source_root=str(root))
    return row


def report(base,prior,new):
    original,_=check_prior(base,prior)
    verify(new,base,KEYS,BALANCED)
    v2=common.read_rows(prior,("longswe","speed"))
    latest=common.read_rows(new,("longswe","speed"))
    common.require(set(v2)==common.KEYS and set(latest)==KEYS,"Unexpected selected summary rows")
    cells={}
    for k in sorted(VALID):
        cells[k]={"mtp3":measurements(common.cell_path(base,k,"mtp3")),
                  OLD:measurements(common.cell_path(base,k,"orthrus")),
                  V2:measurements(common.cell_path(prior,k,"orthrus")),
                  BALANCED:measurements(common.cell_path(new,k,"orthrus"))}
    winner,stats=selection(cells)
    table=[]
    lines=["# Long-context scheduling: four-way comparison","",
           "Same frozen requests, physical cards 0–3 and PR27 MTP3 baseline (byte-identical). All values include natural EOS.",
           "Cells report output tok/s / mean TTFT seconds / mean TPOT ms / throughput gain vs MTP3.",
           "", "| Dataset | C | PyPTO MTP3 | b12c3e7 (burst 1) | 63493da (burst 4) | 3ead0ef (burst 2, 450 ms) |",
           "|---|---:|---:|---:|---:|---:|"]
    for k,c in cells.items():
        b=c["mtp3"]
        lines.append(f"| {k[2]} | {k[3]} | {text_metrics(b)} | "+" | ".join(text_metrics(c[r],b) for r in VARIANTS)+" |")
        row=dict(suite=k[0],mode=k[1],dataset=k[2],C=k[3])
        for label,values in (("mtp3",b),*((SHORT[r],c[r]) for r in VARIANTS)):
            for field,value in zip(("tok_s","TTFT_ms","TPOT_ms"),values):row[f"{label}_{field}"]=f"{value:.4f}"
            row[f"{label}_vs_mtp3_pct"]=f"{(values[0]/b[0]-1)*100:.4f}"
        table.append(row)
    lines+=["","## Global schedule selection","",
             "Rank by triple-win cells (throughput > MTP3, TTFT ≤ MTP3, TPOT < MTP3), then total individual wins, then geometric mean of the three ratios across all seven common cells.",
             "", "| Revision | Triple wins / 7 | Throughput wins | TTFT wins | TPOT wins | Mean balanced ratio |",
             "|---|---:|---:|---:|---:|---:|"]
    for r,s in stats.items():
        lines.append(f"| {SHORT[r]} | {s['triple']}/7 | {s['throughput']} | {s['ttft']} | {s['tpot']} | {s['geom']:.4f} |")
    lines+=["",f"Selected schedule for all seven common cells: **{SHORT[winner]}**.",
            "The six earlier 32K retake cells retain 63493da; the other 51 valid cells retain b12c3e7. The output records the exact per-cell serving revision. LongSWE 128K C8 remains skipped by the same KV budget."]
    merged=[]
    for key,previous in original.items():
        if key in VALID and winner==BALANCED:
            row=combined_row(previous,latest[key],new,BALANCED)
        elif key in common.VALID and (key not in VALID or winner==V2):
            row=combined_row(previous,v2[key],prior,V2)
        else:
            row=dict(previous,orth_source_rev=OLD if previous["status"]=="PASS" else "—",source_root=str(base))
        merged.append(row)
    common.require(sum(r["status"]=="PASS" for r in merged)==64 and len(merged)==66,"Merged total changed")
    common.write_tsv(new/"balanced-four-way.tsv",table)
    common.write_tsv(new/"combined-summary.tsv",merged)
    common.plot(merged,new/"combined-performance.svg")
    common.plot(merged,new/"combined-decode.svg",decode=True)
    (new/"balanced-four-way.md").write_text("\n".join(lines)+"\n")
    (new/"selection.json").write_text(json.dumps(dict(selected=winner,metrics=stats,common_cells=len(cells)),indent=2)+"\n")
    print("\n".join(lines))
    print("Combined result:",new)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("base","prior","new"):p.add_argument(k,type=Path)
    p.add_argument("--check-prior",action="store_true")
    a=p.parse_args()
    if a.check_prior:check_prior(a.base,a.prior)
    else:report(a.base,a.prior,a.new)
