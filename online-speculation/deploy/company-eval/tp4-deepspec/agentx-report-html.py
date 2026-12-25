"""Generate a self-contained AgentX report from saved metrics and request records."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
import statistics

COLORS = {"mtp3": "#2563eb", "orthrus": "#d04779"}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def value(record, key):
    x = record.get("metrics", {}).get(key, {}).get("value")
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def fmt(x):
    return str(x) if isinstance(x, bool) else (f"{x:.2f}" if isinstance(x, (float, int)) else ("—" if x is None else str(x)))


def metric(profile, name, statistic="avg"):
    return profile.get(name, {}).get(statistic)


def delta(a, b, key):
    x, y = a.get(key), b.get(key)
    return y - x if isinstance(x, (int, float)) and isinstance(y, (int, float)) and y >= x else None


def phase_time(raw):
    if raw is None:
        return None
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1e9)


def counter_scope(before, after):
    a, b = before.get("_agentx_capture", {}), after.get("_agentx_capture", {})
    if a.get("boundary") != "profiling_start" or b.get("boundary") != "profiling_end_after_client_drain":
        return "Whole service run, including warmup"
    if any(s.get("scheduler", {}).get(k) != 0 for s in (before, after) for k in ("active", "queued")):
        return "Profiling boundary snapshots; requests still active at boundary"
    return "Post-warmup profiling through drained completion"


def accepted_metrics(before, after, arm):
    a, b = before.get("tp4", {}), after.get("tp4", {})
    if arm == "mtp3":
        left = a.get("mtp") or a.get("cache", {}).get("mtp", {})
        right = b.get("mtp") or b.get("cache", {}).get("mtp", {})
        accepted, proposed = delta(left, right, "accepted_tokens"), delta(left, right, "proposed_tokens")
    else:
        left, right = a.get("speculative", {}), b.get("speculative", {})
        accepted, proposed = delta(left, right, "accepted"), delta(left, right, "proposed")
    rounds = delta(left, right, "rounds")
    hist = None
    if rounds is not None:
        if arm == "mtp3" and len(left.get("accepted_by_position", [])) == len(right.get("accepted_by_position", [])) == 3:
            cumulative = [y-x for x,y in zip(left["accepted_by_position"], right["accepted_by_position"])]
            hist = [rounds-cumulative[0], cumulative[0]-cumulative[1], cumulative[1]-cumulative[2], cumulative[2]]
        elif arm == "orthrus" and len(left.get("accepted_histogram", [])) == len(right.get("accepted_histogram", [])) == 16:
            hist = [y-x for x,y in zip(left["accepted_histogram"], right["accepted_histogram"])]
        if hist is not None and (min(hist)<0 or sum(hist)!=rounds or sum(i*n for i,n in enumerate(hist))!=accepted):
            hist = None
    ca, cb = a.get("cache", {}), b.get("cache", {})
    hits, queries = delta(ca,cb,"prefix_cache_hits_tokens"), delta(ca,cb,"prefix_cache_queries_tokens")
    return dict(rounds=rounds, accepted=accepted, proposed=proposed, histogram=hist,
                accepted_per_round=accepted/rounds if rounds and accepted is not None else None,
                rate=100*accepted/proposed if proposed and accepted is not None else None,
                server_cache_hit=100*hits/queries if queries and hits is not None else None,
                restore_failures=delta(left,right,"prefix_restore_failures"),
                replay_mismatches=delta(left,right,"target_replay_mismatches"))


def load_arm(arm, cell):
    profile = read(cell / "aiperf/profile_export_aiperf.json")
    before, after = (read(cell / f"metrics-{x}.txt") for x in ("before", "after"))
    deployment = read(cell.parent / "deployment.json")
    validation = read(cell / "validation.json")
    records = []
    path = cell / "aiperf/profile_export.jsonl"
    if path.is_file():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            meta = r.get("metadata", {})
            phase = str(meta.get("phase_kind") or meta.get("benchmark_phase") or "").lower()
            if phase and "profil" not in phase:
                continue
            start, end = meta.get("request_start_ns"), meta.get("request_end_ns")
            if not isinstance(start, int) or not isinstance(end, int) or end < start:
                continue
            first = value(r,"time_to_first_token")
            first = min(end, max(start,start+int(first*1e6))) if first is not None else end
            out = value(r,"output_sequence_length")
            duration = value(r,"decode_duration")
            tpot = duration/(out-1) if duration is not None and out and out>1 else None
            records.append(dict(meta=meta,start=start,first=first,end=end,ttft=value(r,"time_to_first_token"),
                                tpot=tpot,itl=value(r,"inter_token_latency"),output=out,
                                input=value(r,"input_sequence_length"),
                                failed=bool(r.get("error") or meta.get("was_cancelled"))))
    start = before.get("_agentx_capture", {}).get("boundary_ns")
    end = after.get("_agentx_capture", {}).get("boundary_ns")
    window_label = "Captured phase boundaries"
    if not start or not end or end<=start:
        start, end = phase_time(profile.get("start_time")),phase_time(profile.get("end_time"))
        window_label = "AIPerf reported window"
        if records and (not start or not end or start>min(r["start"] for r in records) or end<max(r["end"] for r in records)
                        or min(r["start"] for r in records)-start>3600e9):
            start,end=min(r["start"] for r in records),max(r["end"] for r in records)
            window_label = "Observed request span (approximate)"
    means = [None,None,None]
    if start and end and end>start:
        def overlap(x,y):
            return max(0,min(y,end)-max(x,start))
        pre=sum(overlap(r["start"],r["first"]) for r in records)/(end-start)
        post=sum(overlap(r["first"],r["end"]) for r in records)/(end-start)
        means=[pre,post,pre+post]
    trees=defaultdict(list)
    for r in records:
        tree=r["meta"].get("root_correlation_id")
        if tree: trees[tree].append(r)
    drains=profile.get("agentx_tree_drains")
    true_drain=drains is not None
    points=[]
    if start:
        if true_drain:
            points=sorted((entry["time_ns"]-start)/1e9 for entry in drains)
        else:
            points=sorted((max(r["end"] for r in group)-start)/1e9 for group in trees.values())
    samples=[]
    path=cell/"runtime-samples.jsonl"
    if path.is_file():
        samples=[json.loads(line) for line in path.read_text().splitlines()]
    active=[s.get("active",(s.get("scheduler") or {}).get("active")) for s in samples]
    queued=[s.get("queued",(s.get("scheduler") or {}).get("queued")) for s in samples]
    kv=[s.get("kv_admitted_tokens",(s.get("cache") or {}).get("admitted_pages",0)*128) for s in samples if "kv_admitted_tokens" in s or s.get("cache")]
    def peak(values):
        return max((v for v in values if isinstance(v,(float,int))),default=None)
    return dict(arm=arm,profile=profile,validation=validation,deployment=deployment,before=before,after=after,
                records=records,window_label=window_label,means=means,trees=len(trees),points=points,
                true_drain=true_drain,counters=accepted_metrics(before,after,arm),scope=counter_scope(before,after),
                active_peak=peak(active),queued_peak=peak(queued),kv_peak=peak(kv),samples=len(samples),
                command=read(cell/"command.json"),trace=read(cell.parent/"trace.json"))


def table(headers, rows):
    return "<table><thead><tr>"+ "".join(f"<th>{escape(str(h))}</th>" for h in headers)+"</tr></thead><tbody>"+ "".join(
        "<tr>"+"".join(f"<td>{escape(fmt(v))}</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>"


def svg_chart(series, x_label, y_label, *, kind="line", identity=False):
    pts=[p for _,_,points in series for p in points]
    if not pts:
        return "<p class='muted'>No usable records.</p>"
    xmax=max(1,max(x for x,_ in pts)); ymax=max(1,max(y for _,y in pts))
    if identity: xmax=ymax=max(xmax,ymax)
    width,height=720,245
    left,top,right,bottom=50,18,700,195
    sx=lambda x:left+(right-left)*x/xmax
    sy=lambda y:bottom-(bottom-top)*y/ymax
    parts=[f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{escape(x_label)} / {escape(y_label)}">']
    for i in range(6):
        x=xmax*i/5;y=ymax*i/5
        parts.append(f'<path d="M{left} {sy(y):.1f}H{right}" stroke="#e4e7ec"/><text x="{left-5}" y="{sy(y)+4:.1f}" text-anchor="end">{y:.1f}</text><text x="{sx(x):.1f}" y="{bottom+16}" text-anchor="middle">{x:.1f}</text>')
    if identity: parts.append(f'<path d="M{left} {bottom}L{right} {top}" stroke="#999" stroke-dasharray="4 4"/>')
    for name,color,points in series:
        if kind=="scatter":
            parts.extend(f'<circle cx="{sx(x):.2f}" cy="{sy(y):.2f}" r="2.5" fill="{color}" opacity=".55"/>' for x,y in points)
        elif kind=="bar":
            shift=(-4 if name=="mtp3" else 4)
            parts.extend(f'<rect x="{sx(x)+shift-5:.2f}" y="{sy(y):.2f}" width="8" height="{bottom-sy(y):.2f}" fill="{color}"/>' for x,y in points)
        else:
            coords=" ".join(f"{sx(x):.2f},{sy(y):.2f}" for x,y in points)
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
    parts.append(f'<text x="{(left+right)/2}" y="{height-8}" text-anchor="middle">{escape(x_label)}</text><text x="{left}" y="11">{escape(y_label)}</text></svg>')
    parts.append("<p class='legend'>"+" ".join(f'<span style="color:{color}">● {escape(name)}</span>' for name,color,_ in series)+"</p>")
    return "".join(parts)


def unique_source(records):
    result=defaultdict(list)
    for r in records:
        m=r["meta"]
        if r["failed"] or not m.get("source_trace_id") or r["output"] is None:
            continue
        key=tuple(m.get(k) for k in ("source_trace_id","source_kind","source_outer_idx","source_inner_idx","turn_index","agent_depth"))
        result[key].append(r)
    return {key:rows[0] for key,rows in result.items() if len(rows)==1}


def fixed_reference_table(arms):
    if 'orthrus' not in arms:
        return ''
    d=arms['orthrus']; p=d['profile']; fixed=d['validation'].get('fixed_validation') or {}
    if not fixed.get('complete'):
        return ''
    if d['deployment']['software'].startswith("8688d83"):
        hours = fixed["request_wall_s"] / 3600
        return ("<h3>Fixed-tree completion contract</h3>" + table(
            ["Trees","Children","Requests","Output tokens","Errors","Cancelled","Warmup requests"],
            [[fixed[k] for k in ("drained","children","requests","output_tokens","errors","cancelled","warmup_requests")]]) +
            "<h3>Historical PR28 MTP3 comparison</h3><p>Reference wall time supplied for the fixed 32-tree cohort.</p>" +
            table(["PR28 MTP3 hours","Orthrus hours","Speedup","Time saved %"],
                  [[18.17,hours,18.17/hours,100*(1-hours/18.17)]]))
    # Historical fixed-tree report supplied by the user, with request-level ITL as TPOT.
    peer=[('vLLM Ascend (historical)',63.99,153.45,420.26,184.40,302.87,51.90,17+40/60+50/3600),
          ('PyPTO MTP3 85282c5 (historical)',62.28,65.51,750.28,79.61,129.01,61.16,18+9/60+54/3600)]
    def seconds(name, quantile):
        v=metric(p,name,quantile)
        return v/1000 if v is not None else None
    actual=('Orthrus '+d['deployment']['software'].split('/')[0][:7],fixed.get('output_tok_s'),
            seconds('time_to_first_token','p50'),seconds('time_to_first_token','p95'),
            metric(p,'inter_token_latency','p50'),metric(p,'inter_token_latency','p95'),
            metric(p,'overall_usage_prompt_cache_read_pct'),fixed['request_wall_s']/3600)
    rows=[[*r, 100*(actual[1]/r[1]-1)] for r in peer]+[[*actual,None]]
    contract=table(['Trees','Children','Requests','Output tokens','Expected lengths matched','Errors','Cancelled','Custom valid','Official valid'],
                   [[fixed.get('drained'),fixed.get('children'),fixed.get('requests'),fixed.get('output_tokens'),
                     fixed.get('planned_requests_matched'),fixed.get('errors'),fixed.get('cancelled'),fixed.get('complete'),d['validation'].get('submission_valid')]])
    return ('<h3>Fixed-tree completion contract</h3>'+contract+
            '<h3>Historical fixed-tree comparison</h3><p>Historical figures from the user-supplied 32-tree report; different run and KV budgets. TPOT uses AIPerf request-level ITL. Raw historical paired records were not supplied.</p>'+table(
                ['Backend','Output tok/s','TTFT p50 s','TTFT p95 s','TPOT p50 ms','TPOT p95 ms','Cache hit %','Actual wall h','Orthrus gain vs row %'],rows))


def render_concurrency(name, arms):
    summary=[]; resource=[]; detail=[]; hist=[]; drain=[]
    fixed=any(d["validation"].get("fixed_tree_replay") for d in arms.values())
    if fixed:
        name += " · Fixed 32-tree custom replay"
    for arm,d in arms.items():
        p=d["profile"]; c=d["counters"]; dep=d["deployment"]
        rate = d["validation"].get("fixed_validation",{}) or {}
        summary.append([arm,rate.get("output_tok_s",metric(p,"output_token_throughput")),metric(p,"time_to_first_token","p50"),metric(p,"time_to_first_token","p95"),
            metric(p,"time_per_output_token","p50") or percentile([r["tpot"] for r in d["records"]],.5),
            metric(p,"time_per_output_token","p95") or percentile([r["tpot"] for r in d["records"]],.95),
            c["accepted_per_round"],c["rate"],metric(p,"overall_usage_prompt_cache_read_pct"),c["server_cache_hit"],
            d["validation"].get("submission_valid")])
        detail.append([arm,*d["means"],d["window_label"],d["scope"],c["restore_failures"],c["replay_mismatches"],d["trees"]])
        memory=d["before"].get("tp4",{}).get("memory") or []
        ring=memory[0].get("ring_heap_bytes") if memory else None
        meta=p.get("metadata",{}); version=dep.get("software")
        resource.append([arm,dep.get("pypto_kv_admission_tokens"),dep.get("max_active"),d["active_peak"],d["queued_peak"],
                         d["kv_peak"],d["validation"].get("peak_hbm_gib"),d["samples"],str([v/2**30 for v in ring]) if ring else None,
                         version,dep.get("head_sha256"),p.get("aiperf_version"),d["trace"].get("revision")])
        if c["histogram"] is not None:
            hist.append((arm,COLORS[arm],[(i,100*n/c["rounds"]) for i,n in enumerate(c["histogram"])] if c["rounds"] else []))
        points=[(0,0)]
        for i,t in enumerate(d["points"],1): points.extend([(max(0,t),i-1),(max(0,t),i)])
        drain.append((arm+("" if d["true_drain"] else " observed"), COLORS[arm],points if d["points"] else []))
    charts=[]
    for metric_name in ("ttft","tpot"):
        if "mtp3" not in arms or "orthrus" not in arms: continue
        a,b=map(lambda x:unique_source(arms[x]["records"]),("mtp3","orthrus"))
        pairs=[(a[k][metric_name],b[k][metric_name]) for k in a.keys() & b.keys()
               if a[k]["output"]==b[k]["output"] and a[k][metric_name] is not None and b[k][metric_name] is not None]
        charts.append(f"<h3>Matched source, equal output length · {metric_name.upper()} (n={len(pairs)})</h3>"+
                      svg_chart([("paired requests","#5c6c8a",pairs)],"MTP3 (ms)","Orthrus (ms)",kind="scatter",identity=True))
    return (f"<section><h2>{escape(name)}</h2><h3>Overall performance</h3>"+table(
        ["Backend","Output tok/s","TTFT p50 ms","TTFT p95 ms","TPOT p50 ms","TPOT p95 ms","Accepted / round","Accept %","AIPerf cache %","Server cache %","Submission valid"],summary)+
        (fixed_reference_table(arms) if fixed else '')+
        "<h3>Time-weighted request concurrency and counter coverage</h3>"+table(
        ["Backend","Before first token","After first token","Total","Time span","Counter scope","Prefix restore failures","Replay mismatches","Observed trees"],detail)+
        "<h3>Tree drain / last observation</h3><p>Older results without drain events show last observed request completion, not verified tree drain.</p>"+svg_chart(drain,"Elapsed seconds","Trees")+
        "".join(charts)+"<h3>Draft acceptance distribution</h3>"+svg_chart(hist,"Accepted draft tokens per round","Rounds (%)",kind="bar")+
        "<h3>Capacity and reproduction</h3>"+table(["Backend","KV tokens","Slots","Active peak","Queue peak","KV admitted peak","HBM peak GiB","Samples","Ring GiB","Software / image","Head SHA","AIPerf","Trace revision"],resource)+"</section>")


def percentile(values,q):
    x=sorted(v for v in values if v is not None)
    if not x:return None
    i=(len(x)-1)*q;lo=int(i)
    return x[lo]+(x[min(lo+1,len(x)-1)]-x[lo])*(i-lo)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    groups=[args.root] if (args.root/"mtp3").is_dir() else sorted(args.root.glob("formal-c*"))
    sections=[]
    for group in groups:
        names=("mtp3","orthrus")
        cells=sorted({d.name for arm in names for d in (group/arm).glob("c[0-9]*") if d.is_dir()})
        for cell in cells:
            arms={arm:load_arm(arm,group/arm/cell) for arm in names
                  if (group/arm/cell/"aiperf/profile_export_aiperf.json").is_file()}
            if arms: sections.append(render_concurrency(cell.upper(),arms))
    if not sections: raise SystemExit("No completed AgentX exports found")
    target=args.out or args.root/"agentx-report.html"
    html="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TP4 AgentX evaluation</title><style>
body{font:14px system-ui,sans-serif;color:#233247;background:#f4f6f9;margin:0 auto;max-width:1350px;padding:24px}h1{font-size:29px}h2{font-size:23px;color:#152c48}h3{font-size:15px;margin:22px 0 8px}section{background:white;padding:22px;margin:20px 0;border:1px solid #dce2eb;border-radius:8px;overflow:auto}table{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:16px}th,td{padding:8px;border-bottom:1px solid #e1e5ed;text-align:left;overflow-wrap:anywhere}th{background:#edf2f8}svg{max-width:720px;width:100%;display:block;background:#fff}svg text{font-size:10px;fill:#475569}.legend span{margin-right:18px}.muted{color:#65758b}p{max-width:950px}
</style><h1>TP4 AgentX evaluation</h1><p>Natural trace replay, same physical cards. Server counters retain their original capture scope; missing counters are shown as —. Request concurrency is reconstructed from client timestamps.</p>"""
    target.write_text(html+"".join(sections)+"</html>",encoding="utf-8")
    print(f"AgentX HTML: {target}")


if __name__=="__main__":
    main()
