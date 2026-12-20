"""Offline checkpoint tables and three dependency-free PNG plots per suite."""
import csv
import math
from pathlib import Path

from png_canvas import Canvas
from prepare import write_json

COLORS=("#165d9c","#0b917b","#bd4776","#e39127")
BASE_COLOR="#526779"


def value(x,digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def best(points,baseline):
    safe=[p for p in points if baseline["canary_gsm8k_accept_len"]-p["canary_gsm8k_accept_len"]<=.20]
    return max(safe or points[:1],key=lambda p:(p["heldout_accept_len"],-p["step_U"]))


def payoff(tps0,tps,update):
    return update/(1/tps0-1/tps) if tps>tps0>0 else None


def table_rows(baseline,levels):
    rows=[]
    for n,points in levels.items():
        chosen=best(points,baseline)
        for p in points:
            loss=p["loss"]["matched_loss_change_pct"]
            steady=p.get("steady_mean_window_ms")
            rows.append(dict(last_n=int(n),step_U=p["step_U"],best_observed=p["step_U"]==chosen["step_U"],
                actual_stop=bool(p.get("detached")),stop_reason=p.get("stop_reason"),
                adaptation_requests=p.get("adaptation_requests"),unique_adaptation_prompts=p.get("unique_adaptation_prompts"),
                stream_size=p.get("stream_size"),tokens_generated=p.get("tokens_generated"),
                matched_windows=p["loss"]["matched_windows"],matched_prompts=p["loss"]["matched_prompts"],
                matched_loss_before=p["loss"]["matched_before_mean"],matched_loss_after=p["loss"]["matched_after_mean"],
                matched_loss_reduction_pct=-loss if loss is not None else None,
                all_probe_loss=p["loss"]["after_all_mean"],
                heldout_accept=p["heldout_accept_len"],delta_accept=p["heldout_accept_len"]-baseline["heldout_accept_len"],
                arm_u0_delta=p["heldout_accept_len"]-points[0]["heldout_accept_len"],
                frozen_tok_s=p["heldout_tps_frozen"],detached_tok_s=p["heldout_tps_frozen"] if p.get("detached") else None,
                gsm8k_accept=p["canary_gsm8k_accept_len"],gsm8k_delta=p["canary_gsm8k_accept_len"]-baseline["canary_gsm8k_accept_len"],
                steady_window_ms=steady,steady_step_s=steady*16/1000 if steady is not None else None,
                peak_hbm_gib=p.get("peak_hbm_gib"),cum_update_s=p["cum_update_wall_s"],
                steady_update_s=p.get("steady_update_wall_s"),adaptation_wall_s=p.get("adaptation_wall_s"),
                probe_wall_s=p.get("probe_wall_s"),break_even_tokens=payoff(baseline["heldout_tps_frozen"],p["heldout_tps_frozen"],p["cum_update_wall_s"]) if p["step_U"] else None))
    return rows


def panel(canvas, rect, title, xlabel, ylabel, series, *, logx=False, markers=(), nonnegative=False):
    """Draw a shared-axis line chart. Numeric labels are ASCII for offline font."""
    left,top,right,bottom=rect
    x0,y0,x1,y1=left+108,top+66,right-35,bottom-70
    points=[(x,y) for _,data,_ in series for x,y in data if y is not None and (not logx or x>0)]
    if not points:points=[(1,0)]
    tx=lambda x: math.log10(x) if logx else x
    maxx=max(tx(x) for x,y in points);minx=min(tx(x) for x,y in points) if logx else 0
    miny=min(0,min(y for x,y in points));maxy=max(0,max(y for x,y in points))
    pad=max((maxy-miny)*.10,.02)
    miny=max(0,miny-pad) if nonnegative else miny-pad;maxy+=pad
    if maxx==minx:maxx=minx+1
    xp=lambda x:x0+(tx(x)-minx)/(maxx-minx)*(x1-x0)
    yp=lambda y:y1-(y-miny)/(maxy-miny)*(y1-y0)
    navy="#243247";gray="#d9e2ed"
    canvas.text((left+15,top+13),title,navy)
    canvas.text((left+15,top+39),ylabel,BASE_COLOR)
    for i in range(5):
        v=miny+(maxy-miny)*i/4;y=yp(v)
        canvas.line((x0,y,x1,y),gray,1)
        canvas.text((left+10,y-7),f"{v:.2f}",navy)
    if miny<=0<=maxy:canvas.line((x0,yp(0),x1,yp(0)),"#9aafbf",2)
    for i in range(5):
        v=minx+(maxx-minx)*i/4
        raw=10**v if logx else v
        x=x0+(x1-x0)*i/4
        label=f"{raw/1000:.1f}K" if raw>=1000 else f"{raw:.0f}"
        canvas.text((x-len(label)*6,y1+13),label,navy)
    canvas.line([(x0,y0),(x0,y1),(x1,y1)],"#718096",2)
    canvas.text(((x0+x1)/2-len(xlabel)*6,y1+38),xlabel,BASE_COLOR)
    for _,data,color in series:
        segment=[]
        for x,y in data:
            if y is None or (logx and x<=0):
                if len(segment)>1:canvas.line(segment,color,3)
                segment=[];continue
            pt=(xp(x),yp(y));segment.append(pt)
            canvas.ellipse((pt[0]-4,pt[1]-4,pt[0]+4,pt[1]+4),color)
        if len(segment)>1:canvas.line(segment,color,3)
    for x,y,color in markers:
        if (not logx or x>0) and minx<=tx(x)<=maxx and miny<=y<=maxy:
            xx,yy=xp(x),yp(y)
            canvas.ellipse((xx-8,yy-8,xx+8,yy+8),"#172638")
            canvas.ellipse((xx-5,yy-5,xx+5,yy+5),color)


def legend(canvas,items,width):
    x,y=40,canvas.height-60
    for label,color in items:
        canvas.line((x,y+6,x+30,y+6),color,4)
        canvas.text((x+40,y),label,"#243247")
        x+=40+len(label)*12+28
        if x>width-300:x=40;y+=23


def plots(root,baseline,levels):
    colors=dict(zip(("32","16","8","4"),COLORS))
    accept0=baseline["heldout_accept_len"]
    cap={n:best(ps,baseline) for n,ps in levels.items()}
    labels=[(f"L{n} BEST U={cap[n]['step_U']}",colors[n]) for n in levels]
    loss=[(n,[(p["step_U"],-p["loss"]["matched_loss_change_pct"] if p["loss"]["matched_loss_change_pct"] is not None else None) for p in ps],colors[n]) for n,ps in levels.items()]
    acc=[(n,[(p["step_U"],p["heldout_accept_len"]-accept0) for p in ps],colors[n]) for n,ps in levels.items()]
    marks=[(p["step_U"],p["heldout_accept_len"]-accept0,colors[n]) for n,p in cap.items()]
    c=Canvas((1800,710))
    panel(c,(15,25,890,630),"MATCHED WINDOW LOSS","OPTIMIZER STEP U","LOSS REDUCTION PCT",loss)
    panel(c,(910,25,1785,630),"HELD-OUT ACCEPTANCE","OPTIMIZER STEP U","ACCEPTANCE CHANGE",acc,markers=marks)
    legend(c,labels,1800);c.save(root/"convergence.png")
    c=Canvas((1200,650))
    time_series=[(n,[(p["steady_update_wall_s"],p["heldout_accept_len"]-accept0) for p in ps],colors[n]) for n,ps in levels.items()]
    marks=[(p["steady_update_wall_s"],p["heldout_accept_len"]-accept0,colors[n]) for n,p in cap.items()]
    panel(c,(25,20,1175,565),"TIME VS ACCEPTANCE","STEADY UPDATE SECONDS","ACCEPTANCE CHANGE",time_series,markers=marks)
    legend(c,labels,1200);c.save(root/"pareto.png")
    base=baseline["heldout_tps_frozen"]
    observed={}
    crossings={}
    endmax=1
    for n,ps in levels.items():
        observed[n]=[(p["tokens_generated"],p["adaptation_wall_s"]) for p in ps if p["step_U"]]
        end,t=observed[n][-1]
        tps=ps[-1]["heldout_tps_frozen"]
        cross=(t-end/tps)/(1/base-1/tps) if tps>base else None
        crossings[n]=cross if cross is not None and cross>=end else None
        endmax=max(endmax,end*3,(crossings[n] or 0)*1.15)
    series=[("baseline",[(1000,base),(max(1001,endmax),base)],BASE_COLOR)]
    marks=[];labels=[("BASELINE",BASE_COLOR)]
    for n,ps in levels.items():
        obs=observed[n];end,t=obs[-1];tps=ps[-1]["heldout_tps_frozen"]
        data=[(x,x/y) for x,y in obs if x>0 and y>0]
        for x in sorted({endmax,*[end*(endmax/end)**(i/30) for i in range(1,31)],*( [crossings[n]] if crossings[n] else [])}):
            if x>end:data.append((x,x/(t+(x-end)/tps)))
        series.append((n,data,colors[n]))
        marks.append((end,end/t,colors[n]))
        cross=crossings[n]
        if cross is not None:marks.append((cross,base,colors[n]))
        labels.append((f"L{n} STOP {end/1000:.0f}K PAYBACK {cross/1000:.0f}K" if cross is not None else f"L{n} STOP {end/1000:.0f}K NO PAYBACK",colors[n]))
    c=Canvas((1600,740))
    panel(c,(25,20,1575,610),"PROJECTED SERVICE PAYBACK","OUTPUT TOKENS LOG SCALE","EFFECTIVE OUTPUT TOK/S",series,logx=True,markers=marks,nonnegative=True)
    legend(c,labels,1600);c.save(root/"payback.png")
    return crossings


def report(root,name,baseline,levels):
    root=Path(root)
    rows=table_rows(baseline,levels)
    write_json(root/"results.json",dict(suite=name,baseline=baseline,levels=levels,table=rows))
    with (root/"checkpoints.csv").open("w",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    crosses=plots(root,baseline,levels)
    lines=[f"# {name} — Orthrus online adaptation","",
           f"Pure suite baseline {baseline['heldout_tps_frozen']:.2f} tok/s, acceptance {baseline['heldout_accept_len']:.4f}, GSM8K {baseline['canary_gsm8k_accept_len']:.4f}.",
           "Loss compares exact prompt/anchor/prefix/teacher windows on 16 fixed held-out probes (up to 256 tokens). U* marks best observed safe acceptance; actual stop may differ. Steady step time is 16 times mean steady window cost. Intermediate throughput uses frozen resident graphs; stop throughput follows detach.",
           "", "| Last-N | U | Matched windows | Loss decrease % | Held-out τ | Δτ | Frozen tok/s | Steady ms/window | Steady s/step | Peak HBM GiB | Update s | Break-even output | GSM8K Δ |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        tag=(" (best)" if r["best_observed"] else "")+(" (detached)" if r["actual_stop"] else "")
        lines.append(f"| {r['last_n']}{tag} | {r['step_U']} | {r['matched_windows']} | {value(r['matched_loss_reduction_pct'],2)} | {value(r['heldout_accept'],4)} | {r['delta_accept']:+.4f} | {value(r['frozen_tok_s'],2)} | {value(r['steady_window_ms'],2)} | {value(r['steady_step_s'],3)} | {value(r['peak_hbm_gib'],2)} | {value(r['cum_update_s'],2)} | {value(r['break_even_tokens'],0)} | {r['gsm8k_delta']:+.4f} |")
    lines+=["","## Stop and payback","",
            "| Arm | Observed best U* | Actual stop | Reason | Projected service payback tokens |",
            "|---|---:|---:|---|---:|"]
    for n,ps in levels.items():
        lines.append(f"| last-{n} | {best(ps,baseline)['step_U']} | {ps[-1]['step_U']} | {ps[-1].get('unique_adaptation_prompts','—')}/{ps[-1].get('stream_size','—')} | {ps[-1]['stop_reason']} | {value(crosses[n],0)} |")
    lines+=["","Table break-even uses measured update overhead / (1/TPS0 − 1/TPSnew). The service plot includes observed adaptation wall time and projects frozen serving after the actual detach. Loss/validation probes and startup are separately recorded and excluded from service-time projection. Missing matched-window results are omitted from loss curves."]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n")
