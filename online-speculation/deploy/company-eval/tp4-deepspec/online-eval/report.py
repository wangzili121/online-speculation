"""Summarize checkpoints, transparent payback and service-throughput curves."""
import csv
import json
from pathlib import Path
import sys


def f(x, digits=2):
    return '—' if x is None else f'{x:.{digits}f}'


def report(root, results=None):
    data=json.loads((results or root/'results.json').read_bytes()); b=data['baseline']; levels=data['levels']; base=b['heldout_tps_frozen']; accept=b['heldout_accept_len']; canary=b['canary_gsm8k_accept_len']
    lines=['# Orthrus online adaptation (step 750, C4, natural EOS)', '',
           'Acceptance denotes accepted draft tokens per round. Activation checkpoint interval is 0 for last-1/4/8/16 and 4 for last-32, matching the upstream acceptance. HBM is the maximum sampled per-rank usage. Update wall includes observed replay/optimizer/publication and measured snapshots; first optimizer step and post-first-step time are reported separately in checkpoints.csv, and cold excess is estimated against steady-window mean; startup and first adaptation cohort are recorded independently; capture-forward incremental cost is not separately instrumented. Intermediate checkpoints use ordinary inference graphs while retaining optimizer memory; final measurements follow detach. Held-out prompts select hyperparameters and are never used for gradients.', '',
           '| Arm | Mean window ms | Peak HBM GiB | U* | Update s | Held-out before → after (Δ) | Frozen tok/s before → after (%) | Break-even tokens | GSM8K Δ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label,p in [('Baseline',b),*[(f'last-{n}' if n!='SpeCo' else f'SpeCo last-{v[-1]["last_n"]}',v[-1]) for n,v in levels.items()]]:
        lines.append(f'| {label} | {f(p["mean_window_ms"])} | {f(p["peak_hbm_gib"])} | {p["step_U"]} | {f(p["cum_update_wall_s"])} | {accept:.2f} → {p["heldout_accept_len"]:.2f} ({p["heldout_accept_len"]-accept:+.2f}) | {base:.2f} → {p["heldout_tps_frozen"]:.2f} ({(p["heldout_tps_frozen"]/base-1)*100:+.2f}%) | {f(p.get("break_even_tokens"),0)} | {p["canary_gsm8k_accept_len"]-canary:+.2f} |')
    lines += ['', 'last-64 omitted because full resident configuration exceeds validated 64 GiB HBM boundary.', '',
              '| Suffix | 20 | 50 | 100 | 200 | 400 | 600 | 800 |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for n,ps in levels.items():
        if n=='SpeCo':continue
        by={p['step_U']:p for p in ps}
        lines.append('| last-'+n+' | '+' | '.join(f'{by[u]["heldout_accept_len"]-accept:+.2f} ({by[u]["cum_update_wall_s"]:.1f}s)' if u in by else '—' for u in (20,50,100,200,400,600,800))+' |')
    a=data['speco_control'];g=levels['SpeCo'][-1]
    saving=(1-g['cum_update_wall_s']/a['cum_update_wall_s'])*100 if a['cum_update_wall_s'] else None
    lines += ['', f'SpeCo equal request-prefix comparison: {g["adaptation_requests"]} requests, ungated {a["step_U"]} steps, gated {g["step_U"]} steps, skipped {g["skipped_windows"]} windows; update time {a["cum_update_wall_s"]:.2f} → {g["cum_update_wall_s"]:.2f} s (saved {f(saving)}%). Gated and ungated may generate different token counts.', '',
              'The net-throughput plot uses measured adaptation wall time through observed checkpoints, then projects continued updating using the last observed interval and stopped inference using final frozen TPS. The table payback is update-overhead-only and uses T_upd/(1/TPS0−1/TPSnew).']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    fields=['last_n','step_U','windows_seen','skipped_windows','tokens_generated','cum_update_wall_s','first_step_update_wall_s','post_first_step_update_wall_s','steady_mean_window_ms','cold_excess_est_s','startup_wall_s','first_adaptation_cohort_wall_s','grad_accum','checkpoint_every','mean_window_ms','peak_hbm_gib','online_train_loss','grad_norm','heldout_accept_len','heldout_tps_frozen','canary_gsm8k_accept_len','break_even_tokens','adaptation_wall_s','adaptation_requests','lr','mask','gate','detached']
    with (root/'checkpoints.csv').open('w') as out:
        w=csv.DictWriter(out,fieldnames=['arm',*fields],extrasaction='ignore');w.writeheader();w.writerow(dict(arm='Baseline',**b))
        for n,ps in levels.items():
            for p in ps:w.writerow(dict(arm=n,**p))
    return data


def series(data):
    b=data['baseline']; base=b['heldout_tps_frozen']; best=data['speco_control']; ps=data['levels'][str(best['last_n'])]
    observed=[(p['tokens_generated'],p['adaptation_wall_s']) for p in ps]
    end_n,end_t=observed[-1]; tps=best['heldout_tps_frozen']; rate=(end_t-observed[-2][1])/(end_n-observed[-2][0]) if len(observed)>1 and end_n>observed[-2][0] else end_t/max(end_n,1)
    xmax=max(end_n*3,end_n+int(best.get('break_even_tokens') or 0))
    crossing=(end_t-end_n/tps)/(1/base-1/tps) if tps>base else None
    if crossing and crossing>end_n:xmax=max(xmax,int(crossing*1.1))
    xs=sorted({max(1,int(xmax*i/100)) for i in range(1,101)}|{n for n,_ in observed})
    def elapsed(n):
        prev_n=prev_t=0
        for x,t in observed:
            if n<=x:return prev_t+(t-prev_t)*(n-prev_n)/max(1,x-prev_n)
            prev_n,prev_t=x,t
        return end_t+(n-end_n)*rate
    return xs,[base]*len(xs),[n/elapsed(n) for n in xs],[n/(elapsed(n) if n<=end_n else end_t+(n-end_n)/tps) for n in xs],end_n,crossing


def plots(root,data):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return pillow_plots(root,data)
    fig,ax=plt.subplots(figsize=(10,6));right=ax.twinx()
    for n,ps in data['levels'].items():
        if n=='SpeCo':continue
        xs=[p['cum_update_wall_s'] for p in ps]; ys=[p['heldout_accept_len'] for p in ps]
        line,=ax.plot(xs,ys,'o-',label='last-'+n)
        right.plot(xs,[p['heldout_tps_frozen'] for p in ps],':',color=line.get_color(),alpha=.8)
        for x,y,p in zip(xs,ys,ps):ax.annotate(str(p['step_U']),(x,y),xytext=(3,5),textcoords='offset points',fontsize=7)
    ax.set(xlabel='Measured cumulative update time (s)',ylabel='Held-out accepted drafts / round');right.set_ylabel('Frozen output tok/s (dotted)');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(root/'pareto.png',dpi=160);plt.close(fig)
    xs,baseline,continued,stopped,stop,cross=series(data);fig,ax=plt.subplots(figsize=(10,6))
    ax.plot(xs,baseline,label='Baseline');ax.plot(xs,continued,label='Continued update (projected after stop)');ax.plot(xs,stopped,label='Auto-stop and detach');ax.axvline(stop,color='gray',ls='--',label='Stop point')
    if cross and cross>=stop:ax.axvline(cross,color='green',ls=':',label='Projected service payback')
    ax.set(xlabel='Cumulative generated tokens',ylabel='Effective output tok/s');ax.grid(alpha=.2);ax.legend();fig.tight_layout();fig.savefig(root/'net-throughput.png',dpi=160);plt.close(fig)


def pillow_plots(root,data):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        Image = ImageDraw = None
        from png_canvas import Canvas
    colors=['#2368ad','#e78c21','#0c927d','#bc4475','#7456a4']
    def plot(name,panels):
        if Image is None:
            im=Canvas((1200,420*len(panels)));d=im
        else:
            im=Image.new('RGB',(1200,420*len(panels)),'white');d=ImageDraw.Draw(im)
        for i,(title,ys) in enumerate(panels):
            top=420*i;left=80;right=1140;bottom=top+340;start=top+60
            xmax=max(max(x) for _,x,y in ys); ymin=min(min(y) for _,x,y in ys);ymax=max(max(y) for _,x,y in ys); span=max(ymax-ymin,.01)
            d.text((left,top+16),title,fill='black');d.line((left,start,left,bottom,right,bottom),fill='#777777',width=2)
            for j in range(5):
                y=start+j*(bottom-start)/4;d.line((left,y,right,y),fill='#dddddd');d.text((10,y),f'{ymax-j*span/4:.2f}',fill='black')
                x=left+j*(right-left)/4;d.text((x,bottom+8),str(int(xmax*j/4)),fill='black')
            for j,(label,xs,values) in enumerate(ys):
                color=colors[j%len(colors)];pts=[(left+(right-left)*x/max(xmax,1),bottom-(bottom-start)*(y-ymin)/span) for x,y in zip(xs,values)]
                if len(pts)>1:d.line(pts,fill=color,width=3)
                for x,y in pts:d.ellipse((x-3,y-3,x+3,y+3),fill=color)
                d.text((left+j*200,bottom+34),label,fill=color)
        im.save(root/name)
    ps=[('last-'+n,[p['cum_update_wall_s'] for p in v],[p['heldout_accept_len'] for p in v]) for n,v in data['levels'].items() if n!='SpeCo']
    ts=[('last-'+n,[p['cum_update_wall_s'] for p in v],[p['heldout_tps_frozen'] for p in v]) for n,v in data['levels'].items() if n!='SpeCo']
    plot('pareto.png',[('Update seconds vs accepted draft tokens',ps),('Update seconds vs frozen tok/s',ts)])
    xs,b,c,s,stop,cross=series(data);plot('net-throughput.png',[(f'Output tokens vs effective tok/s; stop={stop}, projected payback={int(cross) if cross else "none"}',[('Baseline',xs,b),('Continued update',xs,c),('Auto-stop',xs,s)])])


if __name__=='__main__':
    root=Path(sys.argv[1]);plots(root,report(root,Path(sys.argv[2]) if len(sys.argv)>2 else None))
