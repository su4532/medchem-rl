"""Publish a local view of the expanded subset. No network or model calls."""
import csv, fcntl, io, json, os, sys, time
from datetime import datetime
from html import escape
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
os.chdir(root)
def read(name):
    return json.loads(Path(name).read_text())
plan=read('plan.json')
screens=read('screens.json')
modes={'unrestricted':'Unfiltered'}
policies={'base':'Base', 'rl300':'PPO 300'}
arms={'real':'Shown','hidden':'Hidden'}
N=plan['request_count']
H=plan['rounds']

def write(path, text):
    tmp=Path(f'{path}.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(path)

def table_file(path, rows):
    if not rows: return
    stream=io.StringIO()
    writer=csv.DictWriter(stream,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    write(path,stream.getvalue())

def active():
    try:
        os.kill(int(Path('worker.pid').read_text()),0)
        return True
    except (FileNotFoundError,ProcessLookupError):return False

def metrics(items):
    return dict(decisions=len(items), usable=sum(d['measured']>0 for d in items),
        measured=sum(d['measured'] for d in items), full=sum(d['measured']==100 for d in items),
        retries=sum(len(d['attempts'])==2 for d in items),
        rescued=sum(len(d['attempts'])==2 and d['measured']>0 for d in items),
        final_cutoffs=sum(d['attempts'][-1]['stop']=='length' for d in items),
        tokens=sum(t['tokens'] for d in items for t in d['attempts']))

def snapshot():
    decisions={}
    for f in Path('results').glob('*/*/*/*/*/decision.json'):
        d=read(f)
        key=(d['screen'],d['mode'],d['model'],d['arm'],d['turn'])
        assert key not in decisions
        decisions[key]=d
    by_mode={mode:metrics([d for d in decisions.values() if d['mode']==mode]) for mode in modes}
    paired_keys={key[:1]+key[2:] for key in decisions if all((key[0],m,*key[2:]) in decisions for m in modes)}
    paired={m:metrics([decisions[(s,m,*rest)] for s,*rest in sorted(paired_keys)]) for m in modes}
    trajectories=[]
    contrasts=[]
    for sid in plan['order']:
        for mode in modes:
            lifts={}
            for model in policies:
                pair={}
                for arm in arms:
                    path=[]
                    for k in range(1,H+1):
                        d=decisions.get((sid,mode,model,'shared' if k==1 else arm,k))
                        if d is None:break
                        path.append(d)
                    score=path[-1]['summary'] if path else {}
                    if len(path)==H:pair[arm]=score
                    trajectories.append(dict(screen=sid,mode=mode,model=model,feedback=arm,
                       rounds=len(path),usable=sum(x['measured']>0 for x in path),
                       measured=score.get('measured',0),hits=score.get('hits',0),
                       total_hits=screens[sid]['num_hits'],recovery_pct=score.get('recovery_pct'),
                       enrichment=score.get('enrichment')))
                if len(pair)==2:
                    lifts[model]={name:pair['real'][name]-pair['hidden'][name] for name in ('enrichment','hits','recovery_pct')}
            if len(lifts)==2:
                row={'screen':sid,'mode':mode}
                for metric in lifts['base']:
                    for policy in policies:row[policy+'_'+metric]=lifts[policy][metric]
                    row['diff_'+metric]=lifts['rl300'][metric]-lifts['base'][metric]
                contrasts.append(row)
    macro=[]
    for mode in modes:
        complete=[r for r in contrasts if r['mode']==mode]
        if len(complete)==len(screens):
            macro.append(dict(screen='mean',mode=mode,**{k:mean(r[k] for r in complete)
                         for k in complete[0] if k not in ['screen','mode']}))
    fresh=[r for r in contrasts if r['screen'] not in ('U_1736_dec','2462')]
    fresh_summary=None
    if len(fresh)==11:
        fresh_summary={key:mean(r[key] for r in fresh) for key in fresh[0] if key not in ('screen','mode')}
    all_metrics=metrics(list(decisions.values()))
    complete=sum(x['rounds']==H for x in trajectories)
    verified=(Path('verification.log').exists() and 'Independent reference verification 494 distinct decisions'
              in Path('verification.log').read_text() and Path('replay.log').exists()
              and 'All 52 trajectories complete.' in Path('replay.log').read_text())
    if verified:
        assert len(decisions)==N and complete==52 and len(macro)==1 and len(paired_keys)==494
        assert len(list(csv.DictReader(open('verified.csv'))))==N
    if '--final' in sys.argv:assert verified
    state=('Verified' if verified else 'Paused' if Path('STOP').exists() else 'Interrupted' if not active()
           else 'Verifying' if len(decisions)==N else 'Running')
    return dict(state=state,updated=datetime.now().astimezone().isoformat(timespec='seconds'),
                total=N,completed_trajectories=complete,all=all_metrics,by_sampler=by_mode,
                new_summary=fresh_summary,trajectories=trajectories,comparisons=contrasts+macro)

def table(headers,body):
    return ('<div class="scroll"><table><thead><tr>'+''.join(f'<th>{escape(x)}</th>' for x in headers)
          +'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in body)
          +'</tbody></table></div>')

def page(s):
    a=s['all']
    refresh='<meta http-equiv="refresh" content="20">' if s['state'] in ('Running','Verifying') else ''
    p=100*a['decisions']/N
    blocks=[f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">{refresh}
<title>AssayBench · Paired evaluation</title>
<style>
*{{box-sizing:border-box}} body{{background:#f7f8f6;color:#182d33;font:16px/1.5 -apple-system,system-ui,sans-serif;margin:0}}
main{{max-width:1050px;margin:auto;padding:32px 20px}}header{{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px;color:#52646a;font-size:14px}}
h1{{font-size:clamp(28px,4vw,42px);line-height:1.1;margin:24px 0 10px;letter-spacing:-.035em}}h2{{font-size:21px;margin:32px 0 10px}}
p{{max-width:82ch;color:#41575e;margin:10px 0}}.track{{height:8px;background:#dce6e3;border-radius:5px;overflow:hidden;margin-top:18px}}
.track div{{background:#007567;height:100%;width:{p:.2f}%}}.scroll{{overflow:auto;background:white;border:1px solid #dce3e0;border-radius:10px}}
table{{font-size:14px;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}}
td,th{{padding:10px 12px;text-align:right;border-bottom:1px solid #e6ece8}}th{{background:#eaf0ec;font-weight:600}}
td:first-child,th:first-child{{text-align:left}} tr:last-child td{{border:0}}strong,a{{color:#006357}}b{{font-weight:650}}
tr:hover td{{background:#f0f6f4}}.detail{{font-size:14px}}.tag{{color:#006357;font-weight:650}} footer{{margin-top:24px;font-size:14px}}
</style></head><body><main>
<header><span>AssayBench-Loop &nbsp; / &nbsp; Inkling 2 Mini</span><span><span class="tag">{s['state']}</span> &nbsp; {s['updated']}</span></header>
<h1>Does feedback improve selection?</h1>
<p>13 of 20 screens, excluding seven viral endpoints. Each trajectory gets 10 rounds of 100 slots. Base Inkling and PPO update 300 each run with results shown and hidden.</p>
<div class="track"><div></div></div><p><strong>{a['decisions']} of {N}</strong> distinct decisions scored &nbsp; · &nbsp; {a['usable']} usable &nbsp; · &nbsp; {s['completed_trajectories']} of 52 trajectories complete</p>
<h2>Sampling reliability with the expanded retry rule</h2>"""]
    blocks.append(table(['Sampler','Scored','Usable','Full 100','Retries','Rescued','Final cutoffs','Output tokens'],
        [[modes[m],f"{r['decisions']}/494",r['usable'],r['full'],r['retries'],r['rescued'],r['final_cutoffs'],f"{r['tokens']:,}"] for m,r in s['by_sampler'].items()]))
    blocks.append('<p class="detail">Usable means at least one new in-library selection. The initial batch is shared across feedback conditions. If the token limit is reached before the answer begins, the model gets one fresh draw with a different seed. Empty responses spend their slots.</p>')
    blocks.append('<p class="detail">The two earlier screens contribute 76 cached decisions. All other screens use fresh samples. A full comparison requires four completed trajectories.</p>')
    mi=root.parent/'minos_pilot.Sn5Jk2'
    if mi.exists():
        queue=read(mi/'queue.json') if (mi/'queue.json').exists() else {}
        if queue and queue['state'] not in ('Verified','Interrupted, inspect worker.log'):
            blocks[0]=blocks[0].replace('</title>','</title>'+('' if refresh else '<meta http-equiv="refresh" content="20">'))
        rows=[]
        for pol,name in [('base','Base'),('ppo300','PPO 300')]:
            f=mi/pol/'progress.json'
            if not f.exists():continue
            z=read(f)
            rows.append([name,z['phase'],z['turn'],str(z['tested'])+'/100',str(z['searches'])+'/200',f"{z['starting']:.3f}",f"{z['best']:.3f}",f"{z['score']:.3f}"])
        if not rows and queue:
            blocks.append('<h2>MINOS · BRD4 seeded pilot</h2><p>'+escape(queue['state'])+'</p><p class="detail">The two 20-minute clocks start with the first model requests. Waiting for a Tinker client uses no evaluation time.</p>')
        if rows:
            blocks.append('<h2>MINOS · BRD4 seeded pilot</h2>')
            blocks.append(table(['Policy','State','Turn','Tests','Searches','Starting best','Best hit','Reward'],rows))
            label='Verified' if (mi/'DONE').exists() else 'Pending verification'
            blocks.append(f'<p class="detail">{label} · One shared starting set of five hits. Reward measures the fraction of the gap to the best confirmed score recovered. This pilot is separate from AssayBench.</p>')
            if (mi/'format_feedback/DONE').exists():
                diag=read(mi/'format_feedback/ppo300/progress.json')
                blocks.append(f"""<p class="detail"><strong>Separate format correction check</strong> · The original PPO run ended on a malformed call at turn 16. After a generic error message, PPO continued under its original clock and reached {diag['tested']}/100 tests and {diag['score']:.2%} reward. This is a continuation of the same run. <a href="../minos_pilot.Sn5Jk2/README.md">Protocol and results</a></p>""")
    if s['new_summary']:
        blocks.append(f"""<h2>11 newly sampled screens</h2><p>Mean PPO minus base feedback gain in enrichment <strong>{s['new_summary']['diff_enrichment']:+.3f}×</strong></p>""")
    blocks.append('<h2>Feedback effect on enrichment</h2>')
    if s['comparisons']:
        blocks.append(table(['Screen','Sampler','Base gain','PPO gain','PPO minus base'],
            [[screens[r['screen']]['cell_line']+' · '+r['screen'] if r['screen']!='mean' else 'Mean',modes[r['mode']],
              *[f"{r[m+'_enrichment']:+.2f}×" for m in ('base','rl300','diff')]] for r in s['comparisons']]))
    else:blocks.append('<p>Each comparison appears once both policies finish all 10 rounds with results shown and hidden on that screen.</p>')
    blocks.append('<p class="detail">Gain is enrichment with feedback minus enrichment with results hidden. Positive values in the last column mean PPO gained more from feedback. The mean weights the screens equally. The mean appears after all 13 screens complete. Multiple screens use the same cell line.</p>')
    blocks.append('<h2>Trajectories</h2>')
    rows=[]
    for r in s['trajectories']:
        k=r['rounds']
        scores=[r['usable'],r['measured'],f"{r['hits']}/{r['total_hits']}",f"{r['recovery_pct']:.2f}%",f"{r['enrichment']:.2f}×"] if k else ['—']*5
        rows.append([screens[r['screen']]['cell_line']+' · '+r['screen'],modes[r['mode']],policies[r['model']],arms[r['feedback']],f'{k}/10',*scores])
    blocks.append(table(['Screen','Sampler','Policy','Results','Rounds','Usable','Measured','Hits','Recovery','Enrichment'],rows))
    blocks.append("""<p class="detail">Partial scores change as rounds finish. Recovery is the fraction of all hits on the screen found so far. Enrichment compares the observed yield to uniform selection under AssayBench scoring. Avoid comparing trajectories at different rounds.</p>
<p class="detail">Both sampling filters are disabled. Temperature is 1 and effort is 0.05 throughout.</p>
<footer><a href="results.md">AssayBench findings</a> &nbsp; · &nbsp; <a href="summary.csv">Trajectory data</a> &nbsp; · &nbsp; <a href="plan.json">Run plan</a> &nbsp; · &nbsp; <a href="status.json">Snapshot</a></footer></main></body></html>""")
    if s['state']=='Verified':
        blocks.insert(1,'<p><a href="effects.csv">Download feedback effects</a></p>')
    return ''.join(blocks)

def publish():
    with open('publish.lock','a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        s=snapshot()
        table_file('summary.csv',s['trajectories'])
        table_file('effects.csv',s['comparisons'])
        write('progress.html',page(s))
        write('status.json',json.dumps(s,indent=2,allow_nan=False)+'\n')
        return s
if __name__=='__main__':
    if '--final' in sys.argv:
        import subprocess
        for command in ('check_counts.py','shortfalls.py'):
            subprocess.run([sys.executable,'-B',command,'--final'],check=True)
    if '--watch' in sys.argv:
        lock=open('watch.lock','a')
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=publish()['state']
            if state not in ('Running','Verifying'):break
            time.sleep(12)
    else:
        s=publish()
        if '--final' in sys.argv:
            for command in ('validate_analysis.py','verify_origin.py'):
                subprocess.run([sys.executable,'-B',command,'--final'],check=True)
        print(s['state'],s['all'])
