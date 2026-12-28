from pathlib import Path
import csv,json,math,sys,statistics
def show(T):
 with open(T+'/rounds.csv') as f:
  rec=list(csv.DictReader(f))
 assert len(rec)==40
 label={'base':'Base','rl300':'Update 300'}
 def choose(arm,fb):return [x for x in rec if x['model']==arm and x['feedback']==fb]
 cells={(a,b): choose(a,b) for a in label for b in ('real','hidden')}
 lines=['<table><thead><tr><th>Policy</th><th>Results</th><th>Hits / 216</th><th>Recall</th><th>Enrichment</th><th>Measured / 1,000</th><th>Cutoffs</th><th>Unknown</th><th>Unfilled</th></tr></thead><tbody>']
 dots=[]
 x=lambda i:50+66*i
 m=math.ceil((max(int(r['cumulative_hits']) for r in rec)+1)/10)*10
 y=lambda f:207-174*f/m
 for i in range(0,m+1,10 if m<=70 else 20):
  dots.append(f'<path stroke="#d8e5e2" d="M50 {y(i)}h660"/><text x="40" y="{y(i)+4}" text-anchor="end">{i}</text>')
 for i in range(0,11):
  dots.append(f'<text x="{x(i)}" y="226" text-anchor="middle">{i}</text>')
 dots.append('<text x="50" y="17">Cumulative hits</text><text x="380" y="248" text-anchor="middle">Round</text>')
 diff={}
 for (a,b),rows in cells.items():
  assert len(rows)==10
  z=rows[-1]
  trunc=sum(r['stop']=='length' for r in rows)
  c='#6545a0' if a=='base' else '#00726a'
  dash='stroke-dasharray="7 5"' if b=='hidden' else ''
  pts=' '.join([f'{x(0)},{y(0)}']+[f'{x(i+1)},{y(int(r["cumulative_hits"]))}'for i,r in enumerate(rows)])
  dots.append(f'<polyline fill="none" stroke="{c}" stroke-width="2.6" {dash} points="{pts}"/>')
  for i,r in enumerate(rows):
   if r['stop']=='length':
    dots.append(f'<circle r="4" cx="{x(i+1)}" cy="{y(int(r["cumulative_hits"]))}" stroke="{c}" stroke-width="2" fill="white"/>')
  tag="Revealed" if b=='real' else 'Withheld'
  if b=='hidden':diff[a]=int(cells[a,'real'][-1]['cumulative_hits'])-int(z['cumulative_hits'])
  lines.append(f'<tr><td style="color:{c}">{label[a]}</td><td>{tag}</td><td>{z["cumulative_hits"]}</td><td>{float(z["recovery_pct"]):.1f}%</td><td>{float(z["enrichment"]):.2f}×</td><td>{z["cumulative_measured"]}</td><td>{trunc}</td><td>{z["unknown"]}</td><td>{z["cumulative_unfilled"]}</td></tr>')
 lines.append('</tbody></table>')
 lines.append('<svg role="img" aria-label="Cumulative screen hits after each round" viewBox="0 0 754 260">'+''.join(dots)+'</svg>')
 lines.append(f'<p>With results revealed, base found {diff["base"]:+} hits relative to its withheld run. Update 300 found {diff["rl300"]:+}. The difference in those gains is {diff["rl300"]-diff["base"]:+} hits. <a href="{T}/rounds.csv">Round data</a></p>')
 print(T,'deltas',diff, 'diff',diff['rl300']-diff['base'])
 return ''.join(lines)
head="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AssayBench-Loop · acquisition pilot</title>
<style>*{box-sizing:border-box}body{max-width:950px;padding:3%;margin:auto;font:16px/1.55 system-ui;color:#213444;background:#f5f8f7}h1,h2{letter-spacing:-.03em;line-height:1.18}h1{font-size:32px}h2{font-size:23px}section{background:white;border:1px solid #d4e3e3;border-radius:14px;padding:2% 3%;margin:18px 0;overflow:auto}table{font-size:14px;width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse}th,td{padding:7px;text-align:right;border-bottom:1px solid #d2dede}td:first-child,th:first-child{text-align:left;font-weight:bold;white-space:nowrap}svg{font:13px system-ui;fill:#375361;display:block;margin:20px auto 0;width:100%;min-width:530px;max-width:775px}a{color:#00726a}small{color:#43606a}p{margin:9px 0}</style>
<small>INKLING 2 MINI &nbsp; / &nbsp; ACQUISITION PILOT &nbsp; / &nbsp; SCREEN 1985</small>
<h1>Can the model use feedback on a new task?</h1><p><strong>Inconclusive.</strong> Reasoning frequently exhausted the response budget. Direct answers included repeated, unrecognized and excess entries. Differences in completed selections make the observed gains hard to interpret.</p>
<p>One historical human-cell drug-response screen, one run per condition. Each model chose up to 100 genes each round for 10 rounds. Its first batch was shared across both feedback conditions. Only the revealed arm saw hit labels and missing measurements for previous choices. This exploratory pilot cannot establish generalization or statistical significance.</p>
<p><b style="color:#6545a0">Purple shows base</b> and <b style="color:#00726a">green shows update 300</b>. Solid lines show revealed feedback, dashed lines show withheld feedback, and hollow circles mark a response cut off before a complete submission.</p>"""
foot="""<h2>How to interpret these scores</h2><p>There were 216 labeled hits among 18,873 measured genes. Recall counts distinct recovered hits over 216. Enrichment divides hits by the number expected from random selection under the effective budget. The scoring code forgives recognized symbols missing from this library. Invalid symbols, duplicates and empty slots consume budget. We matched symbols exactly after conversion to uppercase. No second attempt was given for a truncated round. Earlier discoveries still count.</p>
<p>These are custom Inkling prompts on the first listed test screen in the AssayLoop manifest. The custom prompts required a single comma-separated final message. If the model returned multiple final messages, the round received no selections. Only the first 100 positions of overlong lists were eligible. Unknown counts symbols outside both the assay and the approved symbol set. Unfilled counts empty positions including repeats and output failures. The run used temperature 1, an 8,192-token response limit, and matched sampling seeds. Each policy followed its own choices after the common first round within that model. Differences in the number of usable submissions can dominate the score. An advantage from revealed feedback would need replication across independent screens.</p>
<p>Scores were checked against the <a href="https://pypi.org/project/assaybench/0.2.1/">AssayBench 0.2.1</a> sequential metrics. <a href="https://genentech.github.io/AssayLoop/">Benchmark</a> · <a href="https://huggingface.co/datasets/Genentech/assaybench">Data</a></p></html>"""
html=head+'<section><h2>Reasoning effort 0.05</h2>'+show('transfer')+'</section><section><h2>Direct answer</h2><p>Added after observing truncations. Effort was zero, and the prompt ended at the assistant text marker. No selections were supplied.</p>'+show('direct')+'</section>'+foot
Path('AssayBench.html').write_text(html)
