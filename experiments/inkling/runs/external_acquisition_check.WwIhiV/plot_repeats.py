import csv,html
from pathlib import Path
allrows=list(csv.DictReader(open('exact-runs.csv')))
def num(r,k):return int(r[k])
def one(exp,label,cap):
 sub=[r for r in allrows if r['experiment']==exp]
 if not sub:return ''
 misses=[r for r in sub if num(r,'cutoff')]
 cycles=[r for r in misses if num(r,'ends_at_cap')]
 s=[f'<section><h2>{label}</h2><p>Output limit of {cap:,} tokens. {len(misses)} cutoffs across {len(sub)} unique responses. {len(cycles)} ended in a short, exact loop.</p>']
 for tag,name in [('base','Base'),('rl300','Update 300')]:
  group=[r for r in sub if r['model']==tag]
  failed=[r for r in group if num(r,'cutoff')]
  completed=[r for r in group if not num(r,'cutoff')]
  s.append(f'<h3>{name}</h3><p class="sub">{len(completed)} completed, {len(failed)} cut off, {sum(num(r,"exact_run") for r in completed)} completed with a loop.</p>')
  for c in failed:
   ar={'real':'Revealed','hidden':'Withheld','shared':'First choice'}[c['feedback']]
   rnd=num(c,'round')
   first,last=num(c,'first_token'),num(c,'last_token')
   p,rep=num(c,'period'),num(c,'full_repeats')
   a=num(c,'span')
   pct=100*num(c,'repeated_16_windows')/num(c,'all_16_windows')
   txt=(f'{p}-token block × {rep:,}' if p else 'No short exact loop')
   span=(f'Loop from token {first:,} to {last:,} ({a:,} tokens). ' if p else '')
   start=max(0,(first-1)/cap*100)
   s.append(f'<details><summary><strong>{ar} · Round {rnd}</strong><div class="track"><div style="left:{start:.4f}%;width:{100*a/cap:.4f}%"></div></div><b>{txt}</b></summary><p>{span}{pct:.2f}% of 16-token windows were exact repeats anywhere earlier in the same response. {int(c["repeated_16_windows"]):,} repeated windows out of {int(c["all_16_windows"]):,}.</p></details>')
 s.append('</section>')
 return ''.join(s)
s="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Inkling · Repeated tokens</title>
<style>body{font:16px/1.5 system-ui;color:#153746;background:#f5f7f6;max-width:950px;margin:auto;padding:4%}h1,h2,h3{letter-spacing:-.035em;margin:8px 0;line-height:1.13}h1{font-size:clamp(26px,4vw,40px)}h3{margin:21px 0 0}p{margin:6px 0 12px}.sub,small{font-size:14px;color:#486777}section{margin:20px auto;padding:24px;background:white;border-radius:15px;border:1px solid #dae1df}summary{cursor:pointer;display:grid;grid-template-columns:172px 1fr 202px;gap:12px;border-top:1px solid #d0dede;align-items:center;padding:9px 0;font-size:14px}summary:hover{background:#f5f8f9}.track{background:#d2e2e7;position:relative;border-radius:4px;overflow:hidden;height:19px}.track div{position:absolute;top:0;bottom:0;background:#b64a22}b{font-size:14px;text-align:right}details p{font-size:14px;padding:0 5px 5px}code{font-size:15px}a{color:#006b68}@media(max-width:710px){summary{grid-template-columns:1fr 1fr;gap:6px}.track{grid-row:2;grid-column:1/3}section{padding:13px}b,summary{font-size:12px}}</style>
<small>ASSAYBENCH-LOOP · SCREEN 1985</small>
<h1>What repeated before the cutoff?</h1>
<p>In base Inkling’s sixth round with labels withheld, the same five tokens spelling <code>FABP?</code> plus whitespace repeated 5,351 times in succession. This accounts for the final 26,755 tokens of a 32,768-token response. The model never began the final answer.</p>
<p>Each bar represents a cutoff response. <strong style="color:#b64a22">Orange</strong> marks the longest uninterrupted exact loop. Blue-gray covers the rest of the response. Select a row for token positions and the broader repetition measure. Each section uses its own token scale.</p>"""
s+=one('genentech','Genentech prompt',32768)+one('transfer','Original pilot',8192)+one('direct','Direct answers',8192)
s+="""<h3>How the check works</h3><p>We compared generated token IDs with earlier IDs at every offset from 1 to 64 tokens. A flag requires at least eight consecutive repeats and a span of at least 128 tokens. These thresholds are exploratory. A partial final copy can contribute to span length. Counts show complete copies. The check misses longer cycles and approximate paraphrases.</p>
<p>The separate 16-token statistic counts each sliding window that occurred at least once earlier. It can include copied lists and repeated formatting, even without an uninterrupted loop. No inference about the model architecture follows from either test. The first call per model was shared across feedback arms and counted once.</p>
<p><a href="exact-runs.csv">Per-response counts</a> · <a href="exact_runs.py">Detection code</a> · <a href="comparison.html">Scores by round</a></p></html>"""
Path('repetition.html').write_text(s)
