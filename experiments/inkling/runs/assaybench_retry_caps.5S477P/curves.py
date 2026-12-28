"""Build a local comparison of complete, verified paths, using the reference scores."""
from report import read,table_file,write,modes,policies,screens,plan,arms,H
import csv,json,sys
from pathlib import Path

def series():
    rows=list(csv.DictReader(open('verified.csv')))
    if '--final' in sys.argv:
        assert len(rows)==152 and read('status.json')['state']=='Verified'
    bykey={(r['screen'],r['sampler'],r['policy'],r['feedback'],int(r['round'])):r for r in rows}
    curves=[]
    for sid in plan['order']:
        for m in modes:
            for pol in policies:
                for k in range(1,H+1):
                    if not all((sid,m,pol,'shared' if k==1 else fb,k) in bykey for fb in arms):break
                    item=dict(screen=sid,sampler=m,model=pol,round=k)
                    pair={fb:bykey[(sid,m,pol,'shared' if k==1 else fb,k)] for fb in arms}
                    for metric in ['hits','measured','enrichment','recovery_pct']:
                        for fb in arms:item[fb+'_'+metric]=float(pair[fb][metric])
                        item['gain_'+metric]=item['real_'+metric]-item['hidden_'+metric]
                    curves.append(item)
    if '--final' in sys.argv:assert len(curves)==80
    return curves

HTML="""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Using feedback · Inkling 2 Mini</title>
<style>
body{margin:0;background:#f5f7f5;color:#183238;font:16px/1.45 -apple-system,BlinkMacSystemFont,system-ui,sans-serif}
main{max-width:1020px;margin:auto;padding:32px 18px 56px}
header,.tools,.legend{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header,footer{color:#586b70;font-size:14px}h1{letter-spacing:-.035em;font-size:clamp(28px,4.3vw,44px);line-height:1.08;margin:30px 0 12px}
p{max-width:86ch;color:#43595e;margin:12px 0 18px}
a{color:#006359}button{font:inherit;font-size:14px;color:#294449;background:white;border:1px solid #d1dcd7;border-radius:8px;padding:8px 12px;cursor:pointer}button[aria-pressed=true]{background:#153941;color:white;border-color:#153941}
nav{display:flex;flex-wrap:wrap;gap:6px}.legend{font-size:14px;font-weight:600;gap:18px}.legend b{display:inline-block;width:18px;height:4px;vertical-align:middle;margin-right:6px;border-radius:4px}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(375px,100%),1fr));gap:14px}
article{border-radius:12px;background:#fff;border:1px solid #dbe3de;padding:17px 15px 10px}
h2{margin:0;font-size:18px;letter-spacing:-.015em} .charthead{display:flex;justify-content:space-between;align-items:baseline;gap:4px} .charthead small{color:#5a7379}
svg{display:block;width:100%;height:auto;font-size:12px;font-variant-numeric:tabular-nums;overflow:visible} .readout{display:flex;justify-content:space-between;font-size:14px;gap:10px;flex-wrap:wrap;padding:8px 0 6px}
#note{font-size:15px;min-height:22px} .axis{fill:#62757a}footer{margin-top:18px;line-height:1.65} .foot{margin-top:20px}
</style></head>
<body><main><header><span>AssayBench-Loop &nbsp; / &nbsp; Inkling 2 Mini</span><a href="progress.html">View scores and reliability</a></header>
<h1>What changed with feedback?</h1>
<p>Each policy picked 100 symbols per round on two drug-response screens. Both feedback conditions start with the same selections. From the second round onward, one sees the results and the other sees only its past selections.</p>
<div class="tools"><nav aria-label="Chart metric"></nav><div class="legend"><span><b style="background:#2059b4"></b>Base</span><span><b style="background:#ad4a13"></b>PPO 300</span></div></div>
<p id="note"></p><section aria-live="polite"></section>
<p class="foot">One seed schedule per screen. The curves track cumulative outcomes across dependent rounds. An early lead can reflect a particularly successful first batch. The gain views subtract the outcome with results hidden for the same policy.</p>
<footer>Temperature 1 &nbsp; · &nbsp; Effort 0.05 &nbsp; · &nbsp; Filtered uses top-p 0.95 and top-k 20 &nbsp; · &nbsp; Unfiltered disables both filters<br>
<a href="curve-data.csv">Curve data</a> &nbsp; · &nbsp; <a href="equal-counts.csv">Equal-count check</a> &nbsp; · &nbsp; <a href="slot-accounting.csv">Missing slots</a></footer>
</main>
<script>
const series=__CURVES__, cells=__CELLS__, modes=__MODES__;
const options=[
 ['gain_enrichment','Enrichment gain','Enrichment with results shown minus enrichment with results hidden. Above zero favors using feedback.'],
 ['gain_hits','Hit gain','Additional distinct hits found with feedback at the same round. Negative values mean fewer hits.'],
 ['real_hits','Hits','Distinct hits found with feedback. Each trajectory gets 1,000 requested slots.'],
 ['real_recovery_pct','Recovery','Percentage of all known hits recovered with feedback. The screens have different hit counts.'],
 ['real_measured','Valid selections','Distinct in-library selections with feedback. Empty rounds still cost 100 slots.']
];
const lines=[['base','#2059b4','Base'],['rl300','#ad4a13','PPO 300']];
const charts=document.querySelector('section'),nav=document.querySelector('nav');
function show(key,label,note){
  document.querySelector('#note').textContent=note;
  for(let b of nav.children)b.setAttribute('aria-pressed',b.dataset.id===key?'true':'false');
  charts.replaceChildren();
  let values=series.map(r=>r[key]), min=Math.min(0,...values), max=Math.max(0.01,...values), stride=(max-min)/4;
  let pow=Math.pow(10,Math.floor(Math.log10(stride)));
  let step=[1,1.5,2,2.5,3,4,5,8,10].map(a=>a*pow).find(a=>a>=stride);
  let bottom=Math.floor(min/step), top=Math.ceil(max/step);
  let x=k=>50+40*(k-1), y=v=>16+164*(top-v/step)/(top-bottom);
  function fmt(v){return (v>0&&key.startsWith('gain')?'+':'')+(key.includes('enrichment')?v.toFixed(2)+'×':key.includes('pct')?v.toFixed(2)+'%':v.toString());}
  for(let [sid,cell] of cells) for(let [m,sampler] of Object.entries(modes)){
    let a=document.createElement('article'), paths='', last='';
    for(let j=bottom;j<=top;j++){
      let v=j*step,pt=y(v);
      paths+='<line x1="50" y1="'+pt+'" x2="410" y2="'+pt+'" stroke="'+(j===0?'#859c98':'#e2e9e5')+'"/><text x="42" y="'+(pt+4)+'" text-anchor="end" class="axis">'+Number(v.toFixed(3))+'</text>';
    }
    for(let k=1;k<=10;k++)paths+='<text x="'+x(k)+'" y="199" text-anchor="middle" class="axis">'+k+'</text>';
    for(let [pol,col,name] of lines){
      let d=series.filter(r=>r.screen===sid&&r.model===pol&&r.sampler===m);
      if(!d.length)continue;
      let points=d.map(r=>x(r.round)+','+y(r[key])).join(' ');
      paths+='<polyline points="'+points+'" fill="none" stroke="'+col+'" stroke-width="2.6" stroke-linejoin="round"/>';
      for(let r of d)paths+='<circle cx="'+x(r.round)+'" cy="'+y(r[key])+'" r="3.3" fill="'+col+'" stroke="white"><title>'+name+', round '+r.round+' · '+fmt(r[key])+'</title></circle>';
      last+='<strong style="color:'+col+'">'+name+' &nbsp; '+fmt(d.at(-1)[key])+'</strong>';
    }
    a.innerHTML='<div class="charthead"><h2>'+cell+' · '+sampler+'</h2><small>Round 1–10</small></div><div class="readout">'+last+'</div><svg viewBox="0 0 430 210" role="img" aria-label="'+cell+' '+sampler+' '+label+' by round">'+paths+'</svg>';
    charts.appendChild(a);
  }
}
for(let opt of options){const b=document.createElement('button');b.textContent=opt[1];b.dataset.id=opt[0];b.onclick=()=>show(...opt);nav.append(b)}
show(...options[0]);
</script></body></html>"""
data=series()
if data:
    table_file('curve-data.csv',data)
    cells=[(sid,screens[sid]['cell_line']) for sid in plan['order']]
    html=HTML.replace('__CURVES__',json.dumps(data)).replace('__CELLS__',json.dumps(cells)).replace('__MODES__',json.dumps(modes))
    write('comparison.html' if '--final' in sys.argv else 'preview.html',html)
