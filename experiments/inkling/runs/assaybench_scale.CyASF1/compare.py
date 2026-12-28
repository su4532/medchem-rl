"""Descriptive paired screen-level summary. Requires reference verification."""
from pathlib import Path
import json,csv,statistics,random,math
from report import root,read,table_file,write,plan,screens
s=read('status.json')
assert s['state']=='Verified' and len(s['trajectories'])==52
bykey={(r['screen'],r['model'],r['feedback']):r for r in s['trajectories']}
matched={(r['screen'],r['sampler']):r for r in csv.DictReader(open('equal-counts.csv'))}
rows=[]
def avg(x):return statistics.mean(x)
for sid in plan['order']:
 def score(name,fb,metric):return bykey[sid,name,fb][metric]
 a=dict(screen=sid,cell_line=screens[sid]['cell_line'],sample='pilot' if sid in {'U_1736_dec','2462'} else 'new')
 for metric in ['enrichment','recovery_pct','hits','measured']:
  for name in ['base','rl300']:
   for fb in ['real','hidden']:a[name+'_'+fb+'_'+metric]=score(name,fb,metric)
   a[name+'_gain_'+metric]=score(name,'real',metric)-score(name,'hidden',metric)
  for fb in ['real','hidden','gain']:
   a['diff_'+fb+'_'+metric]=a['rl300_'+fb+'_'+metric]-a['base_'+fb+'_'+metric]
 m=matched[sid,'unrestricted']
 n=int(m['first_n'])
 a['matched_count']=n
 for pol in ['base','rl300']:
  a[pol+'_matched_gain_ef']=int(m[pol+'_gain'])*screens[sid]['num_genes']/(n*screens[sid]['num_hits']) if n else None
 a['diff_matched_gain_ef']=a['rl300_matched_gain_ef']-a['base_matched_gain_ef']
 rows.append(a)
table_file('screen-comparison.csv',rows)
aggregate=[]
for label,data in [('new',[a for a in rows if a['sample']=='new']),('all',rows)]:
 result=dict(panel=label,n=len(data))
 for k in list(rows[0])[3:]:result[k]=avg(a[k] for a in data)
 diffs=[a['diff_gain_enrichment'] for a in data]
 result['ppo_higher_feedback_gain']=sum(x>0 for x in diffs)
 rng=random.Random(63199)
 samples=sorted(sum(rng.choices(diffs,k=len(data)))/len(data) for i in range(20000))
 result['exploratory_bootstrap_low']=samples[500]
 result['exploratory_bootstrap_high']=samples[19499]
 aggregate.append(result)
 print(label,{k:round(v,4) for k,v in result.items() if k in ['base_real_recovery_pct','rl300_real_recovery_pct','base_real_enrichment','rl300_real_enrichment','base_gain_enrichment','rl300_gain_enrichment','diff_gain_enrichment','diff_matched_gain_ef','exploratory_bootstrap_low','exploratory_bootstrap_high','ppo_higher_feedback_gain']})
table_file('panel-comparison.csv',aggregate)
