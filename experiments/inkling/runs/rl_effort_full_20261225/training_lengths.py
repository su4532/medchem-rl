from pathlib import Path
from collections import Counter
import sys,json,statistics as st, gzip
HERE=Path(__file__).resolve().parent
W=HERE.parent
sys.path.insert(0,str(W/'rl_length_pilot_20261225'))
from tail_cost import measure
sys.path.insert(0,str(W/'rl_rorgamma_three_assay_dense_20261209/source'))
from credit import turn_advantages
orig=W/'rl_multitarget20_ppo400_20261223/results'
def read(path):return json.loads(path.read_text())
saved=read(HERE/'paused.json')
sess=orig/'sessions'/saved['checkpoint'].split('/')[2].replace(':','-')
train=read(orig/'selection.json')['training_targets']
assert len(train)==8 and saved['groups']==361
def get(g):
 d=sess/f'group-{g:03d}'
 m=read(d/'metrics.json')
 assert m['group']==g and m['target']==train[(g-1)%8]
 scores=[]; lanes=[]
 for i in range(8):
  k=d/f'sample-{i:02d}'
  ep=read(k/'result.json')
  lane=[]
  for t in range(ep['turns']):
   with gzip.open(k/f'turn-{t:03d}.json.gz') as f:r=json.load(f)
   assert r['seed']==ep['seed'] and r['turn']==t
   lane.append(measure(r))
  assert sum(z['generated'] for z in lane)==ep['output_tokens']
  assert sum(z['cutoff'] for z in lane)==int(ep['termination']=='output_limit')
  scores.append(ep);lanes.append(lane)
 vals,c=turn_advantages(scores,lanes)
 assert c==read(d/'credit.json')
 assert any(v!=0 for l in vals for v in l)==m['signal']
 for lane,v in zip(lanes,vals):
  for z,a in zip(lane,v,strict=True):z['advantage']=a
 return dict(group=g,target=m['target'],updates=m['updates'],start=m['updates']-int(m['signal']),
      episodes=[dict(turns=l,recall=e['elite_recall_percent'],used=e['new_assays'],budget=e['total_budget']-1)
                  for e,l in zip(scores,lanes,strict=True)])
def metrics(groups):
 episodes=[e for g in groups for e in g['episodes']]
 turns=[r for e in episodes for r in e['turns']]
 cuts=[r for r in turns if r['cutoff']]
 long=[r for r in turns if r['reasoning']>12288]
 valid=[r for r in turns if r['committed']]
 def signs(rows):return dict(Counter(('zero' if x['advantage']==0 else 'negative' if x['advantage']<0 else 'positive') for x in rows))
 return dict(rollouts=len(episodes),turns=len(turns),reasoning_mean=st.mean(r['reasoning'] for r in turns),
    reasoning_median=st.median(r['reasoning'] for r in turns),accepted_reasoning_mean=st.mean(r['reasoning'] for r in valid),
    p90=st.quantiles([r['reasoning'] for r in turns],n=10)[8],generated_mean=st.mean(r['generated'] for r in turns),
    output_per_rollout=sum(r['generated'] for r in turns)/len(episodes),cutoffs=len(cuts),above_12288=len(long),
    cutoff_signs=signs(cuts),long_valid_signs=signs([r for r in long if r['committed']]),
    mean_lost_if_cut=st.mean(e['budget']-e['used'] for e in episodes if e['turns'][-1]['cutoff']) if cuts else 0,
    recall=st.mean(e['recall'] for e in episodes))
out=[]
for start in (338,309,285,229,1):
 gs=[get(g) for g in range(start,start+24)]
 assert set(Counter(g['target'] for g in gs).values())=={3}
 row=dict(groups=[start,start+23],updates=[gs[0]['start'],gs[-1]['updates']],summary=metrics(gs),
          by_target={t:metrics([g for g in gs if g['target']==t]) for t in train})
 print(start,json.dumps(row['summary']),flush=True)
 out.append(row)
 (HERE/'training_lengths.json').write_text(json.dumps(out,indent=2))
