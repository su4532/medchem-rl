"""Upper bound diagnostics on frozen token paths. Does not perform or score a new evaluation."""
import csv, statistics
from tml_renderers import renderers
from audit import D,load
tk=renderers.Inkling2(effort=.05).tokenizer
calls=list(csv.DictReader(open('calls.csv')))
seqs=[]
for r in calls:
    if r['protocol']!='genentech':continue
    path=D/'genentech'/r['policy']/r['feedback']/('%02d-sample.json.gz'%int(r['round']))
    ids=load(path)['sequences'][0]['tokens']
    marker='<|message_model|><|content_text|>'
    markers=[i for i,t in enumerate(ids) if t>=199999 and tk.decode(ids[i:i+2])==marker]
    assert len(markers)==int(r['stop']=='stop')
    assert tk.decode(ids[:2])=='<|message_model|><|content_thinking|>'
    if not markers:assert [j for j,t in enumerate(ids) if t>=199999]==[0,1]
    seqs.append(dict(policy=r['policy'],feedback=r['feedback'],turn=int(r['round']),new_tokens=len(ids),first_256_flag=int(r['flag256_at']),before_answer=markers[0] if markers else len(ids),answer_including_markers=len(ids)-markers[0] if markers else 0))
with open('answer_lengths.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=seqs[0].keys())
    w.writeheader()
    w.writerows(seqs)
sizes=[s['answer_including_markers'] for s in seqs if s['answer_including_markers']]
print('final block including markers',len(sizes),min(sizes),statistics.median(sizes),max(sizes))
print('number above 20,480 by stop',sum(s['new_tokens']>20480 and s['answer_including_markers']>0 for s in seqs))
print('hypothetical stopping at the first 256 trigger on these fixed paths, excluding retries')
for step in [1,256,1024,2048,4096,8192]:
    avoid=sum(32768-((s['first_256_flag']+step-1)//step)*step for s in seqs if s['first_256_flag'])
    print(step,avoid,round(100*avoid/sum(s['new_tokens'] for s in seqs),2))
