"""Generate the local report from measured results only."""
from pathlib import Path
import csv, json, hashlib, math, statistics as st
root=Path(__file__).resolve().parent
read=lambda f:json.loads((root/f).read_text())
sha=lambda f:hashlib.sha256((root/f).read_bytes()).hexdigest()
c=read('calibration/report.json')
assert sha('calibration/plan.json')==c['plan']
m=c['metrics'];b=c['bounds']
assert all(m[x]['max_abs_delta']<=1 and m[x]['clipped_frac']<=.05 for x in m if x.startswith('before'))
def row(a,name):
    return f"| {name} | {a['active_tokens']:,} | {a['kl']:.5f} | {a['clipped_frac']:.2%} | {a['max_abs_delta']:.3f} |"
lines=['# One-step policy drift in async PPO','',
'The calibration restored checkpoint 450 and its optimizer state in a disposable session. It recomputed log probabilities before and after one OX2R update from the original pilot. DGAT2 supplied the group previously rejected. The separate sample of 128 decisions covers all eight training targets. No held-out data or new sampling entered calibration.','',
'| Measured batch | Tokens | Estimated KL, nats/token | Outside 0.8–1.2 | Largest absolute log difference |',
'|---|---:|---:|---:|---:|']
for k,name in [('before_DGAT2','DGAT2 at 450'),('after_DGAT2','DGAT2 after one step'),('before_probe','128 decisions at 450'),('after_probe','128 decisions after one step'),('after_OX2R','OX2R after its own update')]:
    lines.append(row(m[k],name))
lines+=['','## Frozen decision rule','',
'PPO uses the original 0.8–1.2 interval and sampled behavior log probabilities. The pilot allows at most one optimizer step of lag. All requests must match the original prompt IDs, output IDs, behavior probabilities, version and seeds. Same-policy responses retain the per-response mean absolute log difference limit of 0.05, maximum of 1.0 and 5% whole-batch ratio outside limit.','',
f"For one-step lag, the batch limits are **{b['kl']:.5f} nats per token** and **{b['clipped_frac']:.2%} of active tokens outside the interval**. Either limit stops the optimizer. For each measure the rule takes twice the largest observed value across the full DGAT2 group and the eight target subsets. The KL limit is bounded to 0.005–0.03 nats and the outside fraction to 5–20%. The bounds are exploratory engineering choices based on one replay. They are not a validated stability guarantee.",'',
'For r equal to the learner probability divided by the behavior probability, the estimate averages r − 1 − log(r) on the sampled tokens. A training batch includes completion tokens with nonzero advantage. This estimates local drift on those tokens, not the divergence of entire trajectories. The fraction outside the ratio interval includes both signs of advantage. The fraction where the clipped term limits the PPO surrogate depends on advantage sign.','',
'## Calibration decisions by training target','',
'| Target | Tokens | Estimated KL, nats/token | Outside 0.8–1.2 | Largest absolute log difference |',
'|---|---:|---:|---:|---:|']
lines+=[row(x,k) for k,x in c['probe']['after'].items()]
lines+=['','[Calibration evidence](calibration/report.json) · [Frozen rule](calibration/plan.json) · [Guard code](drift.py)']
previous=root.parent/'rl_async_450_20261226'/'pilot'/'sessions'/'PRIVATE-train-0'
old=read(previous/'group-01/reject.json')['audits']
diag=read('calibration/sessions/'+c['session'].replace(':','-')+'/after_DGAT2.json')['audits']
matches=[i for i in range(len(diag)-len(old)+1) if [a['tokens'] for a in old]==[a['tokens'] for a in diag[i:i+len(old)]]]
if len(matches)==1:
    i=matches[0];g=diag[i:i+len(old)]
    n=sum(a['tokens'] for a in old)
    p1=sum(round(a['completion_clipped_fraction']*a['tokens']) for a in old)/n
    p2=sum(a['outside'] for a in g)/n
    lines+=['','## Replay of the rejected chunk','',f'The original {len(old)}-response chunk had {p1:.2%} of its {n:,} tokens outside the interval. The matching chunk on replay had {p2:.2%}. Across the whole DGAT2 group, {m["after_DGAT2"]["clipped_frac"]:.2%} of active tokens were outside, and the surrogate was limited by clipping on {m["after_DGAT2"]["surrogate_clipped_frac"]:.2%}. The gradient norm was {c["gradient"]:.6f} on replay and {read(previous/"group-00/metrics.json")["gradient_norm"]:.6f} originally.']
if (root/'pilot/plan.json').is_file():
    p=read('pilot/plan.json')
    assert p['bounds']==b and p['calibration']==sha('calibration/report.json')
    lines+=['','## Fresh pilot','',
    'The pilot starts independently from checkpoint 450 with fresh seeds. Two producers collect up to 16 trajectories concurrently for one optimizer. All eight training environments use the 20% assay allowance. Each group of eight has a separate leave-one-out baseline for elite reward-to-go and the original reasoning-length cost. The optimizer uses native PPO, four gradient calls in flight and the original learning rate of 0.00003. Every two groups the run saves progress.','']
    state=read('pilot/resume.json') if (root/'pilot/resume.json').exists() else {'committed':[]}
    if state['committed']:
        lines+=['| Durable step | Target | Lag | KL | Outside interval | Surrogate clipped | Elite recall | Cutoffs |','|---:|---|---:|---:|---:|---:|---:|---:|']
        for path in state['committed']:
            x=read('pilot/'+path+'/metrics.json')
            vals=f"{x['kl']:.5f} | {x['clipped_frac']:.2%} | {x['surrogate_clipped_frac']:.2%}" if x['signal'] else "– | – | –"
            lines.append(f"| {x['updates']} | {x['target']} | {x['lag']} | {vals} | {x['mean_recall_percent']:.2f}% | {x['cutoffs']} |")
    for f in (root/'pilot/sessions').glob('*/group-*/reject.json'):
        rej=read(f)
        lines+=['',f"**Stopped before stepping** on behavior {rej['behavior']} and learner {rej['learner']}. [Rejection record]({f.relative_to(root)})."]
    if (root/'pilot/verified.json').exists() and (root/'pilot/report.json').exists():
        v=read('pilot/verified.json');r=read('pilot/report.json')
        assert v['hashes']['report.json']==sha('pilot/report.json') and len(r['groups'])==v['groups']==8
        ref=list(csv.DictReader((root.parent/'rl_throughput_450_20261226/updates.csv').open()))
        assert [z['target'] for z in ref[-8:]]==[z['target'] for z in r['groups']]
        prior=8*3600/sum(float(z['wall']) for z in ref[-8:])
        lines+=['',f"Verified {v['rollouts']} rollouts, {r['steps']} optimizer steps and {r['lagged_steps']} lagged steps. Training elite recall averaged {r['macro_training_recall']:.2f}% with {r['cutoffs']} output cutoffs. The pilot used {r['tokens_per_assay']:,.0f} generated tokens per completed new assay.",'',
        f"The pilot achieved {r['updates_per_hour']:.2f} updates/hour, {r['rollouts_per_hour']:.1f} rollouts/hour and {r['assays_per_hour']:.0f} new assays/hour. Collection and optimizer work overlapped for {r['overlap_seconds']:.1f} seconds. The prior eight synchronous updates ran at {prior:.2f} updates/hour. This comparison is historical. Model weights, seeds and server load changed, and committed session timing excludes startup and any discarded attempts. Training recall does not measure generalization.",'','[Verified report](pilot/report.json) · [Checkpoint metadata](pilot/resume.json)']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:13]+lines[-4:]))
