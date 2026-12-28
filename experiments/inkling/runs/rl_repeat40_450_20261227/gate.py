"""Frozen training diagnostics. No model calls, held-out statistics or intervention."""
from pathlib import Path
import hashlib,json,math
from statistics import mean,median

HERE=Path(__file__).resolve().parent
REF=HERE.parent/'rl_async_guard_450_20261226'/'pilot'
RULE_HASH='c47519af7a0d2543b7cf478b32374b152f5e1f26f5992c5c85c3b328ef0b2cf8'
def read(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def settings():
    assert sha(HERE/'continuation.json')==RULE_HASH
    return read(HERE/'continuation.json')

def summary(reports):
    groups=[g for r in reports for g in r['groups']]
    batches=[p for r in reports for p in r.get('pairs',r['groups'])]
    lagged=[p for p in batches if p['signal'] and p['lag']]
    elapsed=sum(r['committed_session_seconds'] for r in reports)
    norm=[p['gradient_norm'] for p in batches if p['signal']]
    assert all(math.isfinite(x) and x>0 for x in norm)
    n=sum(g['n'] for g in groups)
    assays=sum(g['assays'] for g in groups)
    tokens=sum(g['total_tokens'] for g in groups)
    cutoffs=sum(g['cutoffs'] for g in groups)
    training=sum(p['training_seconds'] for p in batches)
    overlap=sum(r['overlap_seconds'] for r in reports)
    def weighted(field):
        if lagged:
            return sum(p['active_tokens']*p[field] for p in lagged)/sum(p['active_tokens'] for p in lagged)
    return dict(rollouts=n,steps=len(norm),lagged_steps=len(lagged),seconds=elapsed,overlap_seconds=overlap,
        overlap_fraction=overlap/training if training else None,assays=assays,tokens=tokens,cutoffs=cutoffs,
        tokens_per_assay=tokens/assays if assays else None,invalid=sum(g['invalid_actions'] for g in groups),
        cutoff_pct=100*cutoffs/n,training_recall_pct=mean(g['mean_recall_percent'] for g in groups),
        updates_h=len(norm)*3600/elapsed,rollouts_h=n*3600/elapsed,assays_h=assays*3600/elapsed,
        median_grad_norm=median(norm) if norm else None,grad_clipped=sum(x>1 for x in norm),
        kl=weighted('kl'),outside=weighted('clipped_frac'),ppo_limited=weighted('surrogate_clipped_frac'),
        max_lag=max(p['lag'] for p in batches),peak=max(p['session_peak'] for p in batches))

def decide(baseline,trial):
    rule=settings()
    assert baseline['rollouts']==64 and trial['rollouts']==rule['pilot_rollouts']
    checks=dict(concurrency=trial['peak']==32,lag=trial['max_lag']==rule['max_lag'] and trial['lagged_steps']>0,
        speed=trial['assays_h']>baseline['assays_h'],cutoffs=trial['cutoff_pct']<=baseline['cutoff_pct']+rule['max_cutoff_increase_pp'],
        recall=trial['training_recall_pct']>=baseline['training_recall_pct']-rule['max_recall_drop_pp'])
    return dict(accepted=all(checks.values()),checks=checks,baseline=baseline,trial=trial,
        throughput_factor=trial['assays_h']/baseline['assays_h'],rule_hash=RULE_HASH)

def gate():
    rule=settings()
    assert sha(REF/'report.json')==rule['reference_report_sha256']
    baseline=read(REF/'report.json')
    ref=read(REF/'plan.json')
    reports=[]
    cursor=ref['origin']['checkpoint']
    steps=450
    hashes=[]
    for stage in (1,2):
        folder=HERE/f'stage{stage}'
        v=read(folder/'verified.json')
        for f in ('plan.json','resume.json','report.json'):
            assert sha(folder/f)==v['hashes'][f]
        plan=read(folder/'plan.json')
        state=read(folder/'resume.json')
        report=read(folder/'report.json')
        assert not list(folder.rglob('reject.json'))
        assert v['origin']==plan['origin']==cursor and plan['start']==steps
        assert plan['group_seed0']==ref['group_seed0']+64*(stage-1) and plan['group_order']==ref['group_order']
        assert plan['bounds']==ref['bounds'] and plan['rule']==ref['rule']
        assert plan['group_weight']==.5 and plan['groups_per_update']==2
        assert all(sha(HERE/f)==h for f,h in plan['sources'].items())
        assert report['complete'] and len(report['groups'])==v['groups']==8
        assert report['rollouts']==v['rollouts']==64 and len(report['pairs'])==4
        assert report['peak_requests']<=32 and report['max_lag']<=1
        assert v['steps']==report['steps'] and v['lagged']==report['lagged_steps']
        assert report['checkpoint']==v['checkpoint']==state['checkpoint']
        assert [g['target'] for g in report['groups']]==ref['group_order']
        for item in report['groups']+report['pairs']:
            assert item['lag'] in (0,1)
            if item['signal']:
                assert item['clipped_frac']<=(ref['bounds']['clipped_frac'] if item['lag'] else ref['rule']['same_outside_limit'])
                if item['lag']:
                    assert item['kl']<=ref['bounds']['kl']
        steps+=v['steps']
        assert state['updates']==report['updates']==steps
        cursor=report['checkpoint']
        reports.append(report)
        hashes.append(sha(folder/'verified.json'))
    outcome=decide(summary([baseline]),summary(reports))
    return dict(**outcome,origin=cursor,start_update=steps,verified_stages=hashes)
if __name__=='__main__':
    print(json.dumps(gate(),indent=2))
