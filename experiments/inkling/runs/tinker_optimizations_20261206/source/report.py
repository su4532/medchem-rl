"""Combine measured results using the tolerances saved before GPU comparisons."""
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from benchmark import ROOT,read,save,compare_adapter,sha


def paired_timing(rows,reference,candidate):
    repeats=sorted({r['repeat'] for r in rows})
    pairs=[{r['arm']:r['seconds'] for r in rows if r['repeat']==i} for i in repeats]
    ratios=np.array([p[reference]/p[candidate] for p in pairs])
    rng=np.random.default_rng(20261206)
    samples=ratios[rng.integers(0,len(ratios),(10000,len(ratios)))]
    low,high=np.quantile(np.median(samples,axis=1),[.025,.975])
    return dict(paired_speedups=ratios.tolist(),paired_median_speedup=float(np.median(ratios)),
                descriptive_bootstrap95=[float(low),float(high)],wins=int(sum(ratios>1)),trials=len(ratios),
                faster_gate=bool(np.median(ratios)>=1.15 and low>1.),
                caveat='Four paired trials; descriptive bootstrap over trial pairs, not a guarantee under other service loads.')


def audit_collection():
    rows=[]
    for repeat in range(4):
        a=read(ROOT/'collection'/f'{repeat}-existing_gather.json')['responses']
        b=read(ROOT/'collection'/f'{repeat}-producer_consumer.json')['responses']
        assert len(a)==len(b)==8
        for index,(x,y) in enumerate(zip(a,b,strict=True)):
            assert len(x['sequences'])==len(y['sequences'])==1
            x=x['sequences'][0];y=y['sequences'][0]
            left=np.asarray(x['logprobs_np']);right=np.asarray(y['logprobs_np'])
            assert left.shape==right.shape and len(left)==len(x['tokens_np'])
            assert np.isfinite(left).all() and np.isfinite(right).all()
            rows.append(dict(repeat=repeat,request=index,identical_tokens=x['tokens_np']==y['tokens_np'],
                             identical_stop=x['stop_reason']==y['stop_reason'],logprob_max_abs=float(np.max(np.abs(left-right)))))
    result=dict(pass_all=all(x['identical_tokens'] and x['identical_stop'] and x['logprob_max_abs']==0 for x in rows),comparisons=rows)
    save(ROOT/'collection/numerical-audit.json',result)
    return result


def main():
    torch.set_num_threads(2)
    plan=read(ROOT/'plan.json');numeric=read(ROOT/'numerical/report.json')
    full=read(ROOT/'full-update/report.json');rollback=read(ROOT/'rollback/report.json')
    repeat=read(ROOT/'reproducibility/report.json');timing=read(ROOT/'timing/report.json');collection=read(ROOT/'collection/report.json')
    speed={name:paired_timing(timing['measurements'],a,b) for name,a,b in [
        ('native_vs_callback','callback','native_serial'),
        ('pipeline_vs_native_serial','native_serial','native_pipelined'),
        ('pipeline_vs_callback','callback','native_pipelined')]}
    queue_speed=paired_timing(collection['measurements'],'existing_gather','producer_consumer')
    real=ROOT/'numerical/real'
    pipe_params=compare_adapter(real/'native_serial/adapter/adapter_model.safetensors',real/'native_pipelined/adapter/adapter_model.safetensors',ROOT/'initial-adapter/adapter_model.safetensors')
    a=read(real/'native_serial/summary.json')['unclipped_grad_norm'];b=read(real/'native_pipelined/summary.json')['unclipped_grad_norm']
    pipe_norm=abs(a-b)/abs(a);tol=plan['numerical_tolerances']
    pipe_equal=pipe_params['max_abs']<=tol['adapter_max_abs'] and pipe_params['update_relative_l2']<=tol['adapter_update_relative_l2'] and pipe_norm<=tol['gradient_norm_rtol']
    native_equal=all(x['pass_all'] for x in numeric['comparisons'] if x['arm']=='native_serial')
    native_promote=native_equal and rollback['pass_all'] and speed['native_vs_callback']['faster_gate']
    pipeline_promote=native_promote and pipe_equal and full['pass_all'] and speed['pipeline_vs_native_serial']['faster_gate']
    queue_numeric=audit_collection()
    queue_micro_pass=queue_numeric['pass_all'] and queue_speed['faster_gate']
    # This transport-only measurement does not establish equivalence or speed
    # for complete episodes interleaved with changing learner checkpoints.
    queue_promote=False
    report=dict(model=plan['model'],source_checkpoint=plan['checkpoint'],numerical_tolerances=tol,
                native_ppo=dict(numerically_equivalent=native_equal,promote=native_promote,timing=speed['native_vs_callback']),
                gradient_pipelining=dict(numerically_equivalent=bool(pipe_equal),promote=bool(pipeline_promote),adapter=pipe_params,gradient_norm_relative_error=pipe_norm,timing=speed['pipeline_vs_native_serial'],combined_timing=speed['pipeline_vs_callback']),
                rollout_queue=dict(promote=queue_promote,microbenchmark_pass=queue_micro_pass,identical_sampled_token_sequences=collection['identical_token_sequences'],identical_sampled_logprobs=queue_numeric['pass_all'],timing=queue_speed,scope=collection['scope'],
                                   reason='A faster fixed-snapshot single-decision dispatcher is demonstrated. This is insufficient evidence to change complete-rollout training scheduling; retain it as an experimental collector.'),
                cross_update_asynchrony=dict(promote=False,reason=collection['full_async_training_gate']),
                numerical=numeric,full_saved_update=full,likelihood_guard_recovery=rollback,within_method_repeatability=repeat,
                gradient_evidence=numeric['gradient_evidence'],
                canonical_decision='Preserve the existing callback and frozen-snapshot collection until an optimization passes both the numerical and timing gates.' if not any([native_promote,pipeline_promote,queue_promote]) else 'Promote only the individually passing methods recorded above.',
                training_metrics='No new elite-recall performance claim is made by a transport benchmark; reward, RTG, LOO baseline, potency bonus and 30% assay allowance are unchanged.')
    if (ROOT/'evidence/production-resumed.json').exists():report['production_resumption']=read(ROOT/'evidence/production-resumed.json')
    if (ROOT/'evidence/production-live-resume-audit.json').exists():report['production_live_resume_audit']=read(ROOT/'evidence/production-live-resume-audit.json')
    save(ROOT/'report.json',report)
    lines=['Tinker execution optimization benchmark — 6 December 2026',
           '',report['canonical_decision'],'',
           'Native PPO',
           f"Median callback/native serial: {timing['median_seconds']['callback']:.3f}s / {timing['median_seconds']['native_serial']:.3f}s; paired speedup {speed['native_vs_callback']['paired_median_speedup']:.2f}x.",
           f"Strict saved-batch numerical gate: {native_equal}. Promotion: {native_promote}.",
           'Identical recorded token IDs; zero prompt advantages; completion advantages /16384; clip 0.8–1.2; identical restored optimizer state and Adam settings.',
           '', 'Gradient pipelining',
           f"Median native serial/pipelined: {timing['median_seconds']['native_serial']:.3f}s / {timing['median_seconds']['native_pipelined']:.3f}s; paired speedup {speed['pipeline_vs_native_serial']['paired_median_speedup']:.2f}x.",
           f"Strict pipeline numerical gate: {pipe_equal}. Full 74-chunk saved-update gate: {full['pass_all']}. Promotion: {pipeline_promote}.",
           '', 'Rollout collection',
           f"Fixed-snapshot gather/queue paired speedup: {queue_speed['paired_median_speedup']:.2f}x. Identical sampled tokens and logprobs: {queue_numeric['pass_all']}. Microbenchmark gate: {queue_micro_pass}. Complete-rollout promotion: {queue_promote}.",
           collection['scope'],collection['full_async_training_gate'],
           '', 'Numerical evidence',numeric['gradient_evidence'],
           'Native logprob-gradient arrays in this audit are local analytic references computed at server-returned logprobs; they are not directly exposed server gradients.',
           'The predeclared loss/gradient/adapter tolerances were retained after observing discrepancies. Within-method controls are reported separately and do not silently relax those gates.',
           '',json.dumps(dict(comparisons=numeric['comparisons'],full_saved_update=full,within_method_repeatability=repeat,guard=rollback),indent=2)]
    (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    files={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'plan.json',ROOT/'README.txt',*sorted((ROOT/'source').glob('*.py')),*sorted((ROOT/'evidence').glob('*.json')),*sorted((ROOT/'evidence').glob('native-candidate-*.py')),
                                                   *sorted(ROOT.glob('**/files.json')),ROOT/'full-update/input-manifest.json',ROOT/'collection/numerical-audit.json',
                                                   ROOT/'numerical/report.json',ROOT/'timing/report.json',ROOT/'collection/report.json',ROOT/'rollback/report.json',ROOT/'full-update/report.json',ROOT/'reproducibility/report.json',ROOT/'report.json',ROOT/'REPORT.txt']}
    save(ROOT/'manifest.json',dict(sha256=files))
    print(json.dumps({k:v for k,v in report.items() if k in ['native_ppo','gradient_pipelining','rollout_queue','cross_update_asynchrony','canonical_decision']},indent=2))


if __name__=='__main__':main()
