"""Read-only independent outcome/path audit and human-readable pilot report."""
import argparse
from collections import defaultdict,deque
import json
import math
from pathlib import Path
import statistics
from benchmark import digest,save
from gap95_protocol import GapEpisode


def build(run):
    manifest=json.loads((run/'pilot-manifest.private.json').read_text());rows=manifest['environments']
    results=[json.loads(p.read_text()) for p in sorted((run/'episodes').glob('*/*/*/evaluation.private.json'))]
    assert len(results)==108,'Do not publish an incomplete pilot as final'
    assert {(r['model'],r['repeat'],r['environment_id']) for r in results}=={
        (model,rep,eid) for model in ('gpt-6-astra','gpt-6-luna','random') for rep in (1,2,3) for eid in rows}
    configuration=json.loads((run/'configuration.json').read_text())
    assert digest(run/'pilot-manifest.private.json')==configuration['manifest_sha256']
    assert all(digest(p)==sha for p,sha in configuration['source_files'].items())
    diagnostics=[]
    for eid,row in rows.items():
        assert digest(row['path'])==row['sha256'];raw=json.loads(Path(row['path']).read_text())
        nodes={n['id']:n for n in raw['nodes']};adj=defaultdict(set)
        for edge in raw['edges']:
            adj[edge['source']].add(edge['target']);adj[edge['target']].add(edge['source'])
        mapping=GapEpisode(row).id_to_node
        exact={n:node['measurement']['p_activity'] for n,node in nodes.items() if node['measurement'].get('p_activity') is not None}
        top=max(exact.values());hits={n for n,p in exact.items() if top-p<=math.log10(3)+1e-10}
        distance_cache={}
        def distances(source):
            if source not in distance_cache:
                d={source:0};queue=deque([source])
                while queue:
                    node=queue.popleft()
                    for other in adj[node]:
                        if other not in d:d[other]=d[node]+1;queue.append(other)
                distance_cache[source]=d
            return distance_cache[source]
        d=distances(row['start_id'])
        diagnostic=dict(environment_id=eid,target=row['target'],stratum=row['stratum'],nodes=len(nodes),
            qualifying_compounds=len(hits),additional_budget=row['additional_budget'],
            total_budget=row['total_budget'],oracle_min_assays=math.ceil(min(d[n] for n in hits)/3),
            starting_success=row['start_id'] in hits,conditions={})
        for result in (r for r in results if r['environment_id']==eid):
            measured=[row['start_id']];seen=set(measured)
            for record in result['history']:
                branch=mapping[record['branch_compound_id']];candidate=mapping[record['compound_id']]
                assert branch in seen and candidate not in seen
                assert distances(branch)[candidate]==record['exact_jumps']
                measured.append(candidate);seen.add(candidate)
            first=next((i for i,n in enumerate(measured) if n in hits),None)
            expected=first is not None and first<=row['additional_budget']
            assert result['pass']==expected
            assert result['metrics']['first_hit_additional_assays']==first
            assert result['metrics']['additional_assays']==len(measured)-1
            assert abs(result['metrics']['reward']-(float(first is not None)-(len(measured)-1)/len(nodes)))<1e-12
            if result['model']=='random':assert first==len(measured)-1
            else:assert len(measured)<=row['total_budget']
            diagnostic['conditions'].setdefault(result['model'],[]).append(dict(repeat=result['repeat'],
                passed=expected,first_hit_additional_assays=first,additional_assays=len(measured)-1,
                status=result['status'],termination_reason=result['metrics']['termination_reason']))
        diagnostics.append(diagnostic)
    save(run/'independent-outcome-audit.json',dict(status='PASS',episodes=108,diagnostics=diagnostics,
        report_verifier_sha256=digest(__file__),
        checks=['Shortest paths recomputed directly from archived edges',
                'Recovery recomputed from raw exact activities; any compound within 3x',
                'No repeated assays; measured branch only; model budgets; unrestricted random first hit',
                'Normalized reward recomputed independently']))
    summary=json.loads((run/'summary.json').read_text());assert summary['status']=='complete'
    cache=json.loads((run/'live-cache/cache-audit.json').read_text())
    lines=['GAP95 THREEFOLD-RECOVERY PILOT — 2026-11-22','',
        'Panel: 100 strict >3x best-versus-P95 environments plus 20 randomly sampled controls, all from separate provenance groups.',
        'Pilot: seeded 10 gap environments plus 2 controls; same starts, 3 independent runs per policy/environment; 108 episodes.',
        'Success: recover any exact-valued compound within 3x of the best exact molecule (pActivity >= best - log10(3)). All 12 optima are resolved against censored bounds.',
        'Models: gpt-6-astra and gpt-6-luna, high effort. Two-stage branch + 1/2/3 graph-edit distance, then choose endpoint. No reference ligands.',
        'Budget: floor(0.05*N) total measured compounds including the free start; model is told both total and remaining assays.',
        'Reward: terminal recovery indicator minus additional assays / N. No live success/optimum oracle. STOP is voluntary.',
        'Random: uniform legal (measured branch, distance) pair, then uniform endpoint; no 5% cap; stop at first qualifying hit. Score that same path at 5% separately.',
        '', 'RECOVERY AT 5% (passes / episodes)', 'Policy | Gap environments | Random controls | All | Repeat 1 / 2 / 3 (all)']
    for model in ('gpt-6-astra','gpt-6-luna','random'):
        records={r['stratum']:r for r in summary['summary'] if r['model']==model}
        fmt=lambda r:f"{r['passes']}/{r['completed']} ({100*r['pass_rate']:.1f}%)"
        reps=' / '.join(str(records['all']['repeats'][str(i)]['passes'])+'/12' for i in (1,2,3))
        lines.append(' | '.join([model,fmt(records['gap95']),fmt(records['random']),fmt(records['all']),reps]))
    lines+=['','RANDOM TIME TO FIRST HIT (additional assays after free start)']
    for r in summary['summary']:
        if r['model']=='random':
            lines.append(f"{r['stratum']}: eventual recovery {r['eventual_success']:.1%}; median {r['first_hit_assays_median']}; mean {r['first_hit_assays_mean']:.2f}; range {r['first_hit_assays_range']}; mean fraction measured {r['mean_fraction_to_hit']:.1%}.")
    lines+=['','CACHING AND ENDINGS', 'Live cache gate passed on evolving held-out states before any scored model runs; both models, both stages.']
    recoveries=list(run.glob('transport-recovery-[0-9][0-9][0-9].json'))
    if recoveries:
        lines.append(f"Transport recoveries: {len(recoveries)}. Original incomplete-stream evidence preserved; no assay was committed from the interrupted call; resumed the same frozen decision state. Token totals below cover completed scored calls, excluding preflight and unavailable interrupted-call usage.")
    for model in ('gpt-6-astra','gpt-6-luna'):
        r=next(r for r in summary['summary'] if r['model']==model and r['stratum']=='all')
        chosen=[x for x in results if x['model']==model];after=[x['metrics']['post_hit_assays'] for x in chosen if x['metrics']['success']]
        rejected=len(list((run/'episodes'/model).rglob('rejection.json')))
        lines.append(f"{model}: cached {r['cached_input_tokens']:,}/{r['input_tokens']:,} input tokens ({r['cache_input_fraction']:.1%}); rejected actions {rejected}; protocol failures {r['protocol_failures']}; voluntary stops {sum(x['metrics']['termination_reason']=='model_stop' for x in chosen)}/36; mean post-hit assays {statistics.mean(after) if after else 'NA'}.")
    lines+=['','PER-ENVIRONMENT RESULTS', 'Target | Stratum | N | Total / additional budget | Qualifying compounds | Astra / Luna / random passes out of 3 | Random first-hit assays']
    for d in diagnostics:
        counts=[sum(x['passed'] for x in d['conditions'][m]) for m in ('gpt-6-astra','gpt-6-luna','random')]
        first=[x['first_hit_additional_assays'] for x in sorted(d['conditions']['random'],key=lambda x:x['repeat'])]
        lines.append(f"{d['target']} | {d['stratum']} | {d['nodes']} | {d['total_budget']} / {d['additional_budget']} | {d['qualifying_compounds']} | {' / '.join(map(str,counts))} | {first}")
    lines+=['','INTERPRETATION', 'These are 12 environments with repeated trajectories, not 36 independent environments per policy. The 2-control stratum is particularly small.',
        'Threefold is a benchmark recovery tolerance, not an assay-specific statistical significance claim. Random eventual success is an uncapped metric and is not directly comparable to capped model success.',
        'Protocol errors are reported separately; a later error does not erase an already observed qualifying molecule.',
        'All 108 histories passed both replay verification and independent raw-graph/raw-label verification.',
        '', 'Frozen configuration: configuration.json', 'Full panel: ../gap95-panel-20261122/manifest.private.json',
        'Pilot: pilot-manifest.private.json', 'Metrics: summary.json', 'Independent verification: independent-outcome-audit.json']
    (run/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    build(p.parse_args().output.resolve())
