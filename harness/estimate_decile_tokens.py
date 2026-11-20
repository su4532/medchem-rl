"""Offline token budget estimates; no model calls and no run configuration edits."""
from collections import Counter, defaultdict
import copy
import json
from pathlib import Path
import random
import statistics
import sys

# Reuse the tokenizer already installed in the base Python environment.
sys.path.append(str(Path(sys.base_prefix)/'lib'/f'python{sys.version_info.major}.{sys.version_info.minor}'/'site-packages'))
import tiktoken

from benchmark import digest
from compact_tool_protocol import compact_activity
from cost005_tool_protocol import CleanContextEpisode, canonical, clean_context, public_input

HERE = Path(__file__).resolve().parent
PANEL = HERE/'decile-start-under100um-20261116'
PRIOR = HERE/'frontier100-rationale-noref-20261115'
OUT = HERE/'decile-token-estimate-noref-20261116'
ENC = tiktoken.get_encoding('o200k_base')


def count(value):
    return len(ENC.encode(canonical(value)))


def historical():
    mappings = json.loads((PANEL/'numeric-id-maps.private.json').read_text())
    groups = defaultdict(list); rationales = []; overheads = []
    for directory in sorted(PRIOR.glob('episodes/rationale_only/repeat-*/*/*')):
        path = directory/'evaluation.private.json'
        if not path.exists(): continue
        evaluation = json.loads(path.read_text()); calls=[]
        for path in sorted(directory.glob('decision-*/response.json')):
            result = json.loads(path.read_text()); usage=result.get('token_usage',{}).get('last',{})
            if 'inputTokens' not in usage: continue
            public=json.loads((path.parent/'input.json').read_text())
            before=count(public); overheads.append(usage['inputTokens']-before)
            after=copy.deepcopy(public)
            for entry in after['available_choices']+after['assay_history']:
                entry['id']=mappings[directory.name][entry['id']]
            clean_context(after['original_prompt']['assay_context'].get('context',{}))
            after['assay_cost']['cost_per_assay']=.005
            after['assay_cost']['total_cost']=after['assay_cost']['assays_used']*.005
            calls.append(dict(input=usage['inputTokens'],output=usage['outputTokens'],
                reasoning=usage['reasoningOutputTokens'],cached=usage['cachedInputTokens'],
                adjusted_input=usage['inputTokens']+count(after)-before))
            for call in result.get('calls',[]):
                args=call.get('arguments',{})
                if isinstance(args,str):args=json.loads(args)
                if args.get('rationale'):rationales.append(args['rationale'])
        if calls:
            sums={k:sum(c[k] for c in calls) for k in calls[0]}
            groups[(directory.parent.name,evaluation['status'])].append(dict(sums,calls=len(calls)))
    summary={}
    for (model,status),episodes in groups.items():
        totals={k:sum(e[k] for e in episodes) for k in episodes[0]}
        summary[model+'/'+status]=dict(episodes=len(episodes),totals=totals,
            mean_decisions=totals['calls']/len(episodes),
            mean_actual_tokens=(totals['input']+totals['output'])/len(episodes),
            mean_adjusted_tokens=(totals['adjusted_input']+totals['output'])/len(episodes),
            mean_output_per_call=totals['output']/totals['calls'])
    numeric_overhead=[]
    for path in sorted((HERE/'numeric-ids-luna-20261115').glob('episodes/rationale_only/repeat-*/*/*/decision-*/response.json'))[::7]:
        usage=json.loads(path.read_text()).get('token_usage',{}).get('last',{})
        if 'inputTokens' in usage:
            public=json.loads((path.parent/'input.json').read_text())
            numeric_overhead.append(usage['inputTokens']-count(public))
    calibration=dict(encoding='o200k_base', historical_calls=len(overheads),
        old_overhead_distribution=dict(Counter(overheads)), numeric_calls=len(numeric_overhead),
        numeric_overhead_distribution=dict(Counter(numeric_overhead)),
        chosen_framing_overhead=statistics.median(numeric_overhead))
    return summary, rationales, calibration


def simulate(rationales,overhead):
    rows=json.loads((PANEL/'manifest.private.json').read_text())['environments']
    results=[]
    for i,(eid,row) in enumerate(rows.items()):
        ep=CleanContextEpisode(row);pool=ep.inner.menu.pool
        numeric={n:ep.numeric_by_opaque[ep.inner.menu._ids[n]] for n in pool.nodes}
        choices={n:dict(id=numeric[n],smiles=pool.nodes[n]['smiles']) for n in pool.nodes}
        public=public_input(ep.observation(),[])
        reference_tokens=count(public_input(ep.observation(),row['all_references']))-count(public)
        start=row['start_id'];observed={start};frontier=set(pool.adjacency[start]);best=pool.nodes[start]['measurement']['p_activity']
        rng=random.Random('token-projection-v1/'+eid)
        steps=[]
        for step in range(75):
            ordered=sorted(frontier,key=lambda n:pool.nodes[n]['smiles'])
            public['available_choices']=[choices[n] for n in ordered]
            public['remaining_assay_budget']=75-step
            public['assay_cost'].update(assays_used=step,total_cost=step*.005)
            public['best_activity']['p_activity']=best
            steps.append(dict(decision=step+1,input_tokens=count(public)+overhead,choices=len(frontier)))
            if not frontier:break
            node=rng.choice(ordered);observed.add(node);frontier=(frontier|pool.adjacency[node])-observed
            m=pool.nodes[node]['measurement']
            if m.get('p_activity') is not None:best=max(best,m['p_activity'])
            public['assay_history'].append(dict(decision=step+1,**choices[node],
                rationale=rng.choice(rationales),p_activity=compact_activity(m)))
        results.append(dict(environment_id=eid,reference_tokens_per_call=reference_tokens,steps=steps,
            cumulative_inputs={str(n):sum(s['input_tokens'] for s in steps[:n]) for n in [15,20,25,30,40,50,55,60,75]}))
        if (i+1)%25==0:print(json.dumps(dict(offline_environments_sized=i+1)),flush=True)
    return results


def main():
    OUT.mkdir(exist_ok=True)
    history,rationales,calibration=historical()
    print(json.dumps(dict(historical=history,calibration=calibration)),flush=True)
    simulations=simulate(rationales,calibration['chosen_framing_overhead'])
    by_horizon={}
    for n in [15,20,25,30,40,50,55,60,75]:
        # Three repeats of all 100 environments: one arm.
        triplicate_input=3*sum(s['cumulative_inputs'][str(n)] for s in simulations)
        by_horizon[str(n)]=dict(mean_input_per_episode=triplicate_input/300,
            input_tokens_per_300_episode_arm=triplicate_input,
            astra_total_at_102_output_tokens_per_call=triplicate_input+300*n*102,
            luna_total_at_517_output_tokens_per_call=triplicate_input+300*n*517,
            reference_tokens_saved_per_300_episode_arm=3*n*sum(s['reference_tokens_per_call'] for s in simulations))
    scenarios={}
    for label,astra_steps,luna_steps in [('historical_length',15,55),('planning',25,60),('longer',40,75),('full_budget',75,75)]:
        a=by_horizon[str(astra_steps)];l=by_horizon[str(luna_steps)]
        inputs=3*a['input_tokens_per_300_episode_arm']+l['input_tokens_per_300_episode_arm']
        outputs=3*300*astra_steps*102+300*luna_steps*517
        scenarios[label]=dict(astra_decisions_per_episode=astra_steps,luna_decisions_per_episode=luna_steps,
            input_tokens=inputs,output_including_reasoning_tokens=outputs,total_tokens=inputs+outputs)
    report=dict(status='offline_estimate_no_inference',episodes=1200,
        arms=['Astra low','Astra medium','Astra high','Luna high'],environments=100,repeats=3,references='none',
        panel_manifest_sha256=digest(PANEL/'manifest.private.json'),script_sha256=digest(__file__),
        historical=history,tokenizer_calibration=calibration,hypothetical_horizons=by_horizon,scenarios=scenarios,
        assumptions=[
            'No inference. Offline random legal-frontier paths size prompts from the actual new starts; these are not model trajectories.',
            'One deterministic random path per environment; empirical prior rationale strings are sampled only for length sizing.',
            'Astra low/medium lengths are unmeasured. Planning scenarios give all Astra efforts the same decision count and high-effort output mean; this is not a measured effort effect.',
            'Output tokens already include reasoning; reasoning is not added twice. No cache discount is assumed.',
            'New cost, starts and protocol failures can materially change termination and frontier expansion. Scenario ranges are not confidence intervals.',
            'Full-budget projection is a random-path capacity scenario, not an absolute upper bound on prompt size or generation.',
            'Prepared benchmark configuration is unchanged; it is not configured or launched for these four requested hypothetical arms.'
        ],simulated_environments=simulations)
    (OUT/'estimate.private.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(horizons=by_horizon,scenarios=scenarios)),flush=True)


if __name__=='__main__':main()
