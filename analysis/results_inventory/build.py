"""Read-only retrospective result inventory. No model calls or training.

Recalculate distinct elite recall from full frozen pools; preserve old success
metrics and prompts. Never infer missing measurements, treat display as assay,
or pool different models/budgets/contracts as interchangeable experiments.
"""
import csv
import hashlib
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
CACHE=Path(os.environ.get('MEDCHEM_RESULT_CACHE',str(Path.home()/'.cache/medchem-results-inventory-20261201')))
EVIDENCE=CACHE/'evidence'
FIELDS=['comparison_group','run','condition','model','effort','training_reward','evaluation_contract',
 'budget','scope','run_status','evaluation_status','environments','episodes','expected_episodes',
 'elite_recall_percent','starting_elite_recall_percent','within_episode_recall_change_pp','elite_recall_micro_percent',
 'reference_condition','elite_recall_delta_vs_reference_pp',
 'any_elite_hits','any_elite_hit_percent','mean_pactivity_gain','mean_gain_plus5hit','mean_saved_reward',
 'mean_total_measurements','protocol_or_output_failures','pass_at_8','joint_recall_percent',
 'matched_seed_reference','source','source_sha256','notes']


def digest(b):return hashlib.sha256(b).hexdigest()


def elite_score(data,measured,start):
    """Recorded-data recall; all pool exact labels, within 3x, inclusive tolerance."""
    nodes={n['id']:n for n in data['nodes']}
    if len(nodes)!=len(data['nodes']):raise ValueError('Duplicate pool IDs')
    if len(measured)!=len(set(measured)):raise ValueError('Repeated measured ID')
    if not measured or measured[0]!=start:raise ValueError('Starting compound mismatch')
    if set(measured)-nodes.keys():raise ValueError('Unknown measured ID')
    exact={n:m['measurement']['p_activity'] for n,m in nodes.items()
           if m['measurement'].get('p_activity') is not None and m['measurement'].get('relation','=')=='='}
    if start not in exact:raise ValueError('Starting activity not exact')
    if any(not math.isfinite(v) for v in exact.values()):raise ValueError('Nonfinite exact activity')
    best=max(exact.values());elite={n for n,v in exact.items() if v>=best-math.log10(3)-1e-10}
    recovered=len(set(measured)&elite);initial=int(start in elite)
    gain=max(exact[n] for n in measured if n in exact)-exact[start]
    return dict(elite_count=len(elite),elite_recovered=recovered,starting_recovered=initial,
      elite_recall_percent=100*recovered/len(elite),starting_elite_recall_percent=100*initial/len(elite),
      hit=int(recovered>0),gain=gain,measurements=len(measured),nodes=len(nodes))


class Builder:
    def __init__(self):
        self.rows=[];self.episodes=[];self.used={};self.warnings=[];self.runs=[];self.aliases=[]
        selected=json.loads((CACHE/'selected.json').read_text())
        self.expected={e['path']:e for e in selected}
        self.panel=self.load('rl_elite/panel/manifest.json')
        self.pools={};self.definitions={}
        for row in self.panel['environments']:
            self.pools[row['environment_id']]=self.load('rl_elite/panel/'+row['file'])
            self.definitions[row['environment_id']]=row

    def resolve(self,path):
        p=EVIDENCE/path
        if p.exists():return p
        return ROOT/path

    def load(self,path):
        p=self.resolve(path);b=p.read_bytes();h=digest(b)
        if path in self.expected and h!=self.expected[path]['sha256']:
            raise ValueError('Evidence hash changed: '+path)
        self.used[path]=dict(sha256=h,bytes=len(b),origin='release' if p.is_relative_to(EVIDENCE) else 'git',
                            asset=self.expected.get(path,{}).get('asset'))
        return json.loads(b)

    def exists(self,path):return self.resolve(path).exists()

    def run_state(self,run):
        evidence=[];states=[]
        for suffix in ['complete.json','report.json','summary.json','status.json','progress.json','run-status.json','results/complete.json','results/report.json']:
            p=run+'/'+suffix
            if not self.exists(p):continue
            d=self.load(p)
            if not isinstance(d,dict):continue
            compact={k:d[k] for k in ['status','phase','stage','updates','base_updates','groups','completed_groups','target_updates','completed','expected','error_type'] if k in d}
            evidence.append(dict(source=p,fields=compact))
            states.extend(d[k] for k in ['phase','status','stage'] if d.get(k) in ['complete','completed','interrupted','failed','prepared'])
        if any(s in states for s in ['interrupted','failed']):state='interrupted in snapshot'
        elif any(s in states for s in ['complete','completed']):state='complete in snapshot'
        elif states:state='not completed in snapshot'
        else:state='no completion receipt recovered'
        return state,evidence

    def add_episodes(self,run,condition,items,source,model,effort,reward,contract,budget,expected,group,
                     scope='same training environments; new evaluation seeds, not held-out targets',notes='',status=''):
        scored=[];saved_rewards=[];seeds=[]
        for i,result in enumerate(items):
            item=result.get('item',{})
            eid=result.get('environment_id',item.get('environment_id'))
            if eid not in self.pools:raise ValueError('Missing frozen pool '+str(eid))
            row=self.definitions[eid]
            sc=elite_score(self.pools[eid],result['measured_node_ids'],row['start_id'])
            cap=result.get('total_budget',row['total_budget'])
            if sc['measurements']>cap:raise ValueError('Assay budget exceeded')
            gain=result.get('pactivity_gain')
            if gain is not None and not math.isclose(gain,sc['gain'],abs_tol=1e-8):raise ValueError('Gain replay mismatch')
            hit=result.get('success',result.get('binary_reward'))
            if hit is not None and int(hit)!=sc['hit']:raise ValueError('Hit replay mismatch')
            termination=result.get('termination','')
            failure=int(termination in ['output_limit','protocol_failure','invalid_action'])
            seed=result.get('seed',item.get('seed'))
            episode=dict(run=run,condition=condition,environment_id=eid,target=row['target'],seed=seed,
               sample=item.get('sample',i),total_budget=cap,termination=termination,failure=failure,
               **sc,source=source)
            self.episodes.append(episode);scored.append(episode);seeds.append((eid,seed))
            if result.get('reward') is not None:saved_rewards.append(result['reward'])
        if not scored:return
        n=len(scored);hits=sum(r['hit'] for r in scored)
        # Macro over environments, with equal episode weighting within each environment.
        by_env=defaultdict(list)
        for r in scored:by_env[r['environment_id']].append(r)
        macro=lambda k:statistics.mean(statistics.mean(e[k] for e in es) for es in by_env.values())
        record=dict(comparison_group=group,run=run,condition=condition,model=model,effort=effort,
          training_reward=reward,evaluation_contract=contract,budget=budget,scope=scope,run_status=status,
          evaluation_status='complete' if n==expected else 'partial',environments=len(by_env),episodes=n,
          expected_episodes=expected,elite_recall_percent=macro('elite_recall_percent'),
          starting_elite_recall_percent=macro('starting_elite_recall_percent'),
          within_episode_recall_change_pp=macro('elite_recall_percent')-macro('starting_elite_recall_percent'),
          elite_recall_micro_percent=100*sum(r['elite_recovered'] for r in scored)/sum(r['elite_count'] for r in scored),
          any_elite_hits=hits,any_elite_hit_percent=100*hits/n,mean_pactivity_gain=statistics.mean(r['gain'] for r in scored),
          mean_gain_plus5hit=statistics.mean(r['gain']+5*r['hit'] for r in scored),
          mean_saved_reward=statistics.mean(saved_rewards) if saved_rewards else '',
          mean_total_measurements=statistics.mean(r['measurements'] for r in scored),
          protocol_or_output_failures=sum(r['failure'] for r in scored),source=source,
          source_sha256=self.used.get(source,{}).get('sha256',''),notes=notes)
        record['_seeds']=sorted(seeds,key=str)
        self.rows.append(record)
        return record

    def qwen(self):
        run='rl_elite_precision'
        exp=self.load(run+'/results/experiment.json')
        report=self.load(run+'/results/report.json')
        for phase in ['baseline','final']:
            files=sorted((EVIDENCE/run/'results'/phase).glob('*/sample-*/result.json'))
            items=[self.load(str(p.relative_to(EVIDENCE))) for p in files]
            for item in items:
                if 'environment_id' not in item:raise ValueError('Missing environment ID')
            self.add_episodes(run,phase,items,run+'/results/report.json','Qwen/Qwen3-8B','native thinking',
               'none (base)' if phase=='baseline' else 'binary any-elite hit',
               'binary any-elite; voluntary STOP','floor(5%*N) incl start; 4 total here',100,
               'qwen-initial-binary05',notes='5 actual optimizer updates; baseline/final RNG seeds differ; not paired seeds.',status=report['status'])
        run='rl_recovery_resume'
        seen={}
        for p in sorted((EVIDENCE/run/'evaluations').glob('*.json'),key=lambda p:(p.stem=='gepa-base',p.name)):
            source=str(p.relative_to(EVIDENCE));d=self.load(source)
            if 'outputs' not in d:continue
            # gepa-base is an exact reused evaluation, not an independent replicate.
            signature=digest(json.dumps(d['outputs'],sort_keys=True).encode())
            if signature in seen:self.aliases.append(dict(source=source,alias_of=seen[signature]));continue
            seen[signature]=source
            label=d.get('label',p.stem);binary=d.get('contract')=='binary'
            adapter=d.get('adapter','off')
            reward='none (base)' if adapter=='off' else 'binary any-elite hit' if adapter=='original' else 'potency gain + 5*any-elite hit'
            self.add_episodes(run,label,[o['result'] for o in d['outputs']],source,'Qwen/Qwen3-8B','native thinking',reward,
                d.get('contract','shaped')+'; '+('voluntary STOP' if binary else 'no STOP'),
                'floor(5%*N) incl start; 4 total here',d['episodes'],
                'qwen-matched-binary05' if binary else 'qwen-shaped05',
                notes='Old binary hit score retained. Elite recall newly recomputed; historical prompts requested any elite, not maximal recall.',
                status='completed evaluation; parent continuation completed' if self.exists(run+'/complete.json') else 'snapshot status unverified')

    def tinker(self):
        families=['rl_tinker_pilot_20261127_low','rl_tinker_continue_20261128','rl_tinker_budget_probe_20261128',
                  'rl_tinker_fixed10pct_20261128','rl_tinker_fixed20pct_20261129']
        for run in families:
            config=self.load(run+'/configuration.json')
            paths=sorted((EVIDENCE/run/'results').glob('*/summary.json'))
            for path in paths:
                source=str(path.relative_to(EVIDENCE));s=self.load(source)
                episode_paths=sorted(path.parent.glob('sample-*/result.json'))
                items=[self.load(str(p.relative_to(EVIDENCE))) for p in episode_paths]
                total=items[0]['total_budget'] if items else '?'
                rr=self.add_episodes(run,path.parent.name,items,source,config['model'],'effort 0.2',
                    'potency gain + 5*any-elite hit','shaped; no STOP',f'{total} total incl start; N=80',
                    s['episodes'],f'{run}:total-{total}',
                    notes='One training environment/start (ROR-gamma). Budget changes and optimizer changes are separate effects.',
                    status=self.run_state(run)[0])
                if rr:
                    assert rr['episodes']==s['episodes']
                    assert rr['any_elite_hits']==s['elite_hits']
                    assert math.isclose(rr['mean_pactivity_gain'],s['mean_pactivity_gain'],abs_tol=1e-8)

    def gepa(self):
        for run in ['gepa_endpoint_20261128','gepa_endpoint10_20261128']:
            protocol=self.load(run+'/protocol.json')
            for p in sorted((EVIDENCE/run).rglob('evaluations/*.json')):
                source=str(p.relative_to(EVIDENCE));d=self.load(source)
                if 'outputs' not in d:continue
                label=str(p.relative_to(EVIDENCE/run)).removesuffix('.json')
                self.add_episodes(run,label,[o['result'] for o in d['outputs']],source,protocol['model'],'native thinking',
                    'none; GEPA changes strategy prompt, frozen weights','shaped; no STOP',
                    'per-item configured 5% or 10%; separate condition',d['episodes'],run+'-'+p.stem,
                    scope='same five optimization environments; evaluation seeds may be new, not held-out targets',
                    notes='Optimizer/search episodes are not final test results. Run-status interruption retained.',status=self.run_state(run)[0])

    def random(self):
        source='rl_elite/panel/random-baseline.json';d=self.load(source)
        n=sum(r['trials'] for r in d['per_target']);hits=sum(r['successes'] for r in d['per_target'])
        self.rows.append(dict(comparison_group='qwen-initial-binary05',run='rl_elite/panel',condition='legal-random',
           model='random policy',training_reward='none',evaluation_contract='binary any-elite; spend full budget',
           budget='floor(5%*N) incl start; 4 total here',scope='same five training environments; 1000 seeds each',
           run_status='baseline complete',evaluation_status='complete',environments=5,episodes=n,expected_episodes=n,
           any_elite_hits=hits,any_elite_hit_percent=100*hits/n,source=source,source_sha256=self.used[source]['sha256'],
           notes='Source-reported random hit counts; no measured ledgers in summary, so elite recall unavailable. Hit rate is not recall.'))
        for filename in ['random_controls.json','additional_random_controls.json']:
            source='rl_tinker_audit_20261129/'+filename
            if not self.exists(source):continue
            for r in self.load(source):
                self.rows.append(dict(comparison_group='rl_tinker_fixed10pct_20261128:total-8',run='rl_tinker_audit_20261129',condition=r['policy'],
                  model='random policy',training_reward='none',evaluation_contract='legal random exploration; full allowance',
                  budget='8 total incl start; N=80',scope='ROR-gamma training environment/start',run_status='baseline complete',
                  evaluation_status='complete',environments=1,episodes=r['episodes'],expected_episodes=r['episodes'],
                  any_elite_hits=r['elite_hits'],any_elite_hit_percent=100*r['elite_rate'],mean_pactivity_gain=r['mean_gain'],
                  source=source,source_sha256=self.used[source]['sha256'],notes='Distinct random action distributions. Summary-only; elite recall cannot be recovered from hits alone.'))

    def frontier(self):
        for run in ['elite8-comparison-20261126','elite10-recovery-only-v2-20261126']:
            path='harness/'+run+'/summary.json'
            if not self.exists(path):continue
            d=self.load(path)
            for s in d['summary']:
                n=s['completed'];hits=s['rollout_successes']
                self.rows.append(dict(comparison_group=run,run='harness/'+run,condition=s['arm'],model=s['model'],effort=s['effort'],
                  training_reward='none; pretrained model evaluation',evaluation_contract=d.get('objective','historical any-elite hit; not elite recall'),
                  budget='floor(5%*N) incl start',scope='10 benchmark environments, 8 rollouts each',
                  run_status=d['status'],evaluation_status='complete' if n==s['expected'] else 'partial',environments=10,
                  episodes=n,expected_episodes=s['expected'],any_elite_hits=hits,any_elite_hit_percent=100*hits/n if n else '',
                  protocol_or_output_failures=s.get('protocol_failures',0),pass_at_8=s.get('pass_at_8'),
                  source=path,source_sha256=self.used[path]['sha256'],
                  notes='Source-reported binary/pass@8 metrics. Elite recall not inferred from binary rates; raw full-pool recall not yet recoverable in this table.'))

    def multienv(self):
        for folder in sorted((ROOT/'output').glob('multienv-astra-*')):
            if not (folder/'result.json').exists():continue
            source=str((folder/'result.json').relative_to(ROOT));r=self.load(source)
            config=self.load(str((folder/'configuration.json').relative_to(ROOT)))
            initial=r['initial_metrics'];final=r['final_metrics']
            assert math.isclose(final['potency_elite_recall_percent'],100*final['recovered_potency_elites']/final['potency_elite_count'])
            assert math.isclose(final['joint_recall_percent'],100*final['recovered_joint_compounds']/final['certified_joint_compounds'])
            self.rows.append(dict(comparison_group=folder.name,run=str(folder.relative_to(ROOT)),condition='recorded-rollout',
              model=config['model'],effort=config['effort'],training_reward='none; pretrained model evaluation',
              evaluation_contract=config['protocol'],budget=f"Separate potency={config['potency_cap']} incl start, secondary={config['secondary_cap']}; N={config['compounds']}",
              scope='one selected demonstration environment',run_status=r['status'],evaluation_status='complete',environments=1,episodes=1,expected_episodes=1,
              elite_recall_percent=final['potency_elite_recall_percent'],starting_elite_recall_percent=initial['potency_elite_recall_percent'],
              within_episode_recall_change_pp=final['potency_elite_recall_percent']-initial['potency_elite_recall_percent'],
              any_elite_hits=int(final['recovered_potency_elites']>0),any_elite_hit_percent=100*int(final['recovered_potency_elites']>0),
              mean_saved_reward=final['reward'],mean_total_measurements=final['assays_used_including_start'],
              joint_recall_percent=final['joint_recall_percent'],source=source,source_sha256=self.used[source]['sha256'],
              notes='Source-reported metrics, count ratios checked. Joint recall is a different objective. 50% IRAK4 also changed stopping rules.'))
            self.runs.append(dict(run=str(folder.relative_to(ROOT)),snapshot_status='completed model rollout',
                model=config['model'],objective='joint top-decile property recovery',source=source,
                notes='Separate potency/secondary caps; not comparable with potency-only training.'))

    def inventories(self):
        selected=json.loads((CACHE/'selected.json').read_text())
        grouped=defaultdict(list)
        for e in selected:
            parts=Path(e['path']).parts
            if parts[0]=='harness' and len(parts)<3:continue
            run='/'.join(parts[:2]) if parts[0]=='harness' else parts[0]
            grouped[run].append(e)
        for run,files in sorted(grouped.items()):
            state,statuses=self.run_state(run)
            model='';objective=''
            for suffix in ['configuration.json','protocol.json','experiment.json']:
                p=run+'/'+suffix
                if not self.exists(p):continue
                d=self.load(p)
                if not isinstance(d,dict):continue
                if not model:model=d.get('model',d.get('task_model',d.get('models','')))
                if not objective:objective=d.get('reward',d.get('objective',d.get('contract','')))
            self.runs.append(dict(run=run,snapshot_status=state+'; '+'; '.join(str(s['fields']) for s in statuses),
               model=model,objective=objective,source='; '.join(s['source'] for s in statuses),
               notes=f"{len(files)} compact archived evidence files; source snapshot date 2026-12-01, not live process status"))

    def finish(self):
        groups=defaultdict(list)
        for r in self.rows:
            if '_seeds' in r:groups[r['comparison_group']].append(r)
        for group,rows in groups.items():
            reference=rows[0]
            for r in rows:
                r['matched_seed_reference']=reference['run']+'/'+reference['condition'] if r['_seeds']==reference['_seeds'] else 'not identical seed sets'
                r['reference_condition']=reference['condition']
                r['elite_recall_delta_vs_reference_pp']=r['elite_recall_percent']-reference['elite_recall_percent']
        def write(name,rows,fields):
            with (OUT/name).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)
        write('comparison.csv',self.rows,FIELDS)
        ep_fields=['run','condition','environment_id','target','seed','sample','total_budget','termination','failure',
          'nodes','measurements','elite_count','elite_recovered','starting_recovered','elite_recall_percent',
          'starting_elite_recall_percent','hit','gain','source']
        write('episodes.csv',self.episodes,ep_fields)
        write('runs.csv',self.runs,['run','snapshot_status','model','objective','source','notes'])
        audit=dict(snapshot='workspace-20261201',scope='Canonical potency RL evaluations, recovered GEPA evaluations, elite benchmark aggregate reports, and latest multienv rollouts. Full legacy-run catalog is separate.',
          conditions=len(self.rows),rescored_episodes=len(self.episodes),sources=self.used,aliases=self.aliases,warnings=self.warnings,
          aggregation='Elite recall: equal environment weighting, equal episode weighting within each environment. Micro recall separately sums recovered/eligible elite opportunities over episodes. Hit rates are episode-weighted. No uncertainty estimates or causal improvement claim.',
          column_definitions={
            'starting_elite_recall_percent':'Recall of the supplied starting compound, not the untrained model baseline.',
            'within_episode_recall_change_pp':'Final discovery recall minus supplied-start recall in that condition.',
            'elite_recall_delta_vs_reference_pp':'Descriptive condition difference within its comparison group; seed matching is stated separately. Not a significance test.',
            'mean_saved_reward':'Mean saved episode reward field, which can be binary even when a separately computed training_reward field is shaped.',
            'mean_gain_plus5hit':'Independently recomputed auxiliary score; not silently substituted for any frozen training objective.',
            'evaluation_status':'Whether this checkpoint/condition has all expected episodes, independent of whole-run completion.',
            'elite_recall_percent':'Macro mean across environments; distinct measured elites divided by full-pool exact elite count for each episode.'},
          limitations=['Retrospective elite recall does not alter frozen any-hit prompts or rewards.',
             'Same training environments with fresh seeds do not demonstrate held-out-target generalization.',
             'Missing future checkpoint/final evaluations are not zeros or complete training.',
             'No new model calls, weight training or cloud jobs. Archived source hashes checked; this is metric replay, not full action-by-action trajectory replay.',
             'Source-reported frontier pass@8 is distinct from elite recall and retained as reported.'],
          files={n:digest((OUT/n).read_bytes()) for n in ['comparison.csv','episodes.csv','runs.csv']})
        audit['reproduce']=['python analysis/results_inventory/collect.py','python analysis/results_inventory/build.py',
          "python -m unittest discover -s analysis/results_inventory -p 'test_*.py' -v"]
        (OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        print('Built',len(self.rows),'conditions;',len(self.episodes),'independently rescored episodes.')


if __name__=='__main__':
    b=Builder();b.qwen();b.tinker();b.gepa();b.random();b.frontier();b.multienv();b.inventories();b.finish()
