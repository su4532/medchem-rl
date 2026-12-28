"""Run the gated reward-reversal control only after explicit launch."""
import argparse
import asyncio
import fcntl
from pathlib import Path
import shutil
import statistics
import time
from collections import Counter

import tinker

from common import observation, read
from credit import turn_advantages
from environment import Episode, digest, save
from integration import update as native_update
from provider import Backend, FREE_MODEL, advance

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
C = read(ROOT/'configuration.json')
PLAN = read(ROOT/'plan.json')


class Meter:
    def __init__(self, path, limit):
        self.path = path
        self.limit = limit
        self.state = read(path) if path.exists() else dict(
            started_at=time.time(), sample_calls=0, completion_tokens=0, reserved_tokens=0)
        self.state['completion_tokens'] += self.state['reserved_tokens']
        self.state['reserved_tokens'] = 0
        save(path, self.state)

    def check(self):
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            raise RuntimeError('Insufficient local disk headroom')

    async def wait(self, operation):
        return await asyncio.wait_for(operation, timeout=C['operation_timeout_seconds'])

    def reserve(self, tokens):
        self.check()
        if self.state['sample_calls'] >= self.limit:
            raise RuntimeError('Sample call allowance exhausted')
        self.state['sample_calls'] += 1
        self.state['reserved_tokens'] += tokens
        save(self.path, self.state)

    def settle(self, reserved, used):
        self.state['reserved_tokens'] -= reserved
        self.state['completion_tokens'] += used
        save(self.path, self.state)


class NativeBackend(Backend):
    update = native_update


class SamplingBackend(Backend):
    async def connect(self, *args, **kwargs):
        raise RuntimeError('Only sampling is allowed during evaluation')

    update = save_state = connect


def status(phase, **details):
    save(OUT/'progress.json', dict(phase=phase, updated_at=time.time(), **details))


def check_stop():
    if (ROOT/'operations/STOP').exists():
        raise RuntimeError('Experiment stop requested')


def load_environment():
    return dict(read(ROOT/'private/row.json'), **read(ROOT/'private/routes.json')), read(ROOT/'private/graph.json')


def summarize(rows):
    n = len(rows)
    counts = Counter(r['first_choice'] or 'missing' for r in rows)
    valid = counts['A'] + counts['B']
    return dict(rollouts=n, route_A=counts['A'], route_B=counts['B'], missing=counts['missing'],
                route_A_share=counts['A']/n, route_B_share=counts['B']/n,
                A_share_among_valid=(counts['A']/valid if valid else None),
                full_routes=sum(r['termination']=='budget_exhausted' for r in rows),
                mean_terminal_reward=statistics.mean(r['training_reward'] for r in rows))


def replay(folder, seed, version, row, data):
    r = read(folder/'result.json')
    ep = Episode(row, data)
    feedback, rejected, values = [], 0, []
    assert r['seed']==seed and r['behavior_version']==version
    files = sorted(folder.glob('turn-*.json'))
    assert len(files)==r['turns']
    for i,p in enumerate(files):
        record=read(p)
        assert record['turn']==i and record['seed']==seed and record['behavior_version']==version
        assert record['observation']==observation(ep, feedback, C['contract'])
        saved=dict(record)
        feedback,rejected=advance(ep,record,feedback,rejected)
        assert record==saved
        if record['assay_committed']:
            values.append(record['immediate_reward'])
    assert ep.terminal and values==r['immediate_rewards']
    assert all(r[k]==v for k,v in ep.score().items())
    return r


async def require_training_slot():
    rest=tinker.RestClient()
    q=tinker.types.SessionSearchRequest(owner=tinker.types.AccessibleSearchOwner(),
        statuses=[tinker.types.ActiveSessionStatusQuery()],limit=100)
    p=await asyncio.wait_for(rest.search_sessions(q),20)
    if p.next_cursor is not None:
        raise RuntimeError('Unable to confirm an available training slot')
    for s in p.sessions:
        d=await asyncio.wait_for(rest.get_session(s.session_id),20)
        if d.training_run_ids:
            raise RuntimeError('A Tinker training client is already active')


async def original_state():
    folder=OUT/'shared_initial'
    receipt=folder/'frozen.json'
    if receipt.is_file():return read(receipt)
    await require_training_slot()
    backend=NativeBackend(dict(C,display_name='ROR-gamma reward reversal: shared initialization'),
                          Meter(folder/'usage.json',1))
    progress=folder/'progress.json'
    state=read(progress)['state'] if progress.is_file() else None
    ok=False
    try:
        status('creating-shared-initial')
        await backend.connect(state)
        if state is None:
            state=await backend.save_state('initial')
            save(progress,dict(state=state))
        await backend.sampler_at(state)
        initial=dict(state=state,sampler=backend.sampler_paths[state])
        ok=True
    finally:
        await backend.close(ok)
    save(receipt,initial)
    return initial


async def train(label, initial, base, data):
    folder=OUT/label
    final=folder/'final.json'
    if final.exists():return read(final)
    await require_training_slot()
    pfile=folder/'progress.json'
    p=read(pfile) if pfile.is_file() else None
    row=dict(base,rewarded_route=label[-1])
    backend=NativeBackend(dict(C,display_name=f'ROR-gamma reward reversal: {label}'),
               Meter(folder/'usage.json',PLAN['max_groups_per_arm']*8*9+32))
    ok=False
    try:
        await backend.connect(p['checkpoint'] if p else initial['state'])
        if p is None:
            state=await backend.save_state('initialized')
            p=dict(checkpoint=state,updates=0,groups=0,restored_from=initial['state'])
            save(pfile,p)
        while p['updates']<PLAN['updates_per_arm']:
            check_stop()
            group=p['groups']
            if group>=PLAN['max_groups_per_arm']:
                raise RuntimeError(f'{label} hit its group limit before 10 updates')
            seeds=[PLAN['train_seed_base']+100*group+i for i in range(PLAN['rollouts_per_group'])]
            dest=folder/'training'/f'group-{group:03d}'
            status('sampling',arm=label,group=group,updates=p['updates'])
            client=await backend.sampler()
            rows,episodes=await backend.batch(client,dest,seeds,p['checkpoint'],row,data)
            advantages,audit=turn_advantages(rows,episodes,gamma=1.,assignment='reward_to_go',normalization='none')
            save(dest/'credit.json',audit)
            step=any(x!=0 for lane in advantages for x in lane)
            if step:
                status('backward',arm=label,group=group,updates=p['updates'])
                await backend.update(episodes,advantages,dest)
                p['checkpoint']=await backend.save_state(f'group-{group+1:03d}')
                p['updates']+=1
            p['groups']+=1
            save(dest/'metrics.json',dict(step=step,updates=p['updates'],summary=summarize(rows)))
            save(pfile,p)
            await backend.prune({p['checkpoint']},final=True)
        await backend.sampler_at(p['checkpoint'])
        result=dict(state=p['checkpoint'],sampler=backend.sampler_paths[p['checkpoint']],**p)
        ok=True
    finally:
        await backend.close(ok)
    save(final,result)
    return result


async def evaluate(policies, row, data, name):
    seeds=PLAN['baseline_and_evaluation_seeds']
    width=PLAN['eval_batch_size']
    meter=Meter(OUT/name/'usage.json', len(seeds)*len(policies)*9+32)
    backend=SamplingBackend(C,meter)
    rest=tinker.RestClient()
    backend.service=tinker.ServiceClient(display_name=f'ROR-gamma reward reversal: {name}')
    ok=False
    rows={label:[] for label in policies}
    try:
        clients={}
        for label,policy in policies.items():
            info=await meter.wait(rest.get_weights_info_by_tinker_path(policy['sampler']))
            if info.base_model!=FREE_MODEL:
                raise RuntimeError('Sampler does not use the configured free model')
            clients[label]=backend.limit(await meter.wait(backend.service.create_sampling_client(
                model_path=policy['sampler'])))
        for i in range(0,len(seeds),width):
            labels=list(policies)
            if (i//width)%2:labels.reverse()
            for label in labels:
                check_stop()
                policy=policies[label]
                status(name, arm=label, completed={k:len(v) for k,v in rows.items()})
                folder=OUT/name/label/f'batch-{i//width:02d}'
                block=seeds[i:i+width]
                await backend.batch(clients[label],folder,block,policy['state'],row,data)
                rows[label].extend(replay(folder/f'sample-{j:02d}',s,policy['state'],row,data)
                                   for j,s in enumerate(block))
        ok=True
    finally:
        await backend.close(ok)
    return rows


async def main():
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/'report.json').is_file():return
        for file,want in read(ROOT/'frozen-hashes.json').items():
            assert digest(ROOT/file)==want,file
        assert C['model']==FREE_MODEL and C['auxiliary_progress_weight']==0.
        row,data=load_environment()
        initial=await original_state()
        basepath=OUT/'baseline.json'
        if basepath.is_file():
            baseline=read(basepath)
        else:
            base=await evaluate({'untrained':initial},row,data,'baseline')
            baseline=summarize(base['untrained'])
            save(basepath,baseline)
        lo,hi=PLAN['untrained_route_A_share_bounds']
        within=baseline['A_share_among_valid'] is not None and lo<=baseline['A_share_among_valid']<=hi
        valid=baseline['route_A']+baseline['route_B']
        if not within or valid<PLAN['minimum_valid_first_choices']:
            save(OUT/'report.json',dict(status='balance_gate_failed',baseline=baseline))
            status('balance-gate-failed')
            return
        a=await train('reward_A',initial,row,data)
        b=await train('reward_B',initial,row,data)
        models={'reward_A':a,'reward_B':b}
        outcomes=await evaluate(models,row,data,'paired-evaluation')
        seeds=PLAN['baseline_and_evaluation_seeds']
        assert all([r['seed'] for r in v]==seeds for v in outcomes.values())
        reports={k:summarize(v) for k,v in outcomes.items()}
        shifts=dict(A=100*(reports['reward_A']['route_A_share']-baseline['route_A_share']),
                    B=100*(reports['reward_B']['route_B_share']-baseline['route_B_share']))
        enough=all(r['route_A']+r['route_B']>=PLAN['minimum_valid_first_choices'] for r in reports.values())
        save(OUT/'report.json',dict(status='complete',baseline=baseline,trained=reports,shifts_pp=shifts,
             passes_positive_control=enough and min(shifts.values())>=PLAN['minimum_directional_shift_pp'],
             comparison_seeds=seeds,checkpoints=models))
        status('complete')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True,help='Explicitly authorize live execution.')
    parser.parse_args()
    try:
        asyncio.run(main())
    except BaseException as error:
        save(OUT/'interruption.json',dict(type=type(error).__name__,reason=str(error),updated_at=time.time()))
        raise
