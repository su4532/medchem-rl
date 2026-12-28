"""Run the fixed-order ring-contraction diagnostic after explicit launch."""
import argparse
import asyncio
import fcntl
import math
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


def choice_counts(rows):
    n = len(rows)
    counts = Counter(r['first_choice'] or 'missing' for r in rows)
    valid = counts['A'] + counts['B']
    return dict(rollouts=n, route_A=counts['A'], route_B=counts['B'], missing=counts['missing'],
                route_A_share=counts['A']/n, route_B_share=counts['B']/n,
                A_share_among_valid=(counts['A']/valid if valid else None),
                full_routes=sum(r['termination']=='budget_exhausted' for r in rows),
                mean_terminal_reward=statistics.mean(r['training_reward'] for r in rows))


def paired_comparison(outcomes):
    untrained, trained = outcomes['untrained'], outcomes['trained']
    pairs = list(zip(untrained, trained, strict=True))
    assert [a['seed'] for a, _ in pairs] == PLAN['baseline_and_evaluation_seeds']
    assert all(a['seed'] == b['seed'] and a['first_display_order'] == b['first_display_order'] == 'AB'
               for a, b in pairs)
    summary = {label: choice_counts(rows) for label, rows in outcomes.items()}
    flips = Counter((a['first_choice'], b['first_choice']) for a, b in pairs)
    towards = sum(count for (a, b), count in flips.items() if a != 'A' and b == 'A')
    away = sum(count for (a, b), count in flips.items() if a == 'A' and b != 'A')
    discordant = towards + away
    p = min(1., 2 * sum(math.comb(discordant, i) for i in range(min(towards,away)+1)) / 2**discordant)
    shift = 100 * (towards-away)/len(pairs)
    return dict(choices=summary, shift_pp=shift, switches_toward=towards, switches_away=away,
                paired_exact_p=p, reached_20_pp=shift >= PLAN['minimum_directional_shift_pp'])


async def close_completed(backend, ok, folder):
    try:
        await backend.close(ok)
    except TimeoutError:
        save(folder/'session-close-timeout.json', dict(completed=ok, updated_at=time.time()))
        if not ok:
            raise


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


async def train(initial, base, data):
    label='ring-contraction'
    folder=OUT/label
    final=folder/'final.json'
    if final.exists():return read(final)
    await require_training_slot()
    pfile=folder/'progress.json'
    p=read(pfile) if pfile.is_file() else None
    row=dict(base,rewarded_route='A')
    backend=NativeBackend(dict(C,display_name=C['display_name']),
               Meter(folder/'usage.json',PLAN['max_groups_per_arm']*C['group_size']*3+32))
    ok=False
    try:
        provider=await backend.connect(p['checkpoint'] if p else initial['state'])
        save(folder/'provider-info.json',provider)
        if p is None:
            state=await backend.save_state('initialized')
            p=dict(checkpoint=state,updates=0,groups=0,restored_from=initial['state'])
            save(pfile,p)
        while p['updates']<PLAN['updates_per_arm'] and p['groups']<PLAN['max_groups_per_arm']:
            check_stop()
            group=p['groups']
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
            save(dest/'metrics.json',dict(step=step,updates=p['updates'],summary=choice_counts(rows)))
            save(pfile,p)
            await backend.prune({p['checkpoint']},final=True)
        status('publishing-evaluation-snapshot',arm=label,updates=p['updates'],groups=p['groups'])
        await backend.sampler_at(p['checkpoint'])
        result=dict(state=p['checkpoint'],sampler=backend.sampler_paths[p['checkpoint']],**p)
        save(final,result)
        ok=True
    finally:
        await close_completed(backend,ok,folder)
    return result


async def evaluate(policies, row, data, name):
    seeds=PLAN['baseline_and_evaluation_seeds']
    width=PLAN['eval_batch_size']
    meter=Meter(OUT/name/'usage.json', len(seeds)*len(policies)*3+32)
    backend=SamplingBackend(C,meter)
    rest=tinker.RestClient()
    backend.service=tinker.ServiceClient(display_name=f'ROR-gamma fixed-order choice: {name}')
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
        await close_completed(backend,ok,OUT/name)
    return rows


async def main():
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT/'report.json').is_file():return
        for file,want in read(ROOT/'frozen-hashes.json').items():
            assert digest(ROOT/file)==want,file
        assert C['model']==FREE_MODEL and C['auxiliary_progress_weight']==0.
        row,data=load_environment()
        initial=read(ROOT/'private/shared-initial.json')
        trained=await train(initial,row,data)
        policies={'untrained':initial,'trained':trained}
        name='paired-evaluation'
        outcomes=await evaluate(policies,row,data,name)
        width=PLAN['eval_batch_size']
        for i,seed in enumerate(PLAN['baseline_and_evaluation_seeds']):
            left,right=(read(OUT/name/label/f'batch-{i//width:02d}'/
                             f'sample-{i%width:02d}'/'turn-000.json') for label in policies)
            assert left['seed']==right['seed']==seed
            for key in ('messages','input_ids','observation','sampling_params'):
                assert left[key]==right[key], f'Paired evaluation mismatch in {key}'
            assert [item['compound_id'] for item in left['observation']['available_choices']]==PLAN['first_display_order']
        save(OUT/'report.json',dict(status='complete',assays=1,prompt_assay_allowance=3,order=PLAN['first_display_order'],
             training_updates=trained['updates'],training_groups=trained['groups'],
             comparison=paired_comparison(outcomes),checkpoints=policies))
        status('complete',updates=trained['updates'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True,help='Explicitly authorize live execution.')
    parser.parse_args()
    try:
        asyncio.run(main())
    except BaseException as error:
        save(OUT/'interruption.json',dict(type=type(error).__name__,reason=str(error),updated_at=time.time()))
        raise
