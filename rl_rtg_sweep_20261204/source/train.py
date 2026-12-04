"""Multi-campaign elite-recall coordinator. Default CLI actions are offline.

preflight: hashes/splits/budget checks and cheap train/validation baselines.
train: explicit live Tinker training, with automatic baseline and validation.
test: explicit one-time held-out comparison of base and validation-selected model.
See ../README.txt for setup, caps, smoke test, resume, and known limitations.
"""
import argparse
import asyncio
from collections import defaultdict
import fcntl
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import time

from environment import Episode, digest, save, distances, graph
from credit import turn_advantages

ROOT = Path(__file__).resolve().parents[1]
FREE_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


def read(path): return json.loads(Path(path).read_text())


def load_panel(panel):
    manifest = read(panel/'manifest.json'); splits = read(panel/'splits.json')
    rows = {r['environment_id']: r for r in manifest['environments']}
    pools = {}
    for eid, row in rows.items():
        path = panel/row['file']
        if digest(path) != row['sha256']: raise ValueError('Changed input: '+eid)
        pools[eid] = json.loads(gzip.decompress(path.read_bytes()))
        if row['total_budget'] != len(pools[eid]['nodes'])//20:
            raise ValueError('Not the frozen 5% budget')
    ids = [eid for split in ['train', 'validation', 'test'] for eid in splits[split]]
    if len(ids) != len(set(ids)) or set(ids) != set(rows): raise ValueError('Invalid/disjoint split membership')
    for field in ['provenance_group', 'target']:
        seen = {}
        for split in ['train', 'validation', 'test']:
            for eid in splits[split]:
                key = rows[eid][field].strip().casefold()
                if key in seen and seen[key] != split: raise ValueError('Cross-split '+field)
                seen[key] = split
    seen = {}
    for split in ['train', 'validation', 'test']:
        for eid in splits[split]:
            for node in pools[eid]['nodes']:
                s = node['smiles']
                if s in seen and seen[s] != split: raise ValueError('Cross-split identical recorded SMILES')
                seen[s] = split
    return rows, pools, splits


def validate_config(c):
    if c['model'] != FREE_MODEL or c['contract'] != 'elite_recall' or c['assay_budget_percent'] not in (5,10):
        raise ValueError('Sweep requires free Inkling, elite recall, and 5% or 10% budget')
    for key in ['group_size', 'max_groups', 'target_updates', 'eval_repeats', 'eval_every_groups',
                'max_new_tokens',
                'baseline_repeats', 'test_max_sample_calls', 'test_max_completion_tokens', 'test_eval_repeats']:
        if not isinstance(c[key], int) or isinstance(c[key], bool) or c[key] <= 0:
            raise ValueError('Invalid positive bound: '+key)
    for key in ['max_sample_calls', 'max_completion_tokens', 'zero_signal_patience']:
        if c[key] is not None and (type(c[key]) is not int or c[key] <= 0): raise ValueError('Invalid optional bound: '+key)
    for key in ['wall_hours', 'test_wall_hours']:
        if c[key] is None and key == 'wall_hours': continue
        if not isinstance(c[key], (int, float)) or isinstance(c[key], bool) or not math.isfinite(c[key]) or c[key] <= 0:
            raise ValueError('Invalid wall time cap: '+key)
    if c['group_size'] < 2: raise ValueError('Group-relative training requires multiple attempts')
    if c['max_new_tokens'] != 4096 or c['max_sequence_tokens'] != 65536:
        raise ValueError('Renderer/response contract is pinned to 4096 / 65536 tokens')
    if c['clip'] != .2: raise ValueError('Audited loss callback uses a fixed 0.2 clip')
    if c.get('credit_assignment') not in ('reward_to_go','terminal') or c.get('gamma') != 1.:
        raise ValueError('Sweep requires supported undiscounted credit')
    if c.get('advantage_normalization','none') not in ('none','std'): raise ValueError('Unknown normalization')
    if c.get('temperature') != 1 or c.get('top_p') != 1 or c.get('top_k') != -1: raise ValueError('Likelihood guard requires unmodified policy sampling')
    if not 0 < c['learning_rate'] <= 1e-5: raise ValueError('Unsupported learning rate')
    if not 0 <= c.get('auxiliary_progress_weight',0) <= .05: raise ValueError('Unbounded auxiliary reward')
    limit = c.get('validation_campaign_limit')
    if limit is not None and (type(limit) is not int or not 1 <= limit <= 10):
        raise ValueError('Invalid validation campaign limit')


def configured_rows(rows, pools, config):
    """Frozen manifests retain original 5%; active budgets are copied, never mutated."""
    return {eid: dict(row, total_budget=len(pools[eid]['nodes'])*config['assay_budget_percent']//100,
                      additional_assays=len(pools[eid]['nodes'])*config['assay_budget_percent']//100-1)
            for eid,row in rows.items()}


def unreachable_training(rows, pools, ids):
    """Exact existence of any elite reachable under active budget and 1/2/3 jumps."""
    excluded=set()
    for eid in ids:
        data=pools[eid];row=rows[eid]
        exact={n['id']:n['measurement']['p_activity'] for n in data['nodes']
               if n['measurement'].get('relation','=')=='=' and n['measurement'].get('p_activity') is not None}
        cutoff=max(exact.values())-math.log10(3)-1e-10
        d=distances(graph(data),row['start_id'])
        if not any(v>=cutoff and n in d and math.ceil(d[n]/3)<=row['total_budget']-1 for n,v in exact.items()):
            excluded.add(eid)
    return excluded


def campaign_order(ids, seed):
    result = sorted(ids); random.Random(seed).shuffle(result); return result


def aggregate(results):
    by_env = defaultdict(list)
    for result in results: by_env[result['environment_id']].append(result)
    fields = ['elite_recall_percent', 'starting_elite_recall_percent', 'within_episode_recall_change_pp',
              'elite_recovered', 'training_reward', 'pactivity_gain', 'measurements']
    per = {eid: {k: statistics.mean(r[k] for r in values) for k in fields} for eid, values in by_env.items()}
    return dict(environments=len(per), episodes=len(results),
        **{'mean_'+k: statistics.mean(v[k] for v in per.values()) for k in fields},
        any_elite_hits=sum(r['success'] for r in results),
        any_elite_hit_rate=statistics.mean(r['success'] for r in results),
        protocol_failures=sum(r['termination'] == 'protocol_failure' for r in results),
        output_limits=sum(r['termination'] == 'output_limit' for r in results),
        per_environment=per, aggregation='Equal environment weight, then equal episode weight within environment')


def baseline_episode(row, pool, seed, policy):
    rng = random.Random(seed); ep = Episode(row, pool)
    while not ep.terminal:
        choices = [(ep.to_node[o['compound_id']], k) for o in ep.options() for k in o['available_exact_jumps']]
        if policy == 'best_measured':
            def value(n):
                m = ep.nodes[n]['measurement']
                return m['p_activity'] if m.get('relation', '=') == '=' and m.get('p_activity') is not None else -math.inf
            best = max(value(n) for n, _ in choices)
            choices = [(n, k) for n, k in choices if value(n) == best]
        elif policy != 'random': raise ValueError(policy)
        node, jumps = rng.choice(choices)
        ep.step(dict(action='branch', branch_compound_id=ep.to_id[node], exact_jumps=jumps, rationale='Choose legal branch.'))
        candidate = rng.choice(ep.observation()['available_choices'])['compound_id']
        ep.step(dict(action='assay', compound_id=candidate, rationale='Choose unmeasured candidate.'))
    return dict(environment_id=row['environment_id'], seed=seed, **ep.score())


def preflight(panel, config, output):
    validate_config(config); rows, pools, splits = load_panel(panel)
    rows = configured_rows(rows, pools, config)
    # Test labels are inspected for input validity only, never evaluated or used to choose the model.
    stats = []
    for eid, row in rows.items():
        ep = Episode(row, pools[eid]); score = ep.score()
        stats.append(dict(environment_id=eid, elite_count=score['elite_count'], total_budget=row['total_budget']))
    output.mkdir(parents=True, exist_ok=True)
    for split in ['train', 'validation']:
        for policy in ['random', 'best_measured']:
            results = [baseline_episode(rows[eid], pools[eid], config['seed']+3000000+i, policy)
                       for eid in splits[split] for i in range(config['baseline_repeats'])]
            save(output/f'{split}-{policy}.json', dict(summary=aggregate(results), episodes=results))
    report = dict(status='PASS', split_sizes={s: len(splits[s]) for s in ['train', 'validation', 'test']},
        inputs=stats, diagnostics=read(panel/'diagnostics.json'),
        caps={k: config[k] for k in ['max_groups', 'target_updates', 'max_sample_calls', 'max_completion_tokens', 'wall_hours']},
        sample_call_note='Caps bound SDK sample invocations, not hidden SDK transport retries. No paid-model fallback.',
        test_policy='No test policy rollouts until explicit test command; baseline and selected model use paired seeds.')
    save(output/'preflight.json', report); return report


class Capped(RuntimeError): pass


class Meter:
    def __init__(self, path, config):
        self.path, self.config = path, config
        self.state = read(path) if path.exists() else dict(started_at=time.time(), sample_calls=0, completion_tokens=0, reserved_tokens=0)
        # Charge an interrupted in-flight request at its full allowance on restart.
        self.state['completion_tokens'] += self.state['reserved_tokens']; self.state['reserved_tokens'] = 0
        save(path, self.state)

    def check(self):
        if shutil.disk_usage(self.path.parent).free < 3*1024**3:
            raise RuntimeError('Less than 3 GiB local disk headroom; interrupted evidence preserved')
        hours=self.config['wall_hours']
        if hours is not None and time.time()-self.state['started_at'] >= hours*3600: raise Capped('wall time cap')

    async def wait(self, operation):
        hours=self.config['wall_hours']
        remaining = hours*3600-(time.time()-self.state['started_at']) if hours is not None else self.config['operation_timeout_seconds']
        try: return await asyncio.wait_for(operation, timeout=max(.001, remaining))
        except TimeoutError as exc:
            if hours is not None: raise Capped('wall time cap during API operation') from exc
            raise RuntimeError('Individual API operation timed out; resume from committed checkpoint') from exc

    def reserve(self, tokens):
        self.check()
        if self.config['max_sample_calls'] is not None and self.state['sample_calls'] >= self.config['max_sample_calls']: raise Capped('sample call cap')
        if self.config['max_completion_tokens'] is not None and self.state['completion_tokens']+self.state['reserved_tokens']+tokens > self.config['max_completion_tokens']:
            raise Capped('completion token cap')
        self.state['sample_calls'] += 1; self.state['reserved_tokens'] += tokens; save(self.path, self.state)

    def settle(self, reserved, used):
        self.state['reserved_tokens'] -= reserved; self.state['completion_tokens'] += used; save(self.path, self.state)


def freeze(run_dir, panel, config):
    validate_config(config)
    metadata = dict(configuration=config, panel_manifest_sha256=digest(panel/'manifest.json'),
        splits_sha256=digest(panel/'splits.json'),
        diagnostics_sha256=digest(panel/'diagnostics.json'),
        sources={p.name: digest(p) for p in sorted((ROOT/'source').glob('*.py'))})
    path = run_dir/'experiment.json'
    if path.exists() and read(path) != metadata: raise ValueError('Frozen run drift; use a new run directory')
    save(path, metadata)


class Experiment:
    def __init__(self, run_dir, panel, config, backend_factory):
        self.root, self.panel, self.c = run_dir, panel, config
        run_dir.mkdir(parents=True, exist_ok=True); freeze(run_dir, panel, config)
        self.rows, self.pools, self.splits = load_panel(panel)
        self.rows = configured_rows(self.rows, self.pools, config)
        if not set(config.get('probe_environment_ids',[]))<=set(self.splits['validation']):
            raise ValueError('Probe campaigns must be validation-only')
        self.meter = Meter(run_dir/'usage.json', config)
        self.backend = backend_factory(config, self.meter)
        self.progress_path = run_dir/'progress.json'
        self.p = read(self.progress_path) if self.progress_path.exists() else None
        pending = run_dir/'pending-update.json'
        if pending.exists():
            intent = read(pending)
            if self.p is None or self.p['completed_groups'] <= intent['group']:
                if not config.get('recover_pending_from_checkpoint') or self.p is None or intent['previous_checkpoint'] != self.p['checkpoint']:
                    raise RuntimeError('Uncommitted optimizer attempt; inspect pending-update.json before manual recovery. No blind retry.')
                # connect() below ALWAYS creates a fresh client from this immutable
                # committed optimizer checkpoint. Tentative remote state is discarded.
                group=run_dir/'training'/f"group-{intent['group']:03d}"
                archive=group/'attempts'/str(time.time_ns());archive.mkdir(parents=True)
                for name in ['credit.json','likelihood-audit.json','forward-backward.json','optimizer.json','metrics.json']:
                    src=group/name
                    if src.exists():
                        (archive/name).write_bytes(src.read_bytes());src.unlink()
                if (group/'backward-chunks').exists():
                    shutil.move(str(group/'backward-chunks'),str(archive/'backward-chunks'))
                save(archive/'recovery.json',dict(intent=intent,restore_checkpoint=self.p['checkpoint'],
                     rule='Discard uncommitted remote state; restore saved weights AND optimizer into fresh client; replay cached rollouts once.'))
            pending.unlink()

    def commit(self): save(self.progress_path, self.p)

    async def evaluate(self, split, phase, checkpoint):
        folder = self.root/'evaluations'/phase
        path = folder/'summary.json'
        ids = self.c['probe_environment_ids'] if split == 'probe' else self.splits[split]
        if split == 'validation' and self.c.get('validation_campaign_limit'):
            ids = ids[:self.c['validation_campaign_limit']]
        repeats = self.c['test_eval_repeats'] if split == 'test' else self.c['eval_repeats']
        if path.exists():
            receipt = read(folder/'receipt.json')
            if receipt != dict(split=split, checkpoint=checkpoint): raise ValueError('Evaluation policy mismatch')
            summary=read(path)
            if summary['episodes']!=len(ids)*repeats or summary['environments']!=len(ids):
                raise ValueError('Cached evaluation count mismatch')
            return summary
        save(folder/'receipt.json', dict(split=split, checkpoint=checkpoint))
        client = await self.backend.sampler_at(checkpoint)
        results = []
        async def one(eid):
            repeats = self.c['test_eval_repeats'] if split == 'test' else self.c['eval_repeats']
            seeds = [self.c['seed']+2000000+self.c.get('evaluation_seed_offset',0)+i for i in range(repeats)]
            batch, _ = await self.backend.batch(client, folder/eid, seeds, checkpoint, self.rows[eid], self.pools[eid])
            return batch
        batches=await asyncio.gather(*(one(eid) for eid in ids),return_exceptions=True)
        for batch in batches:
            if isinstance(batch,BaseException):raise batch
            results.extend(batch)
        summary = aggregate(results); save(path, summary); return summary

    def select(self, summary, checkpoint, label):
        score = summary['mean_elite_recall_percent']
        old = self.p.get('best')
        if old is None or score > old['validation_recall_percent']:
            self.p['best'] = dict(checkpoint=checkpoint, validation_recall_percent=score, label=label)
        self.p['last_validated_group'] = self.p['completed_groups']; self.commit()
        save(self.root/'best.json', self.p['best'])

    async def train(self):
        ok = False
        try:
            if self.p and self.p.get('status') in ['target_updates', 'group_cap', 'no_signal', 'epoch_complete']:
                ok = True; return self.p
            info = await self.backend.connect(self.p['checkpoint'] if self.p else None)
            save(self.root/'provider-info.json', info)
            if self.p is None:
                initial = await self.backend.save_state('initial')
                self.p = dict(checkpoint=initial, initial_checkpoint=initial, completed_groups=0, updates=0,
                              zero_signal_groups=0, last_validated_group=-1, status='running')
                self.commit()
            baseline = await self.evaluate('validation', 'base-validation', self.p['initial_checkpoint'])
            if not self.p.get('best'): self.select(baseline, self.p['initial_checkpoint'], 'base')
            if self.p['completed_groups'] > self.p['last_validated_group'] and (
                    self.c.get('force_validation_on_resume') or self.p['completed_groups'] % self.c['eval_every_groups'] == 0 or self.p['updates'] >= self.c['target_updates']):
                score = await self.evaluate('validation', f"group-{self.p['completed_groups']:03d}", self.p['checkpoint'])
                self.select(score, self.p['checkpoint'], f"group-{self.p['completed_groups']:03d}")
            excluded = unreachable_training(self.rows, self.pools, self.splits['train']) if self.c.get('skip_unreachable_training') else set()
            order = campaign_order([e for e in self.splits['train'] if e not in excluded], self.c['seed'])
            if self.c.get('campaign_prefix'):
                prefix = self.c['campaign_prefix']
                if len(set(prefix)) != len(prefix) or not set(prefix) <= set(order): raise ValueError('Invalid training prefix')
                order = prefix + [e for e in order if e not in prefix]
            if not order: raise ValueError('No reachable training campaigns')
            save(self.root/'training-schedule.json', dict(order=order, excluded=sorted(excluded & set(self.splits['train']))))
            for group in range(self.p['completed_groups'], self.c['max_groups']):
                if self.p['updates'] >= self.c['target_updates']: break
                if self.c['zero_signal_patience'] is not None and self.p['zero_signal_groups'] >= self.c['zero_signal_patience']: break
                self.meter.check()
                eid = order[group % len(order)]
                folder = self.root/'training'/f'group-{group:03d}'
                seeds = [self.c['seed']+100000+group*100+i for i in range(self.c['group_size'])]
                client = await self.backend.sampler()
                results, episodes = await self.backend.batch(client, folder, seeds, self.p['checkpoint'], self.rows[eid], self.pools[eid])
                if len(results) != self.c['group_size'] or {r['environment_id'] for r in results} != {eid}:
                    raise ValueError('Training group must contain only the selected campaign')
                rewards = [r['training_reward'] for r in results]
                advantages, credit_audit = turn_advantages(results, episodes, self.c['gamma'], self.c.get('credit_assignment','reward_to_go'), self.c.get('advantage_normalization','none'))
                save(folder/'credit.json', credit_audit)
                mixed = any(a != 0 for lane in advantages for a in lane)
                metric = dict(group=group, environment_id=eid, rewards=rewards, advantages=advantages,
                              optimizer_step=mixed, zero_reward_group=all(r == 0 for r in rewards))
                if mixed:
                    intent = dict(group=group, previous_checkpoint=self.p['checkpoint'], environment_id=eid)
                    save(self.root/'pending-update.json', intent)
                    await self.backend.update(episodes, advantages, folder)
                    checkpoint = await self.backend.save_state(f'group-{group:03d}')
                    self.p.update(checkpoint=checkpoint, updates=self.p['updates']+1)
                self.p.update(completed_groups=group+1,
                    zero_signal_groups=self.p['zero_signal_groups']+1 if not mixed else 0)
                save(folder/'metrics.json', dict(metric, updates=self.p['updates'], checkpoint=self.p['checkpoint']))
                self.commit()
                (self.root/'pending-update.json').unlink(missing_ok=True)
                if (group+1) % self.c['eval_every_groups'] == 0:
                    summary = await self.evaluate('validation', f'group-{group+1:03d}', self.p['checkpoint'])
                    self.select(summary, self.p['checkpoint'], f'group-{group+1:03d}')
                elif self.c.get('probe_every_groups') and (group+1) % self.c['probe_every_groups'] == 0:
                    await self.evaluate('probe', f'probe-group-{group+1:03d}', self.p['checkpoint'])
                if hasattr(self.backend,'prune'):
                    await self.backend.prune({self.p['checkpoint'],self.p['initial_checkpoint'],self.p['best']['checkpoint']})
            if self.p['completed_groups'] != self.p['last_validated_group']:
                label = f"group-{self.p['completed_groups']:03d}"
                summary = await self.evaluate('validation', label, self.p['checkpoint'])
                self.select(summary, self.p['checkpoint'], label)
            status = ('target_updates' if self.p['updates'] >= self.c['target_updates'] else
                      'no_signal' if self.c['zero_signal_patience'] is not None and self.p['zero_signal_groups'] >= self.c['zero_signal_patience'] else 'epoch_complete')
            self.p.update(status=status); self.commit(); ok = True
            save(self.root/'report.json', dict(progress=self.p, baseline_validation=baseline,
                best=self.p['best'], usage=self.meter.state,
                warning='Exploratory validation selection; sweep supervisor gates locked new-holdout evaluation.'))
            if hasattr(self.backend,'prune'):
                await self.backend.prune({self.p['initial_checkpoint'],self.p['best']['checkpoint']}, final=True)
            return self.p
        except Capped as exc:
            if self.p:
                self.p.update(status='capped', cap_reason=str(exc)); self.commit()
            save(self.root/'interruption.json', dict(type='Capped', reason=str(exc)))
            return self.p
        except BaseException as exc:
            save(self.root/'interruption.json', dict(type=type(exc).__name__, reason=str(exc)))
            raise
        finally: await self.backend.close(ok)

    async def test(self):
        if not self.p or self.p.get('status') not in ['target_updates', 'group_cap', 'no_signal', 'capped', 'epoch_complete'] or not self.p.get('best'):
            raise ValueError('Training must finish and select a validation checkpoint before test')
        path = self.root/'test-comparison.json'
        if path.exists(): return read(path)
        # Separate fixed cap for one explicit final comparison; not another training allocation.
        test_config = dict(self.c, wall_hours=self.c['test_wall_hours'],
                           max_sample_calls=self.c['test_max_sample_calls'], max_completion_tokens=self.c['test_max_completion_tokens'])
        self.meter = Meter(self.root/'test-usage.json', test_config); self.backend.meter = self.meter
        ok = False
        try:
            await self.backend.connect(self.p['best']['checkpoint'])
            base = await self.evaluate('test', 'base-test', self.p['initial_checkpoint'])
            selected = await self.evaluate('test', 'selected-test', self.p['best']['checkpoint'])
            controls = {}
            for policy in ['random', 'best_measured']:
                results = [baseline_episode(self.rows[eid], self.pools[eid], self.c['seed']+3000000+i, policy)
                           for eid in self.splits['test'] for i in range(self.c['baseline_repeats'])]
                controls[policy] = aggregate(results)
            report = dict(base=base, selected=selected, controls=controls, selected_checkpoint=self.p['best'],
                recall_change_pp=selected['mean_elite_recall_percent']-base['mean_elite_recall_percent'],
                caveat='One fixed campaign split; small sample; not pristine external or scaffold-disjoint data.')
            save(path, report); ok = True; return report
        finally: await self.backend.close(ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'train', 'test'])
    parser.add_argument('--panel', type=Path, default=ROOT/'panel')
    parser.add_argument('--config', type=Path, default=ROOT/'multicampaign.json')
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(); config = read(args.config)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir/'worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.command == 'preflight':
            result = preflight(args.panel, config, args.run_dir/'offline')
        else:
            from provider import Backend
            experiment = Experiment(args.run_dir, args.panel, config, Backend)
            if not (args.run_dir/'offline/preflight.json').exists():
                preflight(args.panel, config, args.run_dir/'offline')
            result = asyncio.run(getattr(experiment, args.command)())
        if args.command == 'preflight':
            result = {k: result[k] for k in ['status', 'split_sizes', 'caps']}
        print(json.dumps(result, indent=2))


if __name__ == '__main__': main()
