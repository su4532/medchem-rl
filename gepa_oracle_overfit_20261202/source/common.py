"""Shared serialization and frozen experiment paths; no provider imports."""
import gzip
import hashlib
import json
from pathlib import Path
from environment import canonical, digest, save

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def read(path):
    return json.loads(Path(path).read_text())


def seed_for(seed, turn):
    return int(hashlib.sha256(f'matched-v1:{seed}:{turn}'.encode()).hexdigest()[:15], 16)


def load_panel():
    manifest = read(ROOT/'panel/manifest.json')
    rows, pools = {}, {}
    for row in manifest['environments']:
        path = ROOT/'panel'/row['file']
        if digest(path) != row['sha256']:
            raise ValueError('Frozen input hash mismatch: '+row['environment_id'])
        rows[row['environment_id']] = row
        pools[row['environment_id']] = json.loads(gzip.decompress(path.read_bytes()))
    return rows, pools


def validate_strategy(strategy):
    if not isinstance(strategy, str) or not strategy.strip() or len(strategy) > 6000:
        raise ValueError('Strategy must contain 1–6000 characters')
    return strategy


def messages(observation, strategy):
    from environment import SYSTEM, INSTRUCTIONS
    validate_strategy(strategy)
    # The editable component never replaces the fixed task contract.
    system = (SYSTEM+'\n\nOptional chemical selection strategy:\n'+strategy+
              '\n\nFixed task rules (authoritative over the strategy):\n'+INSTRUCTIONS)
    return [dict(role='system', content=system), dict(role='user', content=canonical(observation))]


def instances(ids, repeats, seed_base, split):
    return [dict(environment_id=eid, seed=seed_base+1000*i+j, repeat=j, split=split)
            for i, eid in enumerate(ids) for j in range(repeats)]


def summarize(results):
    if not results:
        raise ValueError('Cannot summarize an empty evaluation')
    per_environment = {}
    for eid in sorted({r['environment_id'] for r in results}):
        rs = [r for r in results if r['environment_id'] == eid]
        per_environment[eid] = dict(episodes=len(rs), elite_count=rs[0]['elite_count'],
            total_budget=rs[0]['total_budget'],
            mean_elite_recovered=sum(r['elite_recovered'] for r in rs)/len(rs),
            starting_elite_recall_percent=sum(r['starting_elite_recall_percent'] for r in rs)/len(rs),
            final_elite_recall_percent=sum(r['elite_recall_percent'] for r in rs)/len(rs),
            recall_change_pp=sum(r['within_episode_recall_change_pp'] for r in rs)/len(rs),
            any_elite_hit_percent=100*sum(r['success'] for r in rs)/len(rs),
            mean_assays=sum(r['measurements'] for r in rs)/len(rs),
            protocol_failures=sum(r['termination'] in ('protocol_failure','output_limit') for r in rs))
    values = list(per_environment.values())
    out = dict(episodes=len(results), environments=len(values), per_environment=per_environment,
        aggregation='Mean across environments of the mean across rollout repeats; percentages',
        assay_budget_percent=10)
    for field in ('starting_elite_recall_percent','final_elite_recall_percent','recall_change_pp',
                  'any_elite_hit_percent','mean_assays'):
        out[field] = sum(r[field] for r in values)/len(values)
    out['protocol_failures'] = sum(r['protocol_failures'] for r in values)
    return out
