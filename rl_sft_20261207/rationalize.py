"""Oracle-action rationalization data (STaR-style) for Inkling SFT.

States: on-policy decision states from saved TRAIN-campaign rollouts, rebuilt by
replaying their accepted prior_decisions in the frozen Episode.
Label: evaluator-side clairvoyant next action (nearest unmeasured elite routing),
computed from TRAIN-campaign labels only.
Generation: base Inkling sees the visible observation plus `reference_decision`
and is asked to reason from visible evidence and return that decision.
Kept only if the parsed action equals the oracle action exactly, the model
ended normally, and the output never refers to the reference.
Training example = UNHINTED prompt tokens + the sampled reasoning/answer tokens,
so the chain of thought and final answer remain the model's own and congruent.
"""
import argparse, asyncio, glob, json, os, random, re, sys
from collections import deque, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'rl_rtg_sweep_20261204/source'))
import tinker
from tml_renderers import renderers
from environment import Episode, InvalidAction, parse, graph, distances
from train import load_panel as _load_panel
from provider import render, final_text, FREE_MODEL

RES = Path.home() / 'cluster-results/local/medchem-rl'
STATE_SOURCES = ['rtg-followup-20261206/screens/*/training/group-*/sample-*/turn-*.json',
                 'rtg-sweep-20261204/screens/*/training/group-*/sample-*/turn-*.json',
                 'rtg-full-20261203/full/training/group-*/sample-*/turn-*.json']
HINT = ('A reference decision for this stage is given in reference_decision. Using only the visible assay history, '
        'structures and options, work out why this is a strong choice for recovering many elite compounds, then return '
        'exactly that decision (same action and IDs) with your own one-sentence rationale. Do not mention the reference '
        'decision, a hint, or that a choice was given, in your reasoning or rationale.')
LEAK = re.compile(r'reference|hint|was given|been given|provided decision|told to|instructed to', re.I)
CONFIG = dict(max_new_tokens=4096, max_sequence_tokens=65536, contract='elite_recall')


def elites_of(ep):
    import math
    exact = {n: x['measurement']['p_activity'] for n, x in ep.nodes.items()
             if x['measurement'].get('relation', '=') == '=' and x['measurement'].get('p_activity') is not None}
    cut = max(exact.values()) - math.log10(3) - 1e-10
    return {n for n, v in exact.items() if v >= cut}


def oracle(ep, elites):
    measured = set(ep.measured)
    targets = elites - measured
    if not targets:
        return None
    if ep.branch is None:
        parents = {n: None for n in ep.measured}; q = deque(ep.measured); tgt = None
        while q:
            u = q.popleft()
            if u in targets: tgt = u; break
            for v in sorted(ep.adj[u]):
                if v not in parents: parents[v] = u; q.append(v)
        if tgt is None:
            return None
        path = [tgt]
        while parents[path[-1]] is not None: path.append(parents[path[-1]])
        path.reverse()
        return dict(action='branch', branch_compound_id=ep.to_id[path[0]], exact_jumps=min(3, len(path) - 1))
    b = ep.to_node[ep.branch['branch_compound_id']]
    cands = ep.shell(b, ep.branch['exact_jumps'])
    hits = [c for c in cands if c in targets]
    if hits:
        return dict(action='assay', compound_id=min(ep.to_id[c] for c in hits))
    # distance from every node to the nearest unmeasured elite
    dist = {t: 0 for t in targets}; q = deque(targets)
    while q:
        u = q.popleft()
        for v in ep.adj[u]:
            if v not in dist: dist[v] = dist[u] + 1; q.append(v)
    reach = [c for c in cands if c in dist]
    if not reach:
        return None
    best = min(dist[c] for c in reach)
    return dict(action='assay', compound_id=min(ep.to_id[c] for c in reach if dist[c] == best))


def elite_dist(ep, targets):
    """Graph distance from every node to its nearest unmeasured elite."""
    dist = {t: 0 for t in targets}; q = deque(targets)
    while q:
        u = q.popleft()
        for v in ep.adj[u]:
            if v not in dist: dist[v] = dist[u] + 1; q.append(v)
    return dist


def value_of(ep, targets, action):
    """Evaluator-only score of a legal action: higher is closer to a new elite.

    assay: +1000 if the measured endpoint is itself an unmeasured elite,
           else -(distance from that endpoint to the nearest unmeasured elite).
    branch: best such score available in the committed shell (what the branch
           makes reachable at the next stage).
    """
    dist = elite_dist(ep, targets)
    far = -10 ** 6
    if action.get('action') == 'assay':
        n = ep.to_node.get(action.get('compound_id'))
        if n is None: return far
        return 1000 if n in targets else -dist.get(n, 10 ** 5)
    n = ep.to_node.get(action.get('branch_compound_id'))
    k = action.get('exact_jumps')
    if n is None or k not in (1, 2, 3): return far
    shell = ep.shell(n, k)
    if not shell: return far
    # Prefer shells containing more unmeasured elites; otherwise get closer to one.
    inside = [c for c in shell if c in targets]
    if inside: return 1000 + len(inside)
    return max(-dist.get(c, 10 ** 5) for c in shell)


def optimal_value(ep, targets):
    """Best value_of over every legal action at this state (evaluator-only)."""
    if ep.branch is None:
        acts = [dict(action='branch', branch_compound_id=o['compound_id'], exact_jumps=k)
                for o in ep.options() for k in o['available_exact_jumps']]
    else:
        b = ep.to_node[ep.branch['branch_compound_id']]
        acts = [dict(action='assay', compound_id=ep.to_id[c]) for c in ep.shell(b, ep.branch['exact_jumps'])]
    return max((value_of(ep, targets, x) for x in acts), default=None)


def rebuild(rows, data, obs):
    row = dict(rows[obs_env(obs)])
    row['total_budget'] = obs['total_measurements_allowed']
    ep = Episode(row, data[row['environment_id']])
    for a in obs['prior_decisions']:
        ep.step(a)
    return ep


ENV_OF = {}
def obs_env(obs):
    return ENV_OF[id(obs)]


def matches(action, target):
    return all(action.get(k) == v for k, v in target.items())


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(RES / 'sft-20261207/rationalized'))
    ap.add_argument('--states', type=int, default=3000)
    ap.add_argument('--samples', type=int, default=2)
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--model-path', default=None, help='sampler weights; default base Inkling')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--mode', choices=['rejection','hinted','bestofn'], default='rejection',
                    help='rejection: sample the ordinary prompt and keep rollouts whose action equals the oracle '
                         '(chain of thought is fully the model\'s own). hinted: show reference_decision (leaks into CoT).')
    a = ap.parse_args()
    os.environ.setdefault('TINKER_API_KEY', (Path.home() / '.config/tinker/api-key').read_text().strip())
    splits = json.load(open(REPO / 'rl_followup_20261206/panel/splits.json'))
    train = set(splits['train'])
    rows, data, _splits = _load_panel(REPO / 'rl_followup_20261206/panel')[:3]
    # only train-split pools are ever used below
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    files = [f for p in STATE_SOURCES for f in glob.glob(str(RES / p))]
    rng.shuffle(files)
    per_env = defaultdict(int); cap = max(10, a.states // 40); states = []
    for f in files:
        if len(states) >= a.states: break
        t = json.load(open(f))
        obs = t.get('observation')
        if not obs or obs.get('correction_feedback'):
            continue
        env = f.split('/group-')[0]
        rec = json.load(open(Path(f).parent / 'result.json')) if (Path(f).parent / 'result.json').exists() else None
        if rec is None or rec['environment_id'] not in train or per_env[rec['environment_id']] >= cap:
            continue
        per_env[rec['environment_id']] += 1
        states.append((rec['environment_id'], obs, f))
    print('states', len(states), 'campaigns', len(per_env), flush=True)

    renderer = renderers.Inkling2(effort=0.05)
    svc = tinker.ServiceClient(display_name='Medchem oracle rationalization')
    client = (svc.create_sampling_client(model_path=a.model_path) if a.model_path
              else svc.create_sampling_client(base_model=FREE_MODEL))
    sem = asyncio.Semaphore(a.concurrency)
    stats = defaultdict(int)
    fh = open(out / 'examples.jsonl', 'a')

    async def one(i, env, obs, src):
        ENV_OF[id(obs)] = env
        try:
            ep = rebuild(rows, data, obs)
        except Exception:
            stats['rebuild_fail'] += 1; return
        target = oracle(ep, elites_of(ep))
        if target is None:
            stats['no_target'] += 1; return
        _, plain, plain_parser = render(renderer, obs, CONFIG)
        if a.mode == 'rejection':
            prompt, parser = plain, plain_parser
        else:
            hinted = json.loads(json.dumps(obs))
            hinted['reference_decision'] = target
            hinted['task'] = hinted['task'] + ' ' + HINT
            _, prompt, parser = render(renderer, hinted, CONFIG)
        params = tinker.SamplingParams(max_tokens=2048, temperature=1.0, stop=renderer.stop(), seed=a.seed * 100003 + i)
        async with sem:
            try:
                resp = await client.sample_async(prompt=prompt, num_samples=a.samples, sampling_params=params)
            except Exception as exc:
                stats['sample_error'] += 1; print('sample error', exc, flush=True); return
        targets_set = elites_of(ep) - set(ep.measured)
        scored = []
        for seq in resp.sequences:
            stats['samples'] += 1
            if seq.stop_reason != 'stop':
                stats['length'] += 1; continue
            text_all = renderer.tokenizer.decode(seq.tokens)
            if a.debug and stats['samples'] <= 6:
                print('-----', text_all[-1500:], flush=True)
            if a.mode == 'hinted' and LEAK.search(text_all):
                stats['leak'] += 1; continue
            try:
                text, _ = final_text(parser, seq.tokens)
                act = parse(text)
            except (InvalidAction, ValueError, TypeError):
                stats['parse'] += 1; continue
            if a.mode == 'bestofn':
                scored.append((value_of(ep, targets_set, act), list(seq.tokens)))
                continue
            if not matches(act, target):
                stats['mismatch'] += 1; continue
            stats['kept'] += 1
            fh.write(json.dumps(dict(env=env, stage=obs['stage'], target=target, source=src,
                                     input_ids=plain.to_ints(), output_ids=list(seq.tokens))) + '\n')
            fh.flush()
            break  # at most one example per state
        if a.mode == 'bestofn' and scored:
            vals = sorted(v for v, _ in scored)
            # Among equally good actions prefer the SHORTEST completion: overlong
            # turns end episodes outright, so brevity is part of what we imitate.
            best = max(scored, key=lambda x: (x[0], -len(x[1])))
            # keep only value-optimal actions: as good as the best legal move at
            # this state, counting ties, so we never imitate a worse choice
            opt = optimal_value(ep, targets_set)
            if opt is not None and best[0] >= opt:
                stats['kept'] += 1
                best_value = best[0]
                fh.write(json.dumps(dict(env=env, stage=obs['stage'], target=target, source=src,
                                         value=best_value, values=vals,
                                         input_ids=plain.to_ints(), output_ids=best[1])) + '\n')
                fh.flush()
            else:
                stats['no_spread'] += 1
        if stats['samples'] % 100 < a.samples:
            print(dict(stats), flush=True)

    await asyncio.gather(*(one(i, *s) for i, s in enumerate(states)))
    json.dump(dict(stats=stats, args=vars(a)), open(out / 'stats.json', 'w'), indent=1)
    print('done', dict(stats), flush=True)


if __name__ == '__main__':
    asyncio.run(main())
