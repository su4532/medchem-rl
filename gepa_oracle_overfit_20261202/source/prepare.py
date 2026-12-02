"""Deterministic 20/10/20 split; added test environments get legal 100% witnesses."""
import csv
import gzip
import hashlib
import json
import math
import shutil
from collections import Counter, deque
from pathlib import Path
from common import ROOT, REPO, read
from environment import Episode, digest, graph, save

SEED = 20261202
PARENT = REPO/'rl_elite_recall_20261201/panel'


def elites(data):
    exact = {n['id']: n['measurement']['p_activity'] for n in data['nodes']
             if n['measurement'].get('relation', '=') == '='
             and n['measurement'].get('p_activity') is not None
             and math.isfinite(n['measurement']['p_activity'])}
    best = max(exact.values())
    return {n for n, v in exact.items() if v >= best-math.log10(3)-1e-10}


def full_recovery_witness(row, data):
    """Construct and execute an actual route; a failed heuristic is not impossibility."""
    ep = Episode(row, data)
    target = elites(data)
    measured = {row['start_id']}
    route = []
    while target-measured:
        # Multi-source shortest path from any measured branch to a remaining elite.
        previous = {n: None for n in sorted(measured)}
        q = deque(sorted(measured))
        found = None
        while q:
            n = q.popleft()
            if n in target-measured:
                found = n
                break
            for nxt in sorted(ep.adj[n]):
                if nxt not in previous:
                    previous[nxt] = n
                    q.append(nxt)
        if found is None:
            return None
        path = [found]
        while previous[path[-1]] is not None:
            path.append(previous[path[-1]])
        path.reverse()
        # Every endpoint below is at exact shortest-path distance <=3 from its branch.
        for offset in range(0, len(path)-1, 3):
            branch = path[offset]
            endpoint = path[min(offset+3, len(path)-1)]
            jumps = min(3, len(path)-1-offset)
            if ep.terminal:
                return None
            ep.step(dict(action='branch', branch_compound_id=ep.to_id[branch], exact_jumps=jumps,
                         rationale='Follow the private oracle certificate.'))
            ep.step(dict(action='assay', compound_id=ep.to_id[endpoint],
                         rationale='Acquire the next certified route endpoint.'))
            measured.add(endpoint)
            route.append(dict(branch_node_id=branch, exact_jumps=jumps, node_id=endpoint))
    score = ep.score()
    assert score['elite_recall_percent'] == 100
    return dict(environment_id=row['environment_id'], method='Executed legal constructive route; not minimum cost',
                total_budget=row['total_budget'], new_assays=len(route), route=route,
                elite_count=len(target), elite_recovered=score['elite_recovered'], elite_recall_percent=100.)



def prepare():
    parent = REPO/'gepa_elite_recall5_20261202_v2/panel'
    eid = 'bindingdb_patents_3d57749450b175e7__62c2d3b2f4b8'
    output = ROOT/'panel'
    if output.exists():
        raise FileExistsError('Panel already frozen')
    manifest, splits = read(parent/'manifest.json'), read(parent/'splits.json')
    assert eid in splits['train'] and eid not in splits['validation']+splits['test']
    row = next(r for r in manifest['environments'] if r['environment_id']==eid)
    path = parent/row['file']
    assert digest(path)==row['sha256']
    data = json.loads(gzip.decompress(path.read_bytes()))
    witness = full_recovery_witness(row,data)
    assert witness and len(elites(data)) >= 2
    destination = output/row['file'];destination.parent.mkdir(parents=True)
    shutil.copy2(path,destination)
    save(output/'manifest.json',dict(protocol='oracle-overfit-one-training-pool',environments=[row],
        parent_manifest_sha256=digest(parent/'manifest.json'),parent_splits_sha256=digest(parent/'splits.json'),
        selection_rule='Smallest training environment with at least two elites and a legal full-recovery certificate; selected without model outcomes',
        budget_rule='floor(0.10*N) including supplied starting measurement',
        evaluation_scope='Deliberate same-pool overfit; no held-out environment claim'))
    save(output/'splits.json',dict(train=[eid],validation=[eid],test=[eid],unused=[],
        intentional_overlap=True,rule='Same one training pool; distinct seed ranges for search, selection and final paired repeats'))
    save(output/'full-recovery-certificates.private.json',{eid:witness})
    print(json.dumps(dict(status='prepared',environment=eid,compounds=len(data['nodes']),elites=len(elites(data)),legal_new_assays=witness['new_assays'])))


if __name__=='__main__':
    prepare()
