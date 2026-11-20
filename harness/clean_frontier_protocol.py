"""Clean, complete-frontier inputs for new experiments; historical runs are frozen."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil

from benchmark import digest, save
from frontier_protocol import BUDGET, request_for
from full_frontier import FullFrontierMenu, FullFrontierStopEpisode
from menu import MeasuredPool
from memory_benchmark import ContextEpisode
from memory_history_sdk import executable

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'clean-frontier-20261113'
PARENT = HERE / 'memory-rationale-pilot-20261113'
REFERENCE_FIELDS = ('name', 'isomeric_smiles', 'target', 'evidence_type', 'source_assay_scope')
CODE = ['clean_frontier_protocol.py', 'clean_frontier_preflight.py', 'full_frontier.py',
        'isolated_codex.py', 'memory_history_sdk.py', 'memory_benchmark.py',
        'frontier_protocol.py', 'menu.py', 'benchmark.py']


class CleanContextEpisode(ContextEpisode):
    def __init__(self, row):
        if digest(row['path']) != row['sha256']:
            raise ValueError('Environment changed')
        pool = MeasuredPool.load(row['path'])
        self.inner = FullFrontierStopEpisode(FullFrontierMenu(pool,
            seed=row['seed'], start_id=row['start_id'], id_key=row['id_key'],
            budget=BUDGET, task_context=row['task_context']))
        self.row = row


def public_reference(reference):
    return {key: copy.deepcopy(reference[key]) for key in REFERENCE_FIELDS}


def instructions(obs):
    text = request_for(obs, 'gpt-6-astra', 'high')['instructions']
    text = text.replace('current candidate menu', 'complete candidate list')
    text = text.replace('Choose one current candidate to measure', 'Choose any compound in the complete candidate list to measure')
    text = text.replace(
        'Previous rationales and internal reasoning are not carried into the next input; the full acquired measurement ledger is.',
        'All acquired structures and measurements, and all previous brief decision rationales, '
        'are supplied on every decision. Prior internal reasoning is not retained. '
        'The candidate list contains every unmeasured neighbor of the starting compound '
        'or any previously assayed compound. Unchosen candidates remain available. '
        'Merely displaying a candidate does not unlock its neighbors. '
        'No eight-candidate sampling limit applies.')
    return text + (' Reference compounds are background examples for the target. '
        'Only measurements acquired in this episode count toward reward.')


def request(obs, refs, rationales, model):
    assert len(rationales) == obs['query_count']
    for n, record in enumerate(rationales, 1):
        assert set(record) == {'decision', 'action', 'rationale'} and record['decision'] == n
    payload = dict(observation=obs,
        reference_ligands=[public_reference(r) for r in refs],
        prior_decisions=copy.deepcopy(rationales))
    return dict(model=model, effort='high',
        prompt=json.dumps(payload, ensure_ascii=False, separators=(',', ':')),
        schema=request_for(obs,model,'high')['text']['format']['schema'],
        retained_rationales=len(rationales))


def append_rationale(history, decision):
    history.append(dict(decision=len(history)+1, action=decision['action'],
                        rationale=decision['rationale']))


def prepare():
    if (ROOT/'configuration.json').exists():
        raise ValueError('Prepared version already exists; do not overwrite')
    ROOT.mkdir(exist_ok=True)
    rows=json.loads((PARENT/'manifest.private.json').read_text())['environments']
    save(ROOT/'references.private.json', {eid:row['all_references'] for eid,row in rows.items()})
    for row in rows.values():
        row['all_references']=[public_reference(r) for r in row['all_references']]
    save(ROOT/'manifest.private.json',dict(environments=rows))
    shutil.copy2(PARENT/'selection.json',ROOT/'selection.json')
    runtime=ROOT/'runtime';runtime.mkdir(exist_ok=True);(runtime/'empty').mkdir(exist_ok=True)
    for name in ['instructions.txt','model-catalog.json']:
        shutil.copy2(PARENT/'runtime'/name,runtime/name)
    settings=json.loads((PARENT/'runtime/settings.json').read_text())
    for key in ['model_catalog_json','model_instructions_file']:
        settings[key]=str(runtime/Path(settings[key]).name)
    save(runtime/'settings.json',settings)
    first=CleanContextEpisode(next(iter(rows.values()))).observation()
    (ROOT/'instructions.txt').write_text(instructions(first)+'\n')
    (ROOT/'preflight').mkdir(exist_ok=True)
    (ROOT/'source').mkdir(exist_ok=True)
    for name in CODE:shutil.copy2(HERE/name,ROOT/'source'/name)
    save(ROOT/'configuration.json',dict(status='prepared_not_run',
        protocol='clean-all-measured-neighbors-v1',environments=10,
        models=['gpt-6-astra','gpt-6-luna'],effort='high',repeats=3,
        reference_fields=list(REFERENCE_FIELDS),
        action_space='All unmeasured graph neighbors of the initial or any assayed compound; no sampling cap. Only assaying expands the frontier.',
        history='Current complete frontier and full acquired measurement ledger, all previous brief rationales, and all references. Earlier candidate-list snapshots are redundant and are not replayed. No prior opaque reasoning.',
        sdk_isolation='Launch through isolated_codex.py --exclude-instructions with a new private persistent state directory; block any unexpected model-visible instruction in offline wire audit.',
        comparison_note='Action space, prompt instructions, reference metadata, and history representation differ from historical runs. New scores would not isolate any single intervention.',
        runtime_sha256=digest(executable()),
        code={name:digest(HERE/name) for name in CODE},
        inputs={str(p):digest(p) for p in [PARENT/'manifest.private.json',ROOT/'manifest.private.json',ROOT/'instructions.txt']},
        runtime_files={str(p):digest(p) for p in runtime.glob('*') if p.is_file()}))
    print('Prepared clean full-frontier protocol; no model inference launched.')


def check():
    cfg=json.loads((ROOT/'configuration.json').read_text())
    assert digest(executable())==cfg['runtime_sha256']
    for name,sha in cfg['code'].items():assert digest(HERE/name)==sha,name
    for group in ['inputs','runtime_files']:
        for path,sha in cfg[group].items():assert digest(path)==sha,path
    return cfg


if __name__=='__main__':prepare()
