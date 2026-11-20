"""Validate and prepare the revised 100-environment protocol without inference."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sqlite3

from benchmark import digest, save
import context as assay_context
import numeric_tool_protocol as old
import cost005_tool_protocol as new
from cost005_tool_benchmark import prepare

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'frontier100-rationale-20261115/manifest.private.json'
TTK = 'bindingdb_patents_14b3d1aef11e2dac__b0ef757cd1fa'


def build(root, audit):
    root = root.resolve()
    if root.exists(): raise ValueError('Choose a new output directory')
    rows = json.loads(PARENT.read_text())['environments']
    checks = []
    for eid, row in rows.items():
        a, b = old.CleanContextEpisode(row), new.CleanContextEpisode(row)
        assert a.numeric_by_opaque == b.numeric_by_opaque
        history = []
        for turn in range(2):
            for refs in (row['all_references'], []):
                before = old.public_input(a.observation(), refs, history)
                after = new.public_input(b.observation(), refs, history)
                # Explicitly allow only the requested context cleanup and cost.
                expected = copy.deepcopy(before)
                new.clean_context(expected['original_prompt']['assay_context']['context'])
                expected['assay_cost']['cost_per_assay'] = .005
                expected['assay_cost']['total_cost'] = .005 * turn
                assert after == expected, (eid, turn)
            if turn == 0:
                action = a.observation()['candidates'][0]['id']
                ta, tb = a.step({'action': action}), b.step({'action': action})
                assert ta['potency_gain_reward'] == tb['potency_gain_reward']
                assert abs(tb['reward'] - ta['reward'] - .005) < 1e-12
                assert abs(b.evaluation()['net_reward'] - a.evaluation()['net_reward'] - .005) < 1e-12
                history.append(dict(decision=1, action=action, rationale='Offline protocol comparison.'))
        checks.append(dict(environment=eid, public_states_compared=4))
    prepare(root, PARENT, models=['gpt-6-astra', 'gpt-6-luna'], repeats=3,
            references='all', mode='rationale_only', audit=audit)
    save(root / 'validation.json', dict(status='PASS', inference_calls=0,
        environments=len(rows), public_states_compared=4 * len(rows),
        assay_cost=.005, maximum_75_assay_cost=.375,
        same=['integer identity mapping', 'frontier eligibility and order', 'measurements and bounds',
              'reference ligands', 'rationale history', 'assay budget', 'invalid-action handling'],
        changed=['assay cost and resulting rewards', 'scope boilerplate removed',
                 'generic conditions boilerplate removed; substantive reviewed conditions retained'],
        checks=checks))
    prior = HERE / 'numeric-ids-luna-20261115/episodes/rationale_only/repeat-1/gpt-6-luna' / TTK / 'decision-003/input.json'
    old_input = json.loads(prior.read_text())
    ep = new.CleanContextEpisode(rows[TTK]);history = []
    for item in old_input['assay_history'][1:]:
        ep.step({'action': item['id']})
        history.append(dict(decision=item['decision'], action=item['id'], rationale=item['rationale']))
    save(root / 'example-ttk-after-three-assays.json', new.public_input(ep.observation(), rows[TTK]['all_references'], history))

    # Record exact local provenance; this does not re-query external services.
    db_path = HERE.parent / 'bindingdb_campaigns/data/curated.sqlite'
    with sqlite3.connect('file:' + str(db_path) + '?mode=ro', uri=True) as db:
        key, name, description = db.execute('SELECT key,name,description FROM assays WHERE key=?', ('8325_1',)).fetchone()
    excerpt = old_input['original_prompt']['assay_context']['context']['assay_description'].split(' Method excerpt: ', 1)[1]
    assert excerpt == assay_context.clean(description)
    recall_root = HERE / 'patent-target-probes-20261112'
    recall_path = recall_root / 'recall/responses/T011/rep-1.json'
    recalled = next(c for c in json.loads(recall_path.read_text())['compounds'] if c['name'] == 'MPS1-IN-3')
    ligand = next(l for l in json.loads((recall_root / 'filtered-ligands.json').read_text())
                  if l['target_id'] == 'T011' and l['display_name'] == 'MPS1-IN-3')
    save(root / 'ttk-source-provenance.private.json', dict(
        method_excerpt=dict(assay_key=key, assay_name=name, raw_description=description,
            matches_cleaned_excerpt=True, llm_calls_for_context_generation=0,
            origin='BindingDB_Assays_202610_tsv.zip DESCRIPTION column',
            ingest_code=str(HERE.parent / 'bindingdb_campaigns/src/ingest_curated.py'),
            context_code=str(HERE / 'context.py'), source_patent='US9409907'),
        reference=dict(astra_response=str(recall_path), astra_response_sha256=digest(recall_path),
            astra_recalled_entry=recalled, verified_ligand=ligand,
            field_mapping=dict(target='Adjudicated environment target',
                evidence_type='Deterministic endpoint classification in patent_probe_filter.py',
                source_assay_scope='Selected verified evidence assay_title',
                isomeric_smiles='Externally verified PubChem identity, not the recalled SMILES'))))
    (root / 'PROTOCOL.txt').write_text(
        'Prepared only: no new model inference or benchmark launch.\n'
        'native-tools-numeric-cost005-v5; 100 environments, Astra high and Luna high, three repeats, references all, rationale_only.\n'
        'Each additional assay costs 0.005, including censored measurements. The initial compound and STOP remain free. '
        'The budget remains 75 assays; maximum assay cost is 0.375.\n'
        'Stable numeric IDs, measured-neighbor frontier, structures, measurements, reference ligands and history are unchanged.\n'
        'Remove the scope disclaimer and generic assay-conditions boilerplate. Remove the redundant TTK/MPS1 note; '
        'retain other substantive reviewed construct/cofactor notes and explicit conditions.\n'
        'Invalid selections still terminate without an extra assay charge; no action masking, retries, or new training penalty.\n'
        'Cost and context formatting changed together; this is not a cost-only causal comparison.\n'
        'example-ttk-after-three-assays.json replays the historical first three selections under the new contract. '
        'It is a preview, not a new observed model request.\n'
        'Historical runs and their raw evidence remain frozen. Old full-panel runs remain paused.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.audit)
