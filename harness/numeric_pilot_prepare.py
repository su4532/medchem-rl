"""Audit numeric relabeling over the full panel, then freeze a Luna pilot."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

from benchmark import digest, save
import compact_tool_protocol as previous
import numeric_tool_protocol as numeric
from numeric_tool_benchmark import prepare

HERE = Path(__file__).resolve().parent
FULL = HERE / 'frontier100-rationale-20261115/manifest.private.json'
PILOT = HERE / 'clean-frontier-20261113/manifest.private.json'


def build(root, audit):
    root = root.resolve()
    if root.exists(): raise ValueError('Choose a new output directory')
    full = json.loads(FULL.read_text())['environments']
    pilot = json.loads(PILOT.read_text())['environments']
    assert len(full) == 100 and len(pilot) == 10
    checks, maps = [], {}
    for eid, row in full.items():
        old, new = previous.CleanContextEpisode(row), numeric.CleanContextEpisode(row)
        mapping = dict(new.numeric_by_opaque)
        assert set(mapping.values()) == set(range(1, len(mapping)+1))
        old_history, new_history = [], []
        comparisons = 0
        for turn in range(2):
            for references in (row['all_references'], []):
                a = previous.public_input(old.observation(), references, old_history)
                b = numeric.public_input(new.observation(), references, new_history)
                for item in a['available_choices'] + a['assay_history']:
                    item['id'] = mapping[item['id']]
                assert a == b, (eid, turn)
                comparisons += 1
            if turn == 0:
                action = old.observation()['candidates'][0]['id']
                old.step({'action': action}); new.step({'action': mapping[action]})
                old_history.append(dict(decision=1, action=action, rationale='Offline relabeling check.'))
                new_history.append(dict(decision=1, action=mapping[action], rationale='Offline relabeling check.'))
                assert old.evaluation() == new.evaluation()
                assert mapping == new.numeric_by_opaque
        if eid in pilot:
            assert row == pilot[eid]
        maps[eid] = mapping
        checks.append(dict(environment=eid, compounds=len(mapping), compared_states=comparisons,
                           mapping_sha256=numeric.fingerprint(mapping)))
    prepare(root, PILOT, provider='codex', models=['gpt-6-luna'], repeats=3,
            references='all', mode='rationale_only', audit=audit)
    save(root / 'full-panel-id-maps.private.json', maps)
    save(root / 'numeric-id-validation.json', dict(status='PASS', inference_calls=0,
        environments=100, public_states_compared=sum(c['compared_states'] for c in checks),
        only_public_changes=['Compound ID values are integers', 'assay.compound_id schema requires an integer'],
        same=['candidate ordering and eligibility', 'structures', 'assay measurements', 'history contents',
              'references', 'instructions', 'model/effort', 'rewards', 'budget', 'STOP and invalid-action rules'],
        mappings_stable_across=['turns', 'models', 'reference conditions', 'repeats'],
        largest_environment=max(c['compounds'] for c in checks), checks=checks,
        source_hashes={str(p): digest(p) for p in [FULL, PILOT, Path(__file__), HERE / 'numeric_tool_protocol.py']}))
    shutil.copy2(__file__, root / 'source/harness' / Path(__file__).name)
    (root / 'PROTOCOL.txt').write_text(
        'Luna high numeric-ID pilot: 10 established pilot environments x 3 repeats = 30 episodes.\n'
        'Protocol native-tools-numeric-ids-v4; reference ligands all; rationale_only joined assay history.\n'
        'Positive integer IDs 1..N are fixed by an environment-specific keyed hash permutation of opaque IDs. '
        'Assignment never reads outcomes, topology, candidate display order, model, or repeat. No 1000 cap.\n'
        'Same 10 environments, starts, seeds, candidate order, reference packs, structures, assay values, '
        '75-assay budget and 0.01 cost. Only IDs and the assay ID argument type change from v3.\n'
        'Invalid IDs, already measured compounds, string/float/bool IDs, and multiple calls fail without charge. '
        'No fuzzy matching, correction, or retry of invalid model output.\n'
        'Use fresh persistent SDK threads per decision in the private instruction-free Codex state.\n'
        'Current 100-environment runs remain frozen and continue independently. Compare Luna to its corresponding '
        'v3 environments/repeats as they become available; the older Astra pilot is not a matched Luna control.\n'
        'Infrastructure failures remain separate from model failures. Missing usage notifications may be recovered '
        'only from independently matched original persisted SDK evidence. No inference retries are automatic.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    build(args.output, args.audit)
