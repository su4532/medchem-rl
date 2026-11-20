"""Prepare a matched no-reference condition without changing the reference run."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

from benchmark import digest, save
from compact_tool_benchmark import check, prepare
from compact_tool_protocol import CleanContextEpisode, public_input


def build(parent, output, audit):
    parent, output, audit = parent.resolve(), output.resolve(), audit.resolve()
    if output.exists():
        raise ValueError('Choose a new directory; existing evidence is immutable')
    config = check(parent)
    assert config['references'] == 'all' and config['modes'] == ['rationale_only']
    assert config['models'] == ['gpt-6-astra', 'gpt-6-luna']
    assert json.loads(audit.read_text())['reference_condition'] == 'none'
    rows = json.loads((parent / 'manifest.private.json').read_text())['environments']
    assert len(rows) == 100
    checks = []
    for eid, row in rows.items():
        ep = CleanContextEpisode(row)
        history = []
        # Match initial and post-first-assay states, including the carried rationale.
        for index in range(2):
            obs = ep.observation()
            with_refs = public_input(obs, row['all_references'], history)
            without_refs = public_input(obs, [], history)
            expected = copy.deepcopy(with_refs)
            expected['original_prompt']['reference_ligands'] = []
            assert expected == without_refs, (eid, index)
            checks.append(dict(environment=eid, decision=index,
                reference_count=len(row['all_references']), choices=len(without_refs['available_choices']),
                history_entries=len(without_refs['assay_history'])))
            if index == 0:
                action = without_refs['available_choices'][0]['id']
                ep.step({'action': action})
                history.append(dict(decision=1, action=action, rationale='Offline matched-input validation.'))
    prepare(output, parent / 'manifest.private.json', provider=config['provider'], models=config['models'],
        repeats=config['repeats'], references='none', max_tokens=config['max_tokens'],
        enable_thinking=config['enable_thinking'], mode='rationale_only', audit=audit)
    new = check(output)
    for key in ['protocol', 'provider', 'models', 'modes', 'effort', 'repeats', 'base_url',
                'max_tokens', 'enable_thinking', 'history', 'invalid_action', 'sdk_version',
                'source_files', 'manifest_sha256', 'sdk_executable_sha256']:
        assert config[key] == new[key], key
    save(output / 'matched-input-audit.json', dict(status='PASS', inference_calls=0,
        parent=str(parent), parent_configuration_sha256=digest(parent / 'configuration.json'),
        parent_manifest_sha256=digest(parent / 'manifest.private.json'),
        environments=100, states_compared=len(checks),
        sole_public_difference='original_prompt.reference_ligands becomes an empty list',
        environments_with_references=sum(bool(row['all_references']) for row in rows.values()),
        environments_without_reference_in_either_condition=sum(not row['all_references'] for row in rows.values()),
        prepare_script=dict(path=str(Path(__file__).resolve()), sha256=digest(__file__)), checks=checks))
    for name in ['frontier100_noref_prepare.py', 'compact_tool_noref_preflight.py',
                 'frontier100_rationale_run.py', 'compact_tool_launch.py', 'compact_tool_verify.py']:
        shutil.copy2(Path(__file__).parent / name, output / 'source/harness' / name)
    (output / 'PROTOCOL.txt').write_text(
        'Matched no-reference condition for frontier100-rationale-20261115.\n'
        '100 environments x Astra/Luna high x 3 repeats = 600 additional episodes.\n'
        'Same v3 full-frontier action space, rationale-only joined assay history, native tools, '
        'frozen environment files, starts, IDs, seeds, corrected assay context, budget 75, and cost 0.01.\n'
        'The only input change for a matched state is original_prompt.reference_ligands = [].\n'
        'References remain private in the matching manifest and are never supplied to this condition.\n'
        '96 environments have references in the reference condition; four have empty lists in both conditions. '
        'Report the reference effect on those 96 separately from the full 100-environment model comparison.\n'
        'Use fresh private persistent Codex state with AGENTS instructions excluded. '
        'Hold infrastructure interruptions for inspection without blind retries.\n'
        'Pair comparisons by model/environment/repeat and average repeats before environment-level comparison. '
        'Do not treat incomplete or interrupted episodes as zero reward.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    build(args.parent, args.output, args.audit)
