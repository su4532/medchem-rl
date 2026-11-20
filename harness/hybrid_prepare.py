"""Validate hybrid formatting and save complete previews; never launch inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark import digest, save
import cost005_tool_protocol as previous
import hybrid_tool_protocol as hybrid
from hybrid_tool_benchmark import DEFAULT_MANIFEST, source_paths

HERE = Path(__file__).resolve().parent
EGFR = 'bindingdb_patents_058ef0d11afaca9f__65dd36192ebb'


def validate_public(public, text):
    state = json.loads(text.split(hybrid.STATE_MARKER, 1)[1].removesuffix('\n```'))
    assert state == {k: v for k, v in public.items() if k != 'original_prompt'}
    task = public['original_prompt']
    # The formatter changes paragraph boundaries, not any rule's wording.
    rules = text.split('## Objective and reward\n\n', 1)[1].split('## Assay context', 1)[0]
    rules = rules.replace('## Available actions', '').replace('## History and measurements', '')
    assert ' '.join(rules.split()) == ' '.join(task['instructions'].split())
    for key, value in task['assay_context'].items():
        for item in value.values() if key == 'context' else [value]:
            assert str(item) in text
    if task['reference_ligands']:
        reference_json = text.split('## Reference ligands\n\n```json\n', 1)[1].split('\n```', 1)[0]
        assert json.loads(reference_json)['reference_ligands'] == task['reference_ligands']
    else:
        assert '## Reference ligands' not in text
    assert not text.startswith('{')


def build(root, audit):
    if root.exists():
        raise FileExistsError('Choose a new preview directory')
    report = json.loads(audit.read_text())
    assert report['status'] == 'PASS' and report['inference_calls'] == 0
    assert report['source_files'] == {str(p): digest(p) for p in source_paths()}
    rows = json.loads(DEFAULT_MANIFEST.read_text())['environments']
    checks = 0
    examples = {}
    # Existing decile starts, full frontiers, exact numbers, bounds and rationales
    # must survive the representation change in both reference conditions.
    for eid, row in rows.items():
        ep = hybrid.CleanContextEpisode(row)
        history = []
        for turn in range(2):
            obs = ep.observation()
            for refs in ([], row['all_references']):
                public = hybrid.public_input(obs, refs, history)
                assert public == previous.public_input(obs, refs, history)
                text = hybrid.render_input(public)
                validate_public(public, text)
                checks += 1
                if eid == EGFR and not refs:
                    examples['initial' if turn == 0 else 'after-one-assay'] = (public, text)
            if turn == 0:
                action = obs['candidates'][0]['id']
                ep.step({'action': action})
                history.append(dict(decision=1, action=action,
                                    rationale='Offline validation of a legal assay.'))
        assert digest(row['path']) == row['sha256']
    assert set(examples) == {'initial', 'after-one-assay'}
    root.mkdir(parents=True)
    for name, (public, text) in examples.items():
        save(root / f'example-egfr-{name}.json', public)
        (root / f'example-egfr-{name}.txt').write_text(text)
    save(root / 'tools.json', hybrid.tools())
    save(root / 'validation.json', dict(status='PASS', protocol=hybrid.VERSION,
        inference_calls=0, environments=len(rows), public_states_compared=checks,
        references_in_examples='none', assay_cost=hybrid.ASSAY_COST,
        manifest=dict(path=str(DEFAULT_MANIFEST), sha256=digest(DEFAULT_MANIFEST)),
        audit=dict(path=str(audit), sha256=digest(audit)),
        unchanged=['rule wording', 'source context text', 'integer IDs',
                   'all available candidates and order', 'measurements and strict bounds',
                   'rationales', 'reward', 'budget', 'native tool schemas'],
        source_files=report['source_files']))
    (root / 'README.txt').write_text(
        'Hybrid v6 prompt previews; no benchmark or model inference launched.\n'
        'Prose task/rules/context followed by JSON history, full candidate list and budget.\n'
        'The .txt files are the exact strings the v6 transport would send. The .json files retain the canonical public state for replay.\n'
        'Examples use the existing weakest-decile-below-100uM starts, no reference ligands, 0.005 assay cost and rationale-only history.\n'
        'The after-one-assay example executes the first legal candidate offline. Its rationale is a fixture, not a model response.\n'
        'This directory is a format preview, not a configured model/effort comparison.\n'
        'The separate SDK wire audit uses loopback mock responses, fresh isolated threads and no inference.\n')
    print(json.dumps(dict(status='PASS', inference_calls=0, environments=len(rows),
                          public_states_compared=checks, output=str(root))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    args = parser.parse_args()
    build(args.output.resolve(), args.audit.resolve())
