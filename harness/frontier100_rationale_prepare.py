"""Prepare the existing 100-environment panel for the joined-history protocol."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil

from benchmark import digest, save
from clean_frontier_protocol import public_reference
from compact_tool_benchmark import prepare
from compact_tool_protocol import CleanContextEpisode, public_input
from memory_history_pilot import public_reference as reference_with_provenance

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'memory-benchmark-20261112/manifest.private.json'
REFERENCES = HERE / 'patent-target-probes-20261112/filtered-ligands.json'
PILOT = HERE / 'clean-frontier-20261113/manifest.private.json'


def build(root, audit, repeats=3):
    root = root.resolve()
    if root.exists():
        raise ValueError('Use a new output directory; existing evidence is immutable')
    parent = json.loads(PARENT.read_text())['environments']
    assert len(parent) == 100
    ligands = json.loads(REFERENCES.read_text())
    pilot = json.loads(PILOT.read_text())['environments']
    rows, references, checks = {}, {}, []
    for eid, original in parent.items():
        row = copy.deepcopy(original)
        row.pop('memory_reference', None)
        tid = row['target_overlay'].get('probe_target_id')
        chosen = sorted((r for r in ligands if r['target_id'] == tid), key=lambda r: r['cid'])
        references[eid] = [reference_with_provenance(r, row) for r in chosen]
        row['all_references'] = [public_reference(r) for r in references[eid]]
        if eid in pilot:
            assert row == pilot[eid], eid
        ep = CleanContextEpisode(row)
        obs = ep.observation()
        public = public_input(obs, row['all_references'])
        menu = ep.inner.menu
        measured = set(menu.episode.selected_ids)
        frontier = set().union(*(menu.pool.adjacency[n] for n in measured)) - measured
        assert {c['id'] for c in public['available_choices']} == {menu._ids[n] for n in frontier}
        assert len(public['assay_history']) == 1
        assert public['remaining_assay_budget'] == 75
        assert public['assay_cost']['cost_per_assay'] == .01
        for reference in row['all_references']:
            assert set(reference) == {'name', 'isomeric_smiles', 'target',
                'evidence_type', 'source_assay_scope'}
        checks.append(dict(environment=eid, initial_choices=len(frontier),
            references=len(chosen), initial_input_characters=len(json.dumps(public))))
        rows[eid] = row
    root.mkdir(parents=True)
    save(root / 'panel-input.private.json', dict(environments=rows))
    save(root / 'references-provenance.private.json', references)
    sources = [PARENT, REFERENCES, PILOT, Path(__file__), HERE / 'compact_tool_launch.py',
               HERE / 'compact_tool_verify.py', HERE / 'frontier100_rationale_run.py']
    save(root / 'panel-audit.json', dict(status='PASS', inference_calls=0, environments=100,
        unchanged=['environment files and hashes', 'starting compounds', 'seeds', 'neutral IDs',
                   'target corrections', '75-assay budget', '0.01 assay cost'],
        references='All previously verified references, using the same selection as the 10-environment pilot; empty for uncovered targets. Existing pool overlaps are retained as in that pilot.',
        reference_covered_environments=sum(bool(r['all_references']) for r in rows.values()),
        matching_pilot_environments=len(pilot), inputs={str(p): digest(p) for p in sources},
        checks=checks))
    prepare(root, root / 'panel-input.private.json', models=['gpt-6-astra', 'gpt-6-luna'],
            repeats=repeats, references='all', mode='rationale_only', audit=audit)
    for path in sources:
        if path.suffix == '.py':
            shutil.copy2(path, root / 'source/harness' / path.name)
    (root / 'PROTOCOL.txt').write_text(
        f'100 environments x Astra/Luna high x {repeats} repeats = {200 * repeats} episodes.\n'
        'Protocol: native-tools-joined-assay-history-v3, rationale_only.\n'
        'Every unmeasured neighbor of a starting or assayed compound is legal; no sampled-menu cap.\n'
        'Each decision uses a fresh persistent SDK thread with current state, all brief prospective rationales joined to assay results, and existing verified reference structures.\n'
        'Prior internal reasoning, old choice lists, AGENTS instructions, and unrelated tools are excluded.\n'
        'Same frozen 100-environment panel, starts, IDs, seeds, corrected target context, budget 75, and cost 0.01 per assay.\n'
        'No reference or environment selection uses new benchmark outcomes. Uncovered targets keep empty reference lists.\n'
        'Infrastructure interruptions hold unstarted work for review; no blind retries. Preserve completed decisions and all raw SDK evidence.\n'
        'Historical sampled-menu scores and the earlier 10-environment pilots remain separate protocols.\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    build(args.output, args.audit, args.repeats)
