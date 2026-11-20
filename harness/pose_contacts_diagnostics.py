"""Describe contact editing and chemical relevance without further model calls."""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from pose_contacts_prepare import save
from pose_contacts_protocol import parse


def build(root):
    index = json.loads((root/'private/task-index.json').read_text())
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows = []; failures = []; output_maps = {}; visibility = []
    for item in index:
        tid = item['task_id']; task = json.loads((root/'private/tasks'/f'{tid}.json').read_text())
        path = root/'private/initial-contacts'/f'{tid}.json'
        if not path.exists():
            continue
        initial = json.loads(path.read_text())['interactions']
        base = {(c['atom'], c['residue_group']): c['distance'] for c in initial}
        groups = {c['residue_group'] for c in initial}
        native = task['crystal_interactions']
        visible = sum(c['residue_group'] in groups for c in native)
        visibility.append(dict(task_id=tid, initial_contacts=len(initial), initial_visible_groups=len(groups),
            native_contacts=len(native), native_contacts_with_group_visible=visible,
            fraction_native_contacts_with_group_visible=visible/len(native)))
        fp = generator.GetFingerprint(Chem.MolFromSmiles(task['ligand']['smiles']))
        similarities = [DataStructs.TanimotoSimilarity(fp, generator.GetFingerprint(Chem.MolFromSmiles(a['smiles'])))
                        for a in task['assay_context']]
        for n in [0, 1, 10, 100]:
            response = root/'llm'/f'{tid}-n{n:03}'/'response.json'
            if not response.exists():
                continue
            record = json.loads(response.read_text())
            try:
                parse(record['text'], task)
                contacts = json.loads(record['text'])['interactions']
                pred = {(c['atom'], c['residue_group']): c['distance'] for c in contacts}
                output_maps[(tid, n)] = pred
                added = len(pred.keys()-base.keys()); removed = len(base.keys()-pred.keys())
                changed = sum(abs(pred[k]-base[k]) > 1e-8 for k in pred.keys() & base.keys())
                rows.append(dict(task_id=tid, environment_id=task['environment_id'], assay_count=n,
                    copied_initial_exactly=not (added or removed or changed), added=added, removed=removed,
                    changed_distances=changed, max_context_tanimoto=max(similarities[:n]) if n else None,
                    elapsed_seconds=record.get('elapsed_seconds'), token_usage=record.get('token_usage')))
            except (ValueError, KeyError) as exc:
                failures.append(dict(task_id=tid, assay_count=n, error=str(exc)))
    for row in rows:
        base_zero = output_maps.get((row['task_id'], 0))
        pred = output_maps[(row['task_id'], row['assay_count'])]
        row['identical_to_zero_assays'] = (base_zero == pred) if base_zero is not None else None
    summaries = []
    for n in [0, 1, 10, 100]:
        selected = [r for r in rows if r['assay_count'] == n]
        if not selected:
            continue
        summaries.append(dict(assay_count=n, calls=len(selected),
            copied_initial_exactly=sum(r['copied_initial_exactly'] for r in selected),
            changed_anything=sum(not r['copied_initial_exactly'] for r in selected),
            with_zero_assay_comparator=sum(r['identical_to_zero_assays'] is not None for r in selected),
            identical_to_zero_assays=sum(r['identical_to_zero_assays'] is True for r in selected),
            mean_max_context_tanimoto=statistics.mean(r['max_context_tanimoto'] for r in selected) if n else None,
            context_with_similarity_at_least_0_5=sum(r['max_context_tanimoto'] >= .5 for r in selected) if n else None))
    save(root/'editing-diagnostics.json', dict(rows=rows, summaries=summaries, failures=failures,
        note='Raw contact equality ignores ordering and JSON number formatting; no evaluator masks applied to copy detection.'))
    save(root/'input-visibility-audit.json', dict(
        note='Descriptive input-visibility audit, not a formal score ceiling; no homomer relabeling or model prior knowledge adjustment. Protein sequence and coordinates outside supplied contacts were not given.',
        tasks=len(visibility), empty_initial_contact_lists=sum(r['initial_contacts'] == 0 for r in visibility),
        mean_fraction_native_contacts_with_group_visible=statistics.mean(r['fraction_native_contacts_with_group_visible'] for r in visibility),
        tasks_all_native_groups_visible=sum(r['native_contacts_with_group_visible'] == r['native_contacts'] for r in visibility), rows=visibility))
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output.resolve())
