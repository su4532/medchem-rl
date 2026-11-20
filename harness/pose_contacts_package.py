"""Export the curated panel as reusable public inputs and separate evaluator data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from pose_contacts_prepare import save
from pose_contacts_protocol import INSTRUCTIONS, SCHEMA


def build(root):
    index = json.loads((root/'private/task-index.json').read_text())
    public = []; gold = []; catalog = []
    for row in index:
        tid = row['task_id']; task = json.loads((root/'private/tasks'/f'{tid}.json').read_text())
        initial_path = root/'private/initial-contacts'/f'{tid}.json'
        available = initial_path.exists()
        catalog.append(dict(task_id=tid, environment_id=task['environment_id'], target=task['target'],
            pdb_id=task['pdb_id'], ligand_ccd=task['ligand']['ccd'], similarity_arm=task['similarity_arm'],
            maximum_environment_similarity=task['selection']['maximum_environment_similarity'],
            resolution_angstrom=task['selection']['resolution'], fold_available=available,
            completed_conditions=sum((root/'llm'/f'{tid}-n{n:03}'/'response.json').exists() for n in [0, 1, 10, 100])))
        if not available:
            continue
        initial = json.loads(initial_path.read_text())
        public.append(dict(task_id=tid, ligand={k: task['ligand'][k] for k in ['smiles', 'atom_ids', 'bonds']},
            initial_interactions=initial['interactions'], assay_results=task['assay_context'],
            conditions=[0, 1, 10, 100]))
        gold.append({k: task[k] for k in ['task_id', 'proteins', 'ligand', 'crystal_interactions',
                                          'evaluable_residue_groups', 'masked_residue_groups']})
    for name, values in [('public/tasks.jsonl', public), ('private/ground-truth.jsonl', gold)]:
        (root/name).write_text(''.join(json.dumps(v, separators=(',', ':'))+'\n' for v in values))
    save(root/'public/contract.json', dict(instructions=INSTRUCTIONS, output_schema=SCHEMA,
        assay_context_policy='Take the first N assay_results for N in conditions. All other input stays identical.'))
    with (root/'task-catalog.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(catalog[0])); writer.writeheader(); writer.writerows(catalog)
    files = ['public/tasks.jsonl', 'public/contract.json', 'private/ground-truth.jsonl', 'task-catalog.csv']
    save(root/'dataset-export.json', dict(curated_tasks=len(index), runnable_tasks=len(public),
        files={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files},
        note='Keep private/ground-truth.jsonl and task-catalog.csv outside model observations. Public prompts remain the actual frozen experiment inputs.'))
    print(f'Exported {len(public)} runnable tasks and {len(index)} catalog entries')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output.resolve())
