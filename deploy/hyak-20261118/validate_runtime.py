"""CPU-only data/transition compatibility checks; no model or provider calls."""
import json
import os
from pathlib import Path
import sys
import tempfile


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Run compatibility checks inside Slurm')
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root / 'harness'), str(root / 'pilot')]
    from hybrid_effort_protocol import CleanContextEpisode, public_input, render_input
    from exact_jump_protocol import ExactJumpEpisode
    from pocket_explorer.prepare import prepare as prepare_pocket
    from pose_contacts_protocol import prediction_contacts, score
    from medchem_env.runtime import MeasuredPool
    from prepare_inputs import digest
    import importlib.metadata

    manifest = root / 'harness/decile-start-under100um-20261116/manifest.private.json'
    rows = json.loads(manifest.read_text())['environments']
    assert len(rows) == 100
    observations = []
    for eid, row in rows.items():
        assert digest(row['path']) == row['sha256']
        ep = CleanContextEpisode(row)
        before = ep.observation()
        assert before['query_count'] == 0 and before['remaining_budget'] == 75
        assert before['reward_state']['cost_per_measurement'] == .005
        pool = ep.inner.menu.pool
        initial = ep.inner.menu.episode.selected_ids[0]
        expected = pool.adjacency[initial] - {initial}
        assert len(before['candidates']) == len(expected)
        assert before['observed'][0]['measurement']['p_activity'] > 4
        public = public_input(before, [], [])
        assert all(type(x['id']) is int for x in public['available_choices'])
        assert render_input(public)
        action = before['candidates'][0]['id']
        ep.step({'action': action})
        after = ep.observation()
        assert after['query_count'] == 1 and after['remaining_budget'] == 74
        assert after['reward_state']['assay_cost_paid'] == .005
        selected = set(ep.inner.menu.episode.selected_ids)
        expected = set().union(*(pool.adjacency[x] for x in selected)) - selected
        assert len(after['candidates']) == len(expected)
        rejected = False
        try:
            ep.step({'action': action})
        except ValueError:
            rejected = True
        assert rejected and ep.observation()['query_count'] == 1
        ep.step({'action': 'STOP'})
        assert ep.observation()['terminated']
        observations.append(eid)
    jumps = 0
    for row in list(rows.values())[:10]:
        ep = ExactJumpEpisode(row)
        options = ep.branch_options()
        branch = options[0]['compound_id']
        distance = options[0]['available_exact_jumps'][-1]
        node = ep.candidates(branch, distance)[0]
        ep.assay(branch, distance, ep.node_to_id[node])
        assert len(ep.measured) == 2
        assert ep.evaluation()['assay_cost_paid'] == .005
        jumps += 1
    structures = root / 'runtime-data/hyak-20261118/pose-contacts'
    selection = json.loads((structures / 'selection.json').read_text())
    targets = json.loads((structures / 'fold-targets.private.json').read_text())
    checked = 0
    for tid in selection['active_task_ids']:
        task = json.loads((structures / 'private/tasks' / (tid + '.json')).read_text())
        target, = [x for x in targets if tid in x['task_ids']]
        cif, = list((structures / 'fold-jobs').glob('*/artifacts/' + target['name'] + '.cif'))
        contacts, mapping = prediction_contacts(task, cif)
        original = json.loads((structures / 'private/initial-contacts' / (tid + '.json')).read_text())
        assert contacts == original['interactions']
        assert mapping['structure_sha256'] == original['mapping']['structure_sha256']
        result = score({'interactions': contacts}, task)
        assert 0 <= result['contact_f1'] <= 1 and 0 <= result['distance_tolerant_f1'] <= 1
        checked += 1
    assert checked == 113
    with tempfile.TemporaryDirectory(prefix='compat-', dir=root / 'deploy/hyak-20261118') as tmp:
        episode = prepare_pocket(structures, selection['active_task_ids'][0], Path(tmp) / 'episode')
        assert (episode / 'input/predicted.cif').is_file()
        assert (episode / 'evaluator/task.json').is_file()
        # The existing backend must fail closed on Linux.
        from pocket_explorer.environment import Sandbox
        try:
            Sandbox(episode).execute('true', 1)
        except RuntimeError as error:
            assert 'requires macOS' in str(error)
        else:
            raise AssertionError('Unexpected unsandboxed Linux execution')
    drafts = list((root / 'chembl_pubchem_mining/runs/2026-11-13/draft_environments').glob('*.json'))
    assert len(drafts) == 3
    for path in drafts:
        MeasuredPool.load(path)
    report = dict(status='PASS', graph_environments=len(observations), exact_jump_checks=jumps,
                  retained_structure_tasks=checked, draft_environments=len(drafts),
                  model_calls=0, provider_calls=0, slurm_job_id=os.environ['SLURM_JOB_ID'],
                  pocket_shell_backend='unavailable_on_linux_fails_closed',
                  versions={p: importlib.metadata.version(p) for p in
                            ['numpy', 'rdkit', 'gemmi', 'requests', 'openai-codex']})
    (root / 'deploy/hyak-20261118/compatibility.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
