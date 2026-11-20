"""Read-only replay of Luna's saved requests, responses and private thread index."""
import json
from pathlib import Path
import sqlite3

import jsonschema
import luna_target_recall as run


def main():
    root = run.ROOT
    cfg = json.loads((root / 'recall/run.json').read_text())
    targets = json.loads((root / 'recall/public/targets.json').read_text())['targets']
    expected_jobs = {(t['target_id'], rep) for t in targets for rep in (1, 2, 3)}
    assert len(targets) == 72 and len(expected_jobs) == 216
    assert len(cfg['jobs']) == 216 and {tuple(job) for job in cfg['jobs']} == expected_jobs
    checks = []
    thread_ids = set()
    state = Path(cfg['state_directory'])
    db = sqlite3.connect(f'file:{state / "sqlite/state_5.sqlite"}?mode=ro', uri=True)
    for tid, rep in cfg['jobs']:
        directory = root / 'recall/calls' / tid / f'rep-{rep}'
        result = json.loads((directory / 'result.json').read_text())
        request = json.loads((directory / 'request.json').read_text())
        assert request == run.request(tid)
        public = root / 'recall/public' / f'{tid}.json'
        assert run.sha(public) == run.sha(run.PARENT / 'recall/public' / f'{tid}.json')
        events_file = directory / 'call.events.jsonl'
        receipt = json.loads((directory / 'call.receipt.json').read_text())
        assert run.sha(events_file) == receipt['events_sha256']
        events = [json.loads(s) for s in events_file.read_text().splitlines()]
        replay = run.sdk.normalize_events(events)
        stored = json.loads((directory / 'call.response.json').read_text())
        assert replay['response'] == stored['response']
        answer_file = root / 'recall/responses' / tid / f'rep-{rep}.json'
        answer = json.loads(answer_file.read_text())
        raw_answer = json.loads(replay['response']['output'][0]['content'][0]['text'])
        assert answer == raw_answer and answer['target_id'] == tid
        jsonschema.validate(answer, request['schema'])
        assert run.sha(answer_file) == result['response_sha256']
        thread_id = result['transport']['thread_id']
        assert thread_id == receipt['thread_id'] == stored['thread_id']
        assert thread_id not in thread_ids
        thread_ids.add(thread_id)
        row = db.execute('SELECT rollout_path, model, reasoning_effort FROM threads WHERE id=?', (thread_id,)).fetchone()
        assert row and Path(row[0]).resolve().is_relative_to(state)
        assert row[1:] == ('gpt-6-luna', 'high'), row[1:]
        rollout = [json.loads(line) for line in Path(row[0]).read_text().splitlines()]
        inputs = [e['payload'] for e in rollout if e['type'] == 'response_item'
                  and e['payload'].get('role') in ['user', 'developer', 'system']]
        user_inputs = [m for m in inputs if m['role'] == 'user']
        developer_inputs = [m for m in inputs if m['role'] == 'developer']
        assert len(user_inputs) == 1 and len(developer_inputs) >= 1
        assert len(inputs) == len(user_inputs) + len(developer_inputs)
        assert user_inputs[0]['content'] == [{'type': 'input_text', 'text': request['prompt']}]
        base = (root / 'runtime/instructions.txt').read_text().strip()
        assert all(len(m['content']) == 1 and m['content'][0]['text'].strip() == base for m in developer_inputs)
        assert sum(e['type'] == 'turn_context' for e in rollout) == 1
        assert result['status'] == 'completed' and result['transport']['tool_events'] == replay['tool_events'] == 0
        checks.append(dict(target_id=tid, replicate=rep, thread_id=thread_id,
            response_sha256=run.sha(answer_file), events_sha256=run.sha(events_file),
            independent_thread=True, private_rollout_and_index=True, schema_valid=True, replay_matches=True))
    assert len(checks) == 216
    provenance = json.loads((root / 'verification-provenance.json').read_text())
    changed = [p for p, sha in provenance['copied_cache_pins'].items() if run.sha(p) != sha]
    assert not changed, changed
    assert run.sha(run.PARENT / 'filtered-ligands.json') == provenance['parent_filtered_ligands_sha256']
    run.save(root / 'evidence-audit.json', dict(status='PASS', completed_calls=216,
        independent_threads=len(thread_ids), unexpected_tool_events=0,
        parent_prompts_byte_identical=True, parent_verification_files_unchanged=True,
        private_sqlite_index_verified=True, actual_rollout_input_messages_allowlisted=True,
        requested_model='gpt-6-luna', requested_effort='high',
        returned_backend_snapshot_available=False, checks=checks))
    print('Evidence replay PASS: 216 independent Luna/high calls; private storage; zero tool events; Astra artifacts unchanged.')


if __name__ == '__main__':
    main()
