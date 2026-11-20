"""Verify frozen data, exact saved requests, independent threads, and raw completions."""
import argparse
import hashlib
import json
from pathlib import Path
from pose_contacts_llm import MODEL, answer, read_events
from pose_contacts_prepare import save
from pose_contacts_protocol import INSTRUCTIONS, SCHEMA


def build(root):
    protocol = json.loads((root/'protocol.private.json').read_text())
    issues = []; threads = []; calls = 0
    for file, digest in protocol['source_hashes'].items():
        for path in [root/file, root.parent/Path(file).name]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                issues.append('Changed source '+str(path))
    for tid, digest in protocol['task_hashes'].items():
        if hashlib.sha256((root/'private/tasks'/f'{tid}.json').read_bytes()).hexdigest() != digest:
            issues.append('Changed task '+tid)
    for directory in sorted((root/'llm').iterdir()):
        response = directory/'response.json'
        if not response.exists():
            issues.append('Incomplete call '+directory.name); continue
        calls += 1
        request = json.loads((directory/'request.json').read_text())
        expected = dict(model=MODEL, effort='high', instructions=INSTRUCTIONS,
            prompt=(root/'public/prompts'/f'{directory.name}.txt').read_text(), schema=SCHEMA)
        if request != expected:
            issues.append('Request mismatch '+directory.name)
        record = json.loads(response.read_text())
        observed = answer(read_events(directory/'events.jsonl'))
        if record['text'] != observed['text'] or record['turn_id'] != observed['turn_id']:
            issues.append('Completion mismatch '+directory.name)
        thread = json.loads((directory/'thread.json').read_text())['thread_id']
        threads.append(thread)
        if record.get('thread_id') != thread:
            issues.append('Thread mismatch '+directory.name)
    if len(set(threads)) != len(threads):
        issues.append('Reused thread across conditions')
    targets = json.loads((root/'fold-targets.private.json').read_text())
    checked = 0
    for target in targets:
        paths = list((root/'fold-jobs').glob('*/artifacts/'+target['name']+'.cif'))
        if not paths:
            continue
        if len(paths) != 1:
            issues.append('Duplicate fold '+target['name']); continue
        digest = hashlib.sha256(paths[0].read_bytes()).hexdigest()
        for tid in target['task_ids']:
            p = root/'private/initial-contacts'/f'{tid}.json'
            if not p.exists():
                continue
            checked += 1
            if json.loads(p.read_text())['mapping']['structure_sha256'] != digest:
                issues.append('Fold used for input changed '+tid)
    result = dict(status='PASS' if not issues else 'FAIL', calls_checked=calls,
        independent_threads=len(set(threads)), task_fold_hashes_checked=checked,
        original_tasks_checked=len(protocol['task_hashes']), issues=issues,
        scope='Saved SDK requests and completions; actual HTTP message isolation separately checked by the offline wire audit.')
    save(root/'integrity-audit.json', result); print(json.dumps(result, indent=2))
    if issues:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output.resolve())
