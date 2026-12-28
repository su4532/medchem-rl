"""Summarize BRD4 test coverage and compare trajectories up to the strict stop."""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, 'deps')
import duckdb

def read(p):
    return json.loads(p.read_text())

def tests(p):
    ids = []
    for f in sorted(p.glob('*/exchange.json')):
        exchange = read(f)
        for response in exchange['messages'][1:]:
            result = json.loads(response['content'])
            ids.extend(rec['molecule_id'] for rec in result.get('results', []) if not rec.get('error'))
        assert len(ids) == exchange['tests']
    return ids

if __name__ == '__main__':
    base, strict, branch = map(Path, ('base','ppo300','format_feedback/ppo300'))
    con = duckdb.connect(config={'threads': 2})
    con.execute("create view scores as select * from read_parquet('release/screens/brd4/store/scores_brd4.parquet')")
    facts = read(strict/'oracle_facts.json')
    seeds = set(facts['seed_molecule_ids'])
    prefix = tests(strict)
    assert len(prefix) == 24
    paths = [base, strict]
    if Path('format_feedback/DONE').exists():
        assert tests(branch)[:len(prefix)] == prefix
        assert read(branch/'start.json') == read(strict/'start.json')
        for pattern in ['*/exchange.json', '*/*/request.json.gz', '*/*/response.json.gz']:
            for orig in strict.glob(pattern):
                assert (branch / orig.relative_to(strict)).read_bytes() == orig.read_bytes()
        paths.append(branch)
    rows = []
    for p in paths:
        ids = tests(p)
        scores = dict(con.execute('select molecule_id, hit_score from scores where hit=1 and molecule_id in (select unnest(?))',[ids]).fetchall())
        for n in sorted({len(prefix),len(ids)}):
            seen = set(ids[:n])
            best = max([facts['base']] + [scores[i] for i in seen if i in scores])
            gap = (best-facts['base']) / (facts['ceiling']-facts['base'])
            if n == len(ids):
                assert abs(gap-read(p/'result.json')['score']) < 1e-7
            rows.append(dict(run=str(p),tests=n,distinct=len(seen),new_distinct=len(seen-seeds),new_hits=len((seen-seeds) & scores.keys()),best=best,first_test_at_best=next((j for j,i in enumerate(ids[:n],1) if scores.get(i)==best),0),reward=gap))
    output = csv.DictWriter(sys.stdout,fieldnames=rows[0])
    output.writeheader()
    output.writerows(rows)
