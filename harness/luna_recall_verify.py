"""Apply the historical Astra verification rules to Luna in separate storage."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'luna-target-recall-20261113'
PARENT = HERE / 'patent-target-probes-20261112'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def setup():
    destination = ROOT / 'verification'
    destination.mkdir(exist_ok=False)
    source = PARENT / 'verification'
    # Ordinary copies ensure new cache files and progress never mutate Astra.
    copied = {}
    for name in ['identities', 'assay-summaries', 'assay-details', 'http']:
        shutil.copytree(source / name, destination / name)
        for p in (source / name).rglob('*'):
            if p.is_file(): copied[str(p)] = sha(p)
    for name in ['uniprot-gene-mapping.json', 'manual-adjudications.json']:
        shutil.copy2(source / name, destination / name)
        copied[str(source / name)] = sha(source / name)
    codes = [HERE / n for n in ['patent_target_probe_audit.py', 'patent_probe_verify.py',
                              'patent_probe_assays.py', 'patent_probe_filter.py']]
    codes += [HERE / 'target-memory-20261112/verification_tools.py', Path(__file__).resolve()]
    for p in codes:
        dest = ROOT / 'verification-source' / p.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(p, dest)
    save(ROOT / 'verification-provenance.json', dict(
        copied_cache_pins=copied, code_pins={str(p):sha(p) for p in codes},
        parent_filtered_ligands_sha256=sha(PARENT / 'filtered-ligands.json'),
        rule='Identical historical identity/assay/structure filters. New lookups only where copied cache lacks the answer. No model inference or access to recall model contexts.'))
    print('Separate verification cache prepared.', flush=True)


def configure():
    config = json.loads((ROOT / 'verification-provenance.json').read_text())
    for path, digest in config['code_pins'].items():
        assert sha(path) == digest, 'Verification code changed: ' + path
    import patent_target_probe_audit as audit
    audit.ROOT = ROOT
    import patent_probe_verify as verify
    import patent_probe_assays as assays
    import patent_probe_filter as filtering
    assert verify.ROOT == assays.ROOT == filtering.ROOT == ROOT
    return verify, assays, filtering


def report():
    import numpy as np
    luna = json.loads((ROOT / 'filtered-ligands.json').read_text())
    astra = json.loads((PARENT / 'filtered-ligands.json').read_text())
    targets = json.loads((ROOT / 'recall/public/targets.json').read_text())['targets']
    rows = []
    for t in targets:
        tid = t['target_id']
        la = [x for x in luna if x['target_id'] == tid]
        aa = [x for x in astra if x['target_id'] == tid]
        ls, ass = {x['cid'] for x in la}, {x['cid'] for x in aa}
        rows.append(dict(target_id=tid, target=t['target'], organism=t['organism'],
            luna=len(ls), astra=len(ass), difference=len(ls)-len(ass), shared=len(ls&ass),
            luna_only=len(ls-ass), astra_only=len(ass-ls),
            luna_exact_structure=sum(bool(x['replicates_exact_structure']) for x in la),
            astra_exact_structure=sum(bool(x['replicates_exact_structure']) for x in aa)))
    responses = [json.loads(p.read_text()) for p in (ROOT / 'recall/responses').glob('T*/rep-*.json')]
    results = [json.loads(p.read_text()) for p in (ROOT / 'recall/calls').glob('T*/rep-*/result.json')]
    tids = [r['transport']['thread_id'] for r in results]
    assert len(tids) == len(set(tids))
    completion = json.loads((ROOT / 'recall/completion.json').read_text())
    assert completion['status'] == 'completed' and len(responses) == len(results) == 216
    rng = np.random.default_rng(20261113)
    differences = np.array([r['difference'] for r in rows])
    ci = np.quantile(differences[rng.integers(0, 72, size=(10000,72))].mean(axis=1), [.025,.975]).tolist()
    def summary(ligands, key):
        counts = [r[key] for r in rows]
        return dict(verified_target_compound_pairs=len(ligands),
            targets_with_verified_recall=sum(n>0 for n in counts), mean_per_target=statistics.mean(counts),
            median_per_target=statistics.median(counts), min_per_target=min(counts), max_per_target=max(counts),
            exact_structure_pairs=sum(bool(x['replicates_exact_structure']) for x in ligands),
            pairs_named_in_all_three=sum(len(x['replicates_named'])==3 for x in ligands),
            mean_per_single_call=sum(len(x['replicates_named']) for x in ligands)/216,
            unique_compound_cids=len({x['cid'] for x in ligands}))
    result = dict(status='complete', targets=72, calls_per_model=216, repeats_per_target=3,
        luna=summary(luna,'luna'), astra_historical=summary(astra,'astra'),
        shared_pairs=sum(r['shared'] for r in rows), luna_only_pairs=sum(r['luna_only'] for r in rows),
        astra_only_pairs=sum(r['astra_only'] for r in rows),
        target_win_tie_loss=dict(luna_more=sum(r['difference']>0 for r in rows),
            equal=sum(r['difference']==0 for r in rows), astra_more=sum(r['difference']<0 for r in rows)),
        paired_mean_difference_95_bootstrap=ci, bootstrap_unit='target/species group; 10000 resamples, descriptive historical comparison',
        raw_luna=dict(compound_mentions=sum(len(x['compounds']) for x in responses),
            supplied_structure_mentions=sum(bool(c['isomeric_smiles']) for x in responses for c in x['compounds']),
            output_limited_calls=sum(x['output_limited'] for x in responses),
            tool_events=sum(r['transport']['tool_events'] for r in results)),
        limitations=json.loads((ROOT / 'recall/run.json').read_text())['historical_limitations'],
        verification_coverage={name:dict(Counter(json.loads(p.read_text()).get('status','unknown')
            for p in (ROOT/'verification'/name).glob('*.json'))) for name in ['identities','assay-summaries','assay-details']})
    save(ROOT / 'comparison.json', result)
    save(ROOT / 'per-target-comparison.json', rows)
    with (ROOT/'per-target-comparison.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    ls, ass = result['luna'], result['astra_historical']
    lines = ['LUNA VS HISTORICAL ASTRA: VERIFIED TARGET-COMPOUND RECALL',
        '72 identical target/species prompts; three independent high-reasoning calls per target per model.',
        'Counts are the union of three calls; a compound associated with two targets counts as two pairs.',
        '', 'Metric | Luna | Astra',
        f"Verified compound-target pairs | {ls['verified_target_compound_pairs']} | {ass['verified_target_compound_pairs']}",
        f"Targets with verified recall | {ls['targets_with_verified_recall']} | {ass['targets_with_verified_recall']}",
        f"Mean verified pairs per target, all 72 | {ls['mean_per_target']:.2f} | {ass['mean_per_target']:.2f}",
        f"Median per target | {ls['median_per_target']} | {ass['median_per_target']}",
        f"Exact recalled structure pairs | {ls['exact_structure_pairs']} | {ass['exact_structure_pairs']}",
        f"Pairs named in all three calls | {ls['pairs_named_in_all_three']} | {ass['pairs_named_in_all_three']}",
        f"Mean verified pairs in one call | {ls['mean_per_single_call']:.2f} | {ass['mean_per_single_call']:.2f}",
        '', f"Shared pairs: {result['shared_pairs']}; Luna-only: {result['luna_only_pairs']}; Astra-only: {result['astra_only_pairs']}.",
        f"Target win/tie/loss (Luna vs Astra): {result['target_win_tie_loss']}.",
        f"Paired mean difference 95% descriptive target bootstrap: {ci}.",
        '', 'Verification uses the same independently resolved identity and compatible <=100 nM Ki/Kd/IC50/EC50 source-evidence rules.',
        'Binding affinity and functional/competition potency are distinct. Exact graph/stereochemistry is required for exact structure recall.',
        'Reference structures obtained from databases are external evidence, never model recall. Unresolved is not proof of incorrectness.',
        'Full numerical and mechanistic prose is not certified by the filter. Cached primary-source adjudications are applied identically.',
        '', 'LIMITATIONS', *result['limitations'],
        'Additional verification coverage may differ for model-specific answers; these are conservative source-supported counts.',
        '', 'PER TARGET: Luna / Astra / difference']
    lines += [f"{r['target_id']} {r['target']} [{r['organism']}]: {r['luna']} / {r['astra']} / {r['difference']:+d}" for r in rows]
    (ROOT/'RESULTS.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['setup','identities','summaries','details','filter','report'])
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    if args.command == 'setup': setup()
    elif args.command == 'report': report()
    else:
        verify, assays, filtering = configure()
        if args.command == 'identities': verify.collect(args.watch)
        elif args.command == 'summaries': verify.collect_assays(args.watch)
        elif args.command == 'details': assays.collect(args.watch)
        else: filtering.main()
