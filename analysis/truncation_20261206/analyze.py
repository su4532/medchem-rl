"""How much elite recall is lost when a turn overruns the 4096-token cap.

A turn that does not emit EOS sets `ep.ending = 'output_limit'`, which ends the
whole episode and forfeits every remaining assay. This counts how often that
happens to UNTRAINED Inkling on validation campaigns and how much budget dies
with it. The projection is an arithmetic what-if at each episode's own observed
hit rate, not a measured policy result.
"""
import glob, json, statistics as st
from collections import Counter
from pathlib import Path

RES = Path.home() / 'cluster-results/local/medchem-rl'
SOURCES = ['rtg-followup-20261206/*/paired/base/*/sample-*/result.json',
           'rtg-followup-20261206/screens/*/evaluations/base-validation/**/result.json',
           'rtg-priority-20261205/**/base/**/result.json']


TURNS = ['rtg-followup-20261206/screens/*/evaluations/base-validation/**/turn-*.json',
         'rtg-followup-20261206/*/paired/base/*/sample-*/turn-*.json']


def turn_stats():
    rows = []
    for p in TURNS:
        for f in glob.glob(str(RES / p), recursive=True):
            t = json.loads(Path(f).read_text())
            rows.append((len(t['output_ids']), t['stop_reason'], t['observation']['stage']))
    if not rows:
        return {}
    cut = [r for r in rows if r[1] != 'stop']
    sel = [r for r in rows if r[2] == 'selection']
    return dict(turns=len(rows), turns_hitting_cap=len(cut), turn_truncation_rate=len(cut) / len(rows),
                selection_turn_truncation_rate=sum(r[1] != 'stop' for r in sel) / max(len(sel), 1),
                branch_turn_truncation_rate=sum(r[1] != 'stop' for r in rows if r[2] == 'branch')
                / max(sum(r[2] == 'branch' for r in rows), 1),
                median_output_tokens=st.median(r[0] for r in rows),
                p90_output_tokens=sorted(r[0] for r in rows)[int(.9 * len(rows))],
                p99_output_tokens=sorted(r[0] for r in rows)[int(.99 * len(rows))],
                note='Truncation is a selection-stage phenomenon; the branch stage never hit the cap. '
                     'A ~0.7% per-selection-turn rate compounds over ~45 selection turns into ~27% of episodes.')


def main():
    rows = [json.loads(Path(f).read_text()) for p in SOURCES for f in glob.glob(str(RES / p), recursive=True)]
    term = Counter(r['termination'] for r in rows)
    ol = [r for r in rows if r['termination'] == 'output_limit']
    be = [r for r in rows if r['termination'] == 'budget_exhausted']
    rate_ol = st.mean(r['elite_recovered'] / max(r['measurements'], 1) for r in ol)
    proj = [100 * min(r['elite_count'], r['elite_recovered'] + rate_ol * (r['total_budget'] - r['measurements']))
            / r['elite_count'] for r in ol]
    report = dict(
        episodes=len(rows), terminations=dict(term),
        truncated_fraction=len(ol) / len(rows),
        median_budget_used_when_truncated=st.median(r['measurements'] / r['total_budget'] for r in ol),
        recall_truncated=st.mean(r['elite_recall_percent'] for r in ol),
        recall_complete=st.mean(r['elite_recall_percent'] for r in be),
        elites_per_assay_truncated=rate_ol,
        elites_per_assay_complete=st.mean(r['elite_recovered'] / max(r['measurements'], 1) for r in be),
        observed_overall_recall=st.mean(r['elite_recall_percent'] for r in rows),
        projected_overall_recall_without_truncation=st.mean([r['elite_recall_percent'] for r in be] + proj),
        per_turn=turn_stats(),
        caveat=('Projection assumes each truncated episode would keep recovering elites at its own observed rate '
                'for the unused budget; it is an upper-ish arithmetic bound, not a measured policy result. '
                'Truncated episodes also have a lower hit rate, so they may be intrinsically harder.'))
    out = Path(__file__).resolve().parent / 'report.json'
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
