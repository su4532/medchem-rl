"""Summarize verified trajectories without exposing model text."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'results'
data=out/'report.json'
v=json.loads((out/'VERIFIED').read_text())
assert v['report_sha256']==hashlib.sha256(data.read_bytes()).hexdigest()
assert v['replayed']==128 and v['adjusted']==64
r=json.loads(data.read_text())
plan=json.loads((root/'plan.json').read_text())
arms=r['panels']
labels={'ppo_reference':'PPO 300 at 0.05','base_adjusted':'Vanilla at 0.58'}
keys=['base_adjusted','ppo_reference']
lines=['# Full-context Inkling comparison','',
'The 20% assay allowance includes the supplied starting measurement. Eight held-out targets contribute eight paired seeds each. Elite recall averages the percentage of all distinct elites recovered within each target and then across targets. Every rollout counts, including assays completed before a cutoff. Both policies used the space left after the actual prompt within a 65,536-token context.','',
'| Policy | Elite recall | Generated | Reasoning | Input | New assays | Full budget | Cutoffs |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for k in keys:
    a=arms[k]['metrics']
    lines.append(f"| {labels[k]} | {a['recall']:.2f}% | {a['generated']:,.0f} | {a['reasoning']:,.0f} | {a['inputs']:,.0f} | {a['assays']:.1f} | {a['completed']}/64 | {a['cutoffs']}/64 |")
h=r['high']
d=r['ppo_minus_base_pp']['high']
lines+=['',f"PPO minus vanilla was {d['macro_delta_pp']:+.2f} percentage points (exploratory p = {d['target_unit_p']:.4f}). Tokens and assays are means per scheduled rollout. Vanilla generated {h['generated_gap']:.1%} more output tokens and used {h['input_gap']:.1%} more input tokens than PPO. The tolerance for an approximate match was 15% in mean generated tokens.",
        '', '## Budget checks','',
        '| Comparison | Vanilla tokens | PPO tokens | Vanilla recall | PPO recall | PPO minus vanilla | Exploratory p |',
        '|---|---:|---:|---:|---:|---:|---:|']
for k,method in [('common_token_allowance','Common ceiling'),('equal_spend_sensitivity','Equal output within pair')]:
    a=r[k]['high']
    u,w,t=a['base'],a['ppo'],a['ppo_minus_base_pp']
    lines.append(f"| {method} | {u['tokens']:,.0f} | {w['tokens']:,.0f} | {u['recall']:.2f}% | {w['recall']:.2f}% | {t['macro_delta_pp']:+.2f} pp | {t['target_unit_p']:.4f} |")
lines+=['','The fixed ceiling is 137,171 generated tokens per rollout. Models did not see this additional limit. Only assays completed by the cutoff count. The paired check shortens both histories to the smaller generated output count within each target and seed. That horizon depends on model behavior. Both are retrospective checks. Matching generated tokens leaves prompt processing and opportunities to assay compounds unequal. Each p-value uses a two-sided paired sign flip across eight targets, without adjustment for multiple comparisons.',
        '','## By target','',
        '| Target | Total assays | Elites | Vanilla | PPO 300 | PPO minus vanilla | Vanilla output | PPO output |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
for label in plan['heldout']:
    a,b=[arms[k]['targets'][label] for k in keys]
    s=a['episodes'][0]
    m,n=a['metrics'],b['metrics']
    lines.append(f"| {label} | {s['budget']} | {s['elites']} | {m['recall']:.2f}% | {n['recall']:.2f}% | {n['recall']-m['recall']:+.2f} pp | {m['generated']:,.0f} | {n['generated']:,.0f} |")
lines+=['','The archived PPO checkpoint is from update 300. Vanilla effort 0.58 was estimated by interpolating log mean response length on training prompts. It was selected without using new held-out scores. The incomplete vanilla run with a 16,384-token cap is excluded. Task context, target protein references and their construct uncertainties are preserved from the original panel.']
if (out/'paired_check.json').exists():
    c=json.loads((out/'paired_check.json').read_text())
    same=c['results']['equal_assays']
    pair=r['equal_spend_sensitivity']['high']
    lines+=['','## How many assays fit in the same output budget?','',
        f"At the same generated-token count within a pair, PPO completed {pair['ppo']['assays']:.2f} new assays on average and vanilla completed {pair['base']['assays']:.2f}. To compare decisions at similar depth, I scored both histories through the smaller number of completed assays in each pair ({c['mean_assays']:.2f} on average). Recall was {same['vanilla']:.2f}% for vanilla and {same['ppo']:.2f}% for PPO, a gap of {same['delta_pp']:+.2f} percentage points (exploratory p = {same['p']:.4f}).",
        '', 'This extra check was added after reviewing the full results. It suggests that the number of assays completed within a token budget matters. The comparison cannot separate how the policies allocate tokens from which compounds they select. Eight targets leave substantial uncertainty.',
        '', '[Paired data](results/paired_check.json) · [Full report](results/report.json) · [Training reward](../rl_length_from350_20261225/README.md)']
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
