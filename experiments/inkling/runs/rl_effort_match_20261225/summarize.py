"""Render verified aggregate results without exposing model text."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
out=root/'results'
data=out/'report.json'
assert json.loads((out/'VERIFIED').read_text())['report_sha256']==hashlib.sha256(data.read_bytes()).hexdigest()
r=json.loads(data.read_text())
plan=json.loads((root/'plan.json').read_text())
arms=r['panels']
labels={'base_reference':'Vanilla 0.05','ppo_reference':'PPO 300 at 0.05','base_adjusted':'Vanilla 0.70','ppo_adjusted':'PPO 300 at lower effort'}
keys=['base_reference','base_adjusted','ppo_reference']+(['ppo_adjusted'] if 'ppo_adjusted' in arms else [])
lines=['# Inkling at comparable output budgets','',
'The 20% assay allowance includes the supplied starting measurement. Each of eight held-out targets contributes eight paired seeds. Elite recall averages the percentage of all distinct elites recovered within each target and then across targets. All episodes count, including those cut short by the 16,384-token per-decision limit.','',
'| Policy | Elite recall | Generated | Reasoning | Input | New assays | Full budget | Cutoffs |',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for k in keys:
    a=arms[k]['metrics']
    lines.append(f"| {labels[k]} | {a['recall']:.2f}% | {a['generated']:,.0f} | {a['reasoning']:,.0f} | {a['inputs']:,.0f} | {a['assays']:.1f} | {a['completed']}/64 | {a['cutoffs']}/64 |")
h=r['high']
lines+=['',f"Tokens and assays are means per scheduled rollout. Higher-effort vanilla used {h['generated_gap']:+.1%} generated tokens and {h['input_gap']:+.1%} input tokens relative to PPO. The criterion for an approximate match is a mean generated-token difference within 15%.",
        '', '## Budget checks','',
        '| Comparison | Vanilla tokens | PPO tokens | Vanilla recall | PPO recall | PPO minus vanilla | Exploratory p |',
        '|---|---:|---:|---:|---:|---:|---:|']
for k,method in [('common_token_allowance','Common limit'),('equal_spend_sensitivity','Equal output within pair')]:
    for level in ['high','low']:
        a=r[k][level]
        u,v,t=a['base'],a['ppo'],a['ppo_minus_base_pp']
        lines.append(f"| {method}, {level} | {u['tokens']:,.0f} | {v['tokens']:,.0f} | {u['recall']:.2f}% | {v['recall']:.2f}% | {t['macro_delta_pp']:+.2f} pp | {t['target_unit_p']:.4f} |")
lines+=['','The high comparison uses vanilla at 0.70 against PPO at 0.05. The low comparison uses the archived vanilla run. The fixed limits are 100,855 and 25,816 generated tokens. Models did not see these extra limits. Only assays completed by each cutoff count. The paired check shortens both histories to the smaller realized output count per seed, so its horizon depends on model behavior. Each p-value uses a two-sided paired sign flip across eight targets, without adjustment for multiple comparisons.',
        '','## By target','',
        '| Target | Total assays | Elites | Vanilla 0.05 | Vanilla 0.70 | PPO 300 at 0.05 |',
        '|---|---:|---:|---:|---:|---:|']
for label in plan['heldout']:
    a=[arms[k]['targets'][label] for k in keys[:3]]
    s=a[0]['episodes'][0]
    lines.append(f"| {label} | {s['budget']} | {s['elites']} | "+' | '.join(f"{x['mean_recall_percent']:.2f}%" for x in a)+' |')
(root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
