"""Per-campaign elite-recall change of the reward-scaling checkpoint (group 008):
2-seed screen (where it was selected) vs 5 fresh matched seeds."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

R = Path.home() / 'cluster-results/local/medchem-rl/rtg-followup-20261206'
EV = R / 'screens/10pct_standardized/evaluations'
BLUE, ORANGE, INK, MUTED = '#257de0', '#f47230', '#191919', '#666666'


def per_env(summary):
    s = json.load(open(summary))
    return {k: v['elite_recall_percent'] for k, v in s['per_environment'].items()}


base, sel = per_env(EV / 'base-validation/summary.json'), per_env(EV / 'group-008/summary.json')
screen = {k: sel[k] - base[k] for k in base}
fresh_doc = json.load(open(R / 'early-scaling-check/paired/comparison.json'))
fresh = {e['environment_id']: e['change_pp'] for e in fresh_doc['per_environment']}
envs = sorted(screen, key=lambda k: screen[k])
labels = [k.split('_')[2][:6] for k in envs]

fig, ax = plt.subplots(figsize=(9, 5.2))
y = range(len(envs)); h = .38
ax.barh([i + h / 2 for i in y], [screen[k] for k in envs], h, color=BLUE, label='Screen: 2 seeds (checkpoint selected on these)')
ax.barh([i - h / 2 for i in y], [fresh[k] for k in envs], h, color=ORANGE, label='Fresh: 5 matched seeds')
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(list(y)); ax.set_yticklabels(labels, color=INK, fontsize=9)
ax.set_xlabel('Elite recall change vs untrained Inkling (pp)', color=INK)
m_s = sum(screen.values()) / len(screen); m_f = fresh_doc['change_pp']; lo, hi = fresh_doc['paired_hierarchical_bootstrap95']
ax.set_title(f'Reward scaling, checkpoint g008: screen mean {m_s:+.2f} pp, fresh seeds {m_f:+.2f} pp (95% CI {lo:+.1f}, {hi:+.1f})',
             color=INK, fontsize=10.5, loc='left')
ax.legend(frameon=False, fontsize=9, loc='lower right')
ax.spines[['top', 'right']].set_visible(False); ax.spines[['left', 'bottom']].set_color(MUTED)
ax.tick_params(colors=MUTED); ax.grid(axis='x', color='#e6e6e6', lw=.8); ax.set_axisbelow(True)
fig.text(.01, .01, '10 validation campaigns, 10% assay allowance. Campaign labels are BindingDB patent-hash prefixes.', color=MUTED, fontsize=8.5)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(Path(__file__).parent / 'reward_scaling_screen_vs_fresh.png', dpi=200, facecolor='white')
print('screen mean %.2f, fresh %.2f' % (m_s, m_f))
