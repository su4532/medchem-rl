"""Two-panel summary: RL screen gains vanish on fresh seeds; truncation costs more.

Colors are the validated reference-palette categorical slots 1 and 2.
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, INK, MUTED = '#257de0', '#f47230', '#191919', '#666666'

# Screen (2 validation seeds, checkpoint selected on them) vs fresh matched seeds.
ARMS = [('Potency\nbonus', 4.19, -5.58, (-18.74, 3.82)),
        ('Reward\nscaling', 6.15, -3.03, (-9.50, 2.92))]


def main():
    rep = json.loads((HERE / 'report.json').read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))
    fig.patch.set_facecolor('white')

    x = range(len(ARMS))
    w = 0.36
    ax1.bar([i - w / 2 for i in x], [a[1] for a in ARMS], w, color=BLUE, label='Screen (2 seeds, selected on them)')
    ax1.bar([i + w / 2 for i in x], [a[2] for a in ARMS], w, color=ORANGE, label='Fresh matched seeds')
    for i, a in enumerate(ARMS):
        lo, hi = a[3]
        ax1.plot([i + w / 2, i + w / 2], [lo, hi], color=INK, lw=2, solid_capstyle='butt', zorder=3)
        ax1.text(i - w / 2, a[1] + .4, f'+{a[1]:.2f}', ha='center', va='bottom', color=INK, fontsize=10)
        ax1.text(i + w / 2, a[2] - .9, f'{a[2]:.2f}', ha='center', va='top', color=INK, fontsize=10)
    ax1.axhline(0, color=MUTED, lw=1)
    ax1.set_xticks(list(x)); ax1.set_xticklabels([a[0] for a in ARMS], color=INK)
    ax1.set_ylabel('Change in elite recall (pp)', color=INK)
    ax1.set_title('RL gains do not survive fresh rollout seeds', color=INK, fontsize=12, loc='left')
    ax1.legend(frameon=False, fontsize=9, loc='lower left')
    ax1.text(.02, .94, 'vertical line = 95% paired bootstrap CI', transform=ax1.transAxes,
             color=MUTED, fontsize=8.5)
    ax1.set_ylim(-21, 11)

    labels = ['Truncated\nepisodes', 'Episodes that\nspent the budget', 'Overall\nobserved', 'Overall, no\ntruncation (what-if)']
    vals = [rep['recall_truncated'], rep['recall_complete'],
            rep['observed_overall_recall'], rep['projected_overall_recall_without_truncation']]
    colors = [ORANGE, BLUE, MUTED, MUTED]
    bars = ax2.bar(range(4), vals, 0.6, color=colors)
    bars[3].set_hatch('//'); bars[3].set_edgecolor('white')
    for i, v in enumerate(vals):
        ax2.text(i, v + .4, f'{v:.1f}%', ha='center', va='bottom', color=INK, fontsize=10)
    pct = 100 * rep['truncated_fraction']
    ax2.set_xticks(range(4)); ax2.set_xticklabels(labels, color=INK, fontsize=9)
    ax2.set_ylabel('Elite recall (%)', color=INK)
    ax2.set_title(f'Overlong turns end {pct:.0f}% of episodes', color=INK, fontsize=12, loc='left')
    ax2.set_ylim(0, 28)

    for ax in (ax1, ax2):
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_color(MUTED)
        ax.tick_params(colors=MUTED)
        ax.grid(axis='y', color='#e6e6e6', lw=.8)
        ax.set_axisbelow(True)
    fig.suptitle('Untrained Inkling-2-Mini, 10 validation campaigns, 10% assay allowance',
                 color=MUTED, fontsize=9.5, x=.007, ha='left', y=.022)
    fig.tight_layout(rect=(0, .075, 1, 1))
    out = HERE / 'summary.png'
    fig.savefig(out, dpi=200, facecolor='white')
    print(out)


if __name__ == '__main__':
    main()
