"""Plot the three observed suite means without changing frozen benchmark files.

Example:
  pilot/.venv/bin/python -B harness/plot_frontier_repeat_means.py \
    --results harness/frontier100-q75-triplicate-20261109/results.json \
    --output output/frontier100-q75-triplicate-repeat-means-20261110
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter


LABELS = {
    'luna-high': 'Luna · high',
    'terra-high': 'Terra · high',
    'sol-low': 'Sol · low',
    'sol-medium': 'Sol · medium',
    'sol-high': 'Sol · high',
    'sol-xhigh': 'Sol · extra-high',
    'astra-high': 'Astra · high',
    'qwen-thinking': 'Qwen · thinking',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.results.read_bytes()
    results = json.loads(raw)
    assert results['status'] == 'complete'
    assert (results['environments'], results['replicates'], results['episodes']) == (100, 3, 2400)
    assert set(results['summary']) == set(LABELS)
    means = {arm: results['summary'][arm]['replicate_means'] for arm in LABELS}
    assert all(len(values) == 3 for values in means.values())
    args.output.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.labelcolor': '#263441', 'text.color': '#263441',
                         'xtick.color': '#52616e', 'ytick.color': '#263441',
                         'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(11, 8.6))
    fig.subplots_adjust(left=.22, right=.965, bottom=.12, top=.815)
    colors = ['#176b91', '#c76219', '#7a4fa1']
    for i in range(len(LABELS)):
        if i % 2 == 0:
            ax.axhspan(i-.45, i+.45, color='#f1f5f7', zorder=0)
    for rep, (offset, color) in enumerate(zip((-.23, 0, .23), colors)):
        for i, values in enumerate(means.values()):
            x, y = values[rep], i + offset
            ax.scatter(x, y, s=48, color=color, edgecolor='white', linewidth=.65,
                       label=f'Repeat {rep+1}' if i == 0 else None, zorder=3)
            ax.annotate(f'{x:.3f}', (x, y), xytext=(9, 0), textcoords='offset points',
                        va='center', ha='left', color=color, fontsize=10, zorder=4)
    ax.set(yticks=range(len(LABELS)), yticklabels=list(LABELS.values()),
           xlim=(.58, .93), ylim=(len(LABELS)-.55, -.55),
           xlabel='Mean net reward (pActivity improvement − 0.01 × assays)')
    ax.xaxis.set_major_locator(MultipleLocator(.05))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.tick_params(axis='y', length=0, pad=14, labelsize=12)
    ax.tick_params(axis='x', length=0, pad=8)
    ax.grid(axis='x', color='#dce3e8', linewidth=.7, zorder=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc='lower left', bbox_to_anchor=(-.015, 1.025), ncol=3,
              frameon=False, columnspacing=2.4, handletextpad=.5)
    fig.text(.22, .945, 'Three repeat means', fontsize=21, weight='bold', ha='left')
    fig.text(.22, .906, 'Same 100 environments in each repeat · 75-decision cap',
             fontsize=12, color='#52616e', ha='left')
    fig.text(.22, .048, 'Each point averages 100 episodes. All failures remain in the means.',
             fontsize=10, color='#52616e', ha='left')
    for extension in ('.png', '.svg', '.pdf'):
        fig.savefig(args.output.with_suffix(extension), dpi=200, facecolor='white')
    plt.close(fig)
    args.output.with_suffix('.json').write_text(json.dumps({
        'source': str(args.results.resolve()),
        'source_sha256': hashlib.sha256(raw).hexdigest(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'episodes_per_point': 100, 'replicate_means': means,
        'intervals': None, 'all_failures_retained': True,
    }, indent=2) + '\n')
    print(json.dumps({'plot': str(args.output.with_suffix('.png').resolve()),
                      'conditions': len(means), 'points': sum(map(len, means.values()))}))


if __name__ == '__main__':
    main()
