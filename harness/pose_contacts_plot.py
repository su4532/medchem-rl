"""Standalone scientific figure for the completed matched comparison."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def build(root):
    result = json.loads((root/'summary.json').read_text())
    means = [r for r in result['summaries'] if r['group'] == 'all']
    if not means:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    x = np.arange(4)
    for metric, label, color in [('contact_f1', 'Contact F1', '#285f99'),
                                 ('distance_tolerant_f1', 'Distance F1 (±0.5 Å)', '#bc6226')]:
        axes[0].plot(x, [r[metric] for r in means], 'o-', label=label, color=color)
    axes[0].axhline(means[0]['baseline_contact_f1'], color='#285f99', linestyle=':', linewidth=1,
                    label='Unchanged fold: contact F1')
    axes[0].axhline(means[0]['baseline_distance_tolerant_f1'], color='#bc6226', linestyle=':', linewidth=1,
                    label='Unchanged fold: distance F1')
    axes[0].set(xticks=x, xticklabels=['0', '1', '10', '100'], xlabel='Assay results supplied',
                ylabel='Mean F1', ylim=(0, 1), title='Absolute prediction quality')
    axes[0].legend(fontsize=8, loc='lower left')
    for metric, label, color, offset in [('contact_f1', 'Contact F1', '#285f99', -.09),
                                       ('distance_tolerant_f1', 'Distance F1', '#bc6226', .09)]:
        values = [r for r in result['paired_effects'] if r['metric'] == metric]
        y = np.array([r['mean_delta'] for r in values]); lo = np.array([r['ci95'][0] for r in values]); hi = np.array([r['ci95'][1] for r in values])
        axes[1].errorbar(np.arange(3)+offset, y, yerr=[np.maximum(y-lo, 0), np.maximum(hi-y, 0)],
                         fmt='o', capsize=4, color=color, label=label)
    axes[1].axhline(0, color='#666666', linewidth=1)
    axes[1].set(xticks=np.arange(3), xticklabels=['1', '10', '100'], xlabel='Assay results supplied',
                ylabel='F1 change versus 0 assays', title='Paired assay contribution')
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.18)
    fig.suptitle(f"Astra high • {result['matched_tasks']} tasks / {result['matched_environments']} environments", fontsize=12)
    fig.supxlabel('Equal-weight environments; intervals resample target clusters. One LLM call per condition.', fontsize=8)
    fig.savefig(root/'assay-contact-comparison.png', dpi=200)
    fig.savefig(root/'assay-contact-comparison.svg')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--output', type=Path, required=True)
    build(parser.parse_args().output.resolve())
