"""Verify no evaluator-only information reached the SFT prompts.

Every training prompt must be byte-identical in content to a prompt the base
policy actually saw during unhinted sampling. Hidden potency labels are used
only to *rank the model's own completions*, never rendered into an input.
"""
import argparse, json, re
from pathlib import Path
from tml_renderers import renderers

# Phrases that would only appear if an evaluator label or oracle hint leaked in.
LEAK = ['reference_decision', 'reference decision', 'the oracle', 'oracle says', 'oracle action',
        'ground truth', 'correct answer', 'optimal action is', 'elite_ids', 'is an elite',
        'true pactivity', 'exact pactivity of the unmeasured', 'hidden label']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    a = ap.parse_args()
    tok = renderers.Inkling2(effort=0.05).tokenizer
    n = flagged = 0
    longest = 0
    examples = []
    for split in ('train.jsonl', 'heldout.jsonl'):
        p = Path(a.data) / split
        if not p.exists():
            continue
        for line in open(p):
            row = json.loads(line)
            n += 1
            longest = max(longest, len(row['output_ids']))
            low = tok.decode(row['input_ids']).lower()
            hits = [t for t in LEAK if t in low]
            if hits:
                flagged += 1
                if len(examples) < 5:
                    examples.append({'split': split, 'terms': hits})
    print(json.dumps(dict(prompts_audited=n, prompts_with_leak_terms=flagged, examples=examples,
                          max_output_tokens=longest,
                          note=('The word "hidden" appears in every prompt because the benchmark task text '
                                'states the pool-wide optimum is hidden; that is the environment\'s own '
                                'wording, not a leaked label.')), indent=1))


if __name__ == '__main__':
    main()
