Fixed10% assay-budget Tinker RL continuation

Resume completed control step100 weights and AdamW optimizer.
For this80-compound environment: floor(0.10*80)=8 total measurements,
including1 supplied start, leaving7 NEW assays per episode.
No STOP or assay penalty. Same gain+5*elite reward and other learning settings.
Continue for100 additional optimizer updates, cap200 groups and16 hours.
64 paired evaluation seeds at baseline100 and total updates120/150/200,
all at the new10% budget. Keep latest2 checkpoints plus evaluated milestones.
Prior runs, including the zero-elite budget probe, remain frozen and separate.

Run/resume: .venv-tinker/bin/python -u rl_tinker_fixed10pct_20261128/source/fixed_budget.py
Evidence: configuration.json, lineage.json, experiment.json, progress.json,
status.json, results/, learning-curve.json, REPORT.txt, audit.json.
