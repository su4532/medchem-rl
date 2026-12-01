Fixed20% assay-budget Tinker RL continuation

Resume completed fixed10pct step200 weights AND AdamW optimizer.
For the80-compound environment:16 total measurements include1 provided start,
leaving15 NEW assays. Only budget and experiment/reporting metadata change.
Same gain+5*elite reward, group8, LR1e-5, terminal credit and sampling settings.
100 additional updates, at most200 groups and24 hours.
64 paired evaluation seeds at total updates200/220/250/300, all at20%.
The initial20% evaluation measures the larger-budget effect before training;
subsequent evaluations compare learning at that SAME budget.
Keep latest2 own training states and milestone states. All parent evidence stays frozen.

Run/resume: .venv-tinker/bin/python -u rl_tinker_fixed20pct_20261129/source/fixed_budget.py
