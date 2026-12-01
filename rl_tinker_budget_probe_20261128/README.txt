Paired assay-budget diagnostic

Frozen parent step35 checkpoint, independently preserved with optimizer.
64 paired seeds at 10 new assays (11 total measurements) and 3 new assays (4 total).
Only the budget and its necessary prompt wording change. No training in this probe.
Same free Inkling endpoint, effort0.2, temperature1, output cap4096, 64K context.
Same gain+5*elite reward; assay penalty remains off. Elite status is evaluator-private.
First-hit timing is recorded privately; episodes continue to budget exhaustion.
Original 3-assay RL control remains unchanged and running.

Probe source and configuration are hashed at first launch. Resume with:
/Users/linair23/Desktop/projects/medchem-llm/.venv-tinker/bin/python -u /Users/linair23/Desktop/projects/medchem-llm/rl_tinker_budget_probe_20261128/source/probe.py

Evidence: bootstrap.json, capture-intent.json, configuration.json, lineage.json,
experiment.json, results/, analysis.json, audit.json, REPORT.txt.
The proposed next experiment is a 10-to-7-to-5-to-3 new-assay curriculum,
conditional on observing elite discoveries at the larger budget.
