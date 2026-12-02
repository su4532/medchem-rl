Elite-recall Inkling training handoff (prepared 2026-12-01)
========================================================

Entry point: source/train.py. No training has been launched by this preparation.
The earlier source/run.py and configuration.json remain a single-campaign pilot;
use the multicampaign commands below for this experiment.

Setup, from the repository root
------------------------------
git checkout codex/results-inventory-20261201
git pull --ff-only
python3 -m venv "$HOME/.cache/medchem-recall-venv"
source "$HOME/.cache/medchem-recall-venv/bin/activate"
python -m pip install 'torch==2.15.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r rl_elite_recall_20261201/requirements.live.txt

Python 3.13, CPU torch 2.15.0, tinker 0.40.1, tml-renderers 0.5.0 and numpy
2.4.3 were tested locally. Rendering requires the newer PyTorch stable ABI;
the system torch 2.10 fails. The historical requirements.lock.txt is preserved
for the old pilot, not the dependency recipe for this new runner.

Use your Tinker account with access to the configured free Inkling route.
Set TINKER_API_KEY securely in your shell. The school llmproxy key is a different
service and does not authenticate Tinker. Do not put keys into Git or commands.
Official SDK setup: https://tinker-docs.thinkingmachines.ai/tinker/quickstart/

Offline verification (no credentials or model calls)
--------------------------------------------------
python -B -m unittest discover -s rl_elite_recall_20261201/source -p 'test_*.py' -v
python -B rl_elite_recall_20261201/source/train.py preflight --run-dir "$HOME/medchem-runs/recall-pilot-20261201"

The complete checks include actual SDK data objects, Inkling rendering/parsing,
token masking, a CPU optimizer update, scripted episode replay, and fake-provider
training/validation/test/resume. They do not establish live account access or
server-side training success. Without live dependencies the three provider
tests skip; install the recipe above and require zero skipped tests.

Preflight verifies every input hash, all split boundaries, exact-label validity,
and the 5% budget, then runs uniform legal random and best-measured-branch
baselines on training/validation. Both continue to exhaustion, not first hit.
The latter chooses the strongest measured branch with legal endpoints, then a
random legal distance and endpoint; it is a simple control, not a learned SAR
model. Each baseline uses 16 repeats per campaign. Full offline baselines take
a few minutes on CPU; their compact results are in offline_checks.json.

Live smoke run, then bounded pilot (explicit model calls)
--------------------------------------------------------
python -B rl_elite_recall_20261201/source/train.py train --config rl_elite_recall_20261201/smoke.json --run-dir "$HOME/medchem-runs/recall-smoke-20261201"
python -B rl_elite_recall_20261201/source/train.py train --run-dir "$HOME/medchem-runs/recall-pilot-20261201"

The smoke configuration permits one training group of two attempts, at most one
optimizer update, and one validation attempt on the first validation campaign.
This reduced validation is only for the smoke run. It verifies the live
path if it reaches those steps; a zero-advantage group causes no optimizer
update. It has separate caps of 200 sample invocations, 64,000 completion tokens
and one hour. Inspect progress.json, interruption.json and evaluations before
launching the pilot; a capped smoke is not a successful optimizer smoke.

The pilot uses eight attempts on the same campaign per training group, then
moves through a deterministic shuffled campaign order. It stops at the FIRST of:
12 actual optimizer updates; 24 sampled groups; eight consecutive groups with
no reward differences; 4,000 sample invocations; 2,000,000 completion tokens; or
four hours from its original start. This is a small pilot, not a pass through
all 100 training campaigns. There are 98 eligible training campaigns after the
reachability exclusion below. Caps are intentionally conservative.
Training uses rank-16 LoRA and a clipped policy-gradient loss with within-group
mean-centered advantages. The saved terminal reward credits every generated
completion in that episode; prompt/ledger tokens are masked from the loss.

Output allowances are reserved before concurrent sampling, so the token cap
can stop a run with some unused tokens. Failed/interrupted samples are charged
at their full allowance. Caps count SDK sample invocations, not internal HTTP
retries. Runtime/package changes, unavailable free model, nonzero storage rate,
insufficient checkpoint headroom, or likelihood mismatch stop the run. There
is no fallback to another model. No historical remote checkpoints are touched.

Baseline, validation, and final test
------------------------------------
The base adapter is evaluated on validation before training. Validation attempts
use identical seeds across checkpoints and are separate from training seeds;
the pilot uses one attempt on each of ten validation campaigns.
Validation runs every eight sampled groups and at the end, including groups
that produced no optimizer update. Selection uses mean per-campaign elite
recall. Strict improvements replace best.json; ties retain the earlier policy,
including the base policy. Starting recall, final recall, signed change,
elite counts, any-hit, potency gain, assay use, and failures are logged.

Test campaigns receive no policy rollouts during training/preflight. When the
training configuration and model-selection rule are finished, run once:
python -B rl_elite_recall_20261201/source/train.py test --run-dir "$HOME/medchem-runs/recall-pilot-20261201"

This evaluates the initial and validation-selected checkpoints with paired test
seeds, and the two cheap controls, saving test-comparison.json. It has a separate
fixed cap of 2,000 sample invocations, 1,000,000 completion tokens and two hours.
Re-running a completed test returns its saved result. Partial tests resume from
saved episodes under the same caps. Do not tune against test results or launch
multiple split/seed searches and call them one held-out evaluation. With two
model repeats on ten campaigns this is an exploratory pilot, not strong
statistical evidence. Choose any larger final evaluation before revealing test.

Resume and outputs
------------------
Repeat the SAME command, config, code and run directory. Optimizer state,
rollout evidence, usage counters and original deadline are preserved. Frozen
metadata catches code/config/data drift. A second process cannot own the same
run directory. Never change the run directory to evade an exhausted cap.

An uncommitted optimizer attempt leaves pending-update.json and refuses blind
resume. Inspect server receipts and saved state before manual recovery; an
exception after an optimizer request does not prove the request failed.
Completed group commits resume from their saved checkpoint without reapplying
the update. Retained checkpoints are bounded by the sampled-group cap; no
automatic deletion affects old experiments. Keep the initial and best states
until final test. Checkpoints belong to the launching Tinker account; cross-
account handoff may require provider sharing, not just copying a run folder.

Key files in each run directory:
experiment.json and runtime.json: frozen inputs, configuration and versions
progress.json and usage.json: committed optimizer state, stop reason and caps
training-schedule.json: campaign order and excluded impossible campaigns
training/group-*/: raw requests/responses, per-turn tokens, scores and gradients
evaluations/: per-campaign episodes and macro-averaged checkpoint summaries
best.json and report.json: validation-selected checkpoint and pilot result
test-comparison.json: explicit final held-out comparison
offline/: cheap baseline results and input checks

Dataset and objective
---------------------
panel/ includes all 120 frozen gap95-panel views: 100 gap-selected and 20 random
controls. Files are compressed, normalized primary-only inputs (~4 MB total),
with original and normalized hashes. No secondary-property objective is used.
The new split has 100 train, ten validation and ten test campaigns. Campaigns
linked by target name, provenance group or identical recorded SMILES stay
together. Previous five-target pilot targets are forced into training. Shared
scaffolds, equivalent nonidentical SMILES, synonyms and pretraining exposure
are not ruled out. This is a held-out-target-name/campaign split for THIS run;
the team has benchmarked these data before, so it is not a pristine external test.
The strata differ somewhat between splits; counts are recorded in diagnostics.

The elite set consists of finite exact pActivity values within log10(3) of the
full-pool best exact value, inclusive tolerance 1e-10. Censored measurements
are bounds and never elite point labels. Each episode gets floor(0.05*N) total
measurements including its supplied start. There is no STOP or first-hit ending.
Reward = newly measured distinct elites / all exact elites. Initial elite credit
is excluded from training reward but included in reported final recall. No
potency-gain term or binary-hit bonus remains. Full-pool labels and reward
feedback are evaluator-only; model inputs contain only public context, current
legal candidates and the acquired measurement ledger.

Two training views cannot reach any elite under their fixed budget, as certified
by shortest-path distance and maximum jump length three. They stay in the split
and offline diagnostics but are excluded from training sampling. Validation/test
views all have a reachable elite. Reachability of one elite does not establish
that every elite can be recovered; the separate counting bound is not a full
graph-route oracle. Recall should always be read alongside budget and controls.

Rebuild panel/ only into a new destination:
python -B rl_elite_recall_20261201/source/prepare.py --source-panel /path/to/restored/harness/gap95-panel-20261122 --output /fresh/panel
Source release: https://github.com/su4532/medchem-rl/releases/tag/workspace-20261201
The committed normalized panel is sufficient to run; no Hyak mount is needed.
