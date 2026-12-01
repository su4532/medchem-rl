One-environment Inkling 2 Mini free RL pilot — November 27, 2026

Requested: a small RL run using the existing RL setup and a before/after check.
Selected the first environment in the parent manifest before any Inkling samples:
ROR-gamma, 80 compounds, four total measurements including the fixed starting
compound, three new assays. The copied parent environment, panel and common
reward code are unchanged; hashes are in parent-source-checksums.json.

This follows the explicitly shaped RL follow-up, not the separate binary-only
benchmark: best exact measured pActivity gain over start + 5 * any global elite
hit. Report the binary recovery score separately. No assay-use penalty, voluntary
STOP, or early-termination bonus. Full ledger and short rationales are replayed;
all freshly generated completion tokens, including reasoning, receive credit.

Fresh Inkling adapter, LoRA rank 16, attention/MLP enabled, unembedding disabled.
Temperature 1, full vocabulary, 4,096 output tokens, effort 0.2. Mean-centered
terminal advantages with no std normalization or KL; PPO clip 0.2, sum over
completion tokens / (8*256). AdamW LR 1e-5, beta1=.9, beta2=.999, eps=1e-8,
weight decay zero, gradient clip 1.0. The custom loss checks sampling versus
teacher-forcing probabilities before backward with the parent's mean <=.05 and
max <=1 nat thresholds. CPU torch only computes loss on returned log probabilities;
all model inference and training are on Tinker.

Five actual optimizer updates maximum, at most ten groups of eight trajectories.
Sixteen baseline and sixteen final evaluation episodes use identical evaluation
seeds, separate from training. Two fixed blocks of eight report pass@8; hit rate
and mean gain/reward are also reported. Same environment and start as training:
this is an in-sample learning check with small sample size.

Provider differences are explicit in configuration.json. Qwen weights cannot be
transferred; Tinker controls its supported adapter layout/scaling and arithmetic.
The loss, optimizer hyperparameters, environment, prompts and history semantics
are retained. TML renderer/tokenizer replace the Qwen chat template; exact
rendered prompt IDs, original responses and sampling log probabilities are saved.

Only thinkingmachines/Inkling-2-Mini:peft:65536:free may be requested. Current
provider pricing was checked: prefill/sample/train $0; positive prepaid balance
required. Live checkpoint storage rate is $0 with no existing checkpoints. No
paid fallback or storage plan change. Each committed update gets a durable
checkpoint; final sampler is retained. No new AWS/IPD/Hyak resources used.

Run with ../.venv-tinker/bin/python source/run.py from this directory or the
absolute script path from the project root. The runner restores optimizer state
from the last committed checkpoint on continuation. It replays saved turns and
never treats provider failures as policy zeroes. Resume after a lost optimizer
reply uses a fresh training client from the previous committed checkpoint.
Sources/configuration/packages are frozen in experiment.json on first launch.

References checked:
https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/
https://tinker-docs.thinkingmachines.ai/tinker/losses/custom/
https://tinker-docs.thinkingmachines.ai/cookbook/inkling/tml-renderers/
https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/

The high-effort compatibility attempt is preserved in ../rl_tinker_pilot_20261127_v2.
It was stopped with zero optimizer updates after repeated output-limit endings.
This lower-effort run restarts baseline evaluation from the same initial adapter;
high-effort rollouts are not pooled into either evaluation arm.
