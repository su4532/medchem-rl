# A B A positive control

The task is to emit exactly three uppercase letters separated by spaces.
The allowed letters are A and B. The response begins at the visible
answer marker, and the sampler can emit up to three tokens. The evaluator
checks the original token IDs. All eight sequences and their optional
leading-space encodings were verified as three tokens.

The training reward is one third per matching position in a valid
sequence. For example, A B A earns 1, B B A earns 2/3, and B A B earns 0.
Malformed completions earn 0. The scalar positional reward goes through
the existing leave-one-out baseline. Exact sequence match is the primary
evaluation metric. The prompt never states the rewarded sequence.

On-policy training uses batches of eight, rank-8 Inkling 2 Mini LoRA
on attention and expert MLP, native PPO with ratio clip [0.8, 1.2], the
existing fixed loss divisor of 16,384, and AdamW at 3e-6. The run targets
eight optimizer steps, with up to three attempts per mixed-reward group.
The loaded checkpoint and original sampler are shared with the earlier
synthetic coin controls. The trained and baseline samplers are evaluated
on the same 48 independent seeds.

`results/baseline/summary.json` contains the initial prompt screen using
the neutral wording shown to the user. It produced 43 exact matches in
48 trials and selected A at the first position every time. That worker
was stopped before its first optimizer step. `variant_run.py` selects a
new prompt from equivalent wordings using untrained likelihoods, then
writes the selected prompt, method and evidence beneath `results/selected`.

Each optimizer step writes the sampler snapshot and raw on-policy
evidence. Every second step also saves the Adam state.
Paired scoring reports exact match, all three position accuracies, invalid
completions, and teacher-forced probability of the rewarded three-token
sequence, summing over the two allowed leading-space encodings.

## Outcome

The first screened wording produced almost exclusively the two alternating
sequences. After one update its exact-match count fell from 9/48 to 1/48.
All next 24 training samples received zero reward, ending that trial.

The separately initialized follow-up used the screened prompt with the
largest probability of partial credit. Its user message was “Choose any
valid sequence. B A A and A B B are examples of the required format.”
All eight training batches contained partially correct outputs. Exact match
went from 29/48 to 31/48 on the paired seeds (two-sided exact p = 0.625).
The computed model probability of the target moved from 59.67% to 56.92%,
with a high of 68.53% after update 3. This was one training run per wording.
The trained follow-up sampler and Adam state have seven-day TTLs.
