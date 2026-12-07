# Native PPO with pipelined gradient requests

Use [`harness/tinker_ppo.py`](../harness/tinker_ppo.py) to send existing
GRPO-style advantages to Tinker's built-in PPO loss. This is an explicit opt-in
transport, used by the P2X3 continuation from optimizer update 16 on December 7,
2026. Its source is identical to the transport used in that continuation.

Rewards, reward-to-go, leave-one-out baselines and advantage normalization stay
in the trainer. This module preserves the original prompt/completion token IDs,
sets prompt advantages to zero, divides completion advantages by the trainer's
fixed loss divisor, accumulates chunk gradients, and submits one Adam step only
after every returned likelihood check passes.

## Dependencies and offline checks

The exercised environment used Python 3.11, `tinker==0.40.1` and `torch==2.15.0`.
Use a dedicated environment with those versions to reproduce the checks:

```sh
python3.11 -m venv .venv-native-ppo
.venv-native-ppo/bin/python -m pip install -r harness/requirements-tinker-ppo.txt
.venv-native-ppo/bin/python -m unittest discover -s harness/tests -p 'test_tinker_ppo.py' -v
```

These six tests make no model/API calls and need no credentials. They cover
original token IDs and prompt masking, positive/negative/zero advantages and
both clipping boundaries, completion-only diagnostics, draining and restoring
after a failed check without an optimizer step, ordered pipelining, and rejection
of stale behavior-policy versions before GPU work.

Live use takes an already authenticated Tinker training client. Let the SDK
resolve each teammate's credentials normally. The helper creates no model,
chooses no paid/free model route, and changes no authentication configuration.

## Scheduling

```text
Collect a complete rollout group under checkpoint K
    -> compute rewards, returns and advantages locally
    -> split original turn records into gradient chunks
    -> submit chunks 1, 2, 3, 4
    -> receive/check chunk 1, submit chunk 5; repeat
    -> all chunk checks pass
    -> one Adam step
    -> save and commit the next checkpoint, then publish its sampling snapshot
```

Depth 4 means four outstanding requests on one training client. Tinker controls
GPU scheduling. Every chunk in the update uses the same weights; pipelining does
not introduce intermediate optimizer steps or overlap the next group's rollouts
with this group's training. Use depth 1 to run the same native loss serially.

## Trainer integration

Each record is one original model decision:

```python
record = {
    "input_ids": [...],           # original prompt IDs
    "output_ids": [...],          # original completion IDs, including thinking
    "sampling_logps": [...],      # one behavior log probability per output ID
    "behavior_version": checkpoint,
}
```

`episodes` is a list of record lists, one list per rollout. `advantages` has the
same nested shape, with one scalar per record. Preserve the trainer's existing
return calculation and any normalization. Do not concatenate independent turns
or retokenize saved text.

Call the helper from the trainer's existing checkpoint/resume coordinator:

```python
import asyncio

from harness.tinker_ppo import guarded_update, split_records


async def update_group(state, episodes, advantages, config):
    # state holds this trainer's service, training client and committed checkpoint.
    checkpoint = state["checkpoint"]
    chunks = split_records(
        episodes, advantages,
        token_budget=config["backward_token_budget"],
        max_records=config["backward_max_records"],
    )

    async def wait(operation):
        return await asyncio.wait_for(
            operation, timeout=config["operation_timeout_seconds"]
        )

    async def restore_checkpoint(path):
        import tinker

        # Retire the dirty client and all accumulated gradients first.
        await state["service"].close("errored")
        state["service"] = tinker.ServiceClient()
        state["client"] = await wait(
            state["service"].create_training_client_from_state_with_optimizer(path)
        )

    return await guarded_update(
        state["client"], chunks, config, checkpoint, restore_checkpoint,
        pipeline_depth=4,
        await_call=wait,
        # Optional on_result(index, result, audits) persists per-chunk diagnostics.
    )
```

The result is `(summary, optimizer_result)`. `summary` contains completion-only
likelihood audits, chunk metrics, per-request timings, scalar loss sum and the
pipeline depth. Keep the trainer's original sequence of saving model **and Adam
state**, committing progress, then publishing the sampler. Checkpoint ownership,
retention, replay, journaling and environment/evaluation logic remain with that
trainer. Freeze this module with the source of a new run or a versioned
continuation.

Required configuration keys are `loss_divisor`, `learning_rate`, `adam_beta1`,
`adam_beta2`, `adam_eps`, `weight_decay` and `grad_clip_norm`. The integration
example also uses `backward_token_budget`, `backward_max_records` and
`operation_timeout_seconds`. Use the existing trainer's values. The P2X3 run's
divisor is 16384, chunk limits are 131072 tokens/24 records, and its effective
request timeout is 3600 seconds. Those are experiment settings, not requirements
for every trainer.

This implementation fixes PPO probability-ratio clipping at **0.8–1.2**. Integrate
it only with trainers using those thresholds. A `clip` field in `config` does not
override `CLIPPING`. Gradient-norm clipping is separately passed unchanged to
`tinker.AdamParams`. A group with all-zero advantages needs the trainer's existing
zero-group policy; `split_records` rejects groups without nonzero advantages.

## Likelihood checks and recovery

Every record's `behavior_version` must equal the committed checkpoint. Mixed,
missing or stale versions raise `PolicyVersionMismatch` before submission.

The guard compares returned current-policy completion log probabilities with the
saved sampling log probabilities: maximum mean absolute difference 0.05 and
maximum token difference 1.0. Shape mismatches and nonfinite returned values also
fail. Unlike the older callback path, native PPO has already computed gradients
when these probabilities return; the check still happens before any optimizer
step is requested.

On `LikelihoodMismatch`, the helper drains the other queued gradient requests,
calls `restore_checkpoint`, and re-raises. The callback must retire the dirty
client and restore **weights plus optimizer state**, as in the example. Do not
catch the exception and continue using the original client.

Other failures, including timeouts and cancellation, propagate to the trainer's
existing recovery coordinator. Treat a partly accumulated gradient state or an
uncertain optimizer/save response as an interrupted update: retire that client
and recover from the last durably committed weights-and-optimizer checkpoint
before retrying. The helper is not an automatic retry or checkpoint manager.

Server PPO statistics include zero-advantage prompt positions. Use the helper's
completion-only audits for policy drift/clip diagnostics; prompt-inclusive server
KL and clipping fractions can look large even when completion probabilities
agree.

## Validation and performance status

Four paired timing trials on the same representative saved chunks produced:

| Path | Median gradient-call wall time |
| --- | ---: |
| Original callback | 76.90 s |
| Native PPO, serial | 38.37 s |
| Native PPO, pipeline depth 4 | 11.49 s |

That is 2.00x for native PPO and another 3.34x for pipelining, 6.69x combined.
The measurement excludes rollout generation, Adam and checkpoint publication;
service load and rate-limit waiting affect production wall time. On the first
production native update, 80 chunks took 26.7 minutes including one 23.4-minute
gap in returned results. The remaining 3.3 minutes is not a GPU-only measurement
or a controlled production comparison. Pipelining does not bypass provider quotas.

Scalar losses and returned log probabilities agree in the saved-batch tests.
Tinker does not expose raw parameter-gradient arrays. The initial adapter-update
comparison exceeded its strict recorded tolerances; repeated executions of the
same method also varied. The subsequent representative comparison found
callback-versus-pipeline differences of about 3.6% of the callback update
magnitude, versus about 4.0% between callback repeats. Its confidence bounds
remain inconclusive, not a certificate of equivalence.

The repeatability audit was explicitly paused at **41/62 trials** on December 7:
8 zero-gradient controls and 6 clipping controls passed; all 24 representative
replays and 3 of 24 full-batch replays completed. It remains paused. The user
explicitly selected this transport for the P2X3 continuation; this publication
does not change any existing trainer's default or certify numerical equivalence.
Private rollout data, checkpoint IDs, credentials and raw parameter exports are
not needed to import the helper and are not included in this change.

The older callback performs a preliminary probability forward pass and then a
second forward/backward through its custom loss. Native PPO performs one
forward/loss/backward. See the official [PPO documentation](https://tinker-docs.thinkingmachines.ai/tinker/losses/ppo/)
and [asynchronous API guide](https://tinker-docs.thinkingmachines.ai/tinker/howto/concurrency_async/).
