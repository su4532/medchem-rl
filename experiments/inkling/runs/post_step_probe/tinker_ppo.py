"""Guarded PPO updates through Tinker's custom-loss callback.

Rewards and advantage calculation belong to the trainer. Each callback checks
the saved completion likelihoods before computing gradients. The coordinator
owns checkpoint publication and recovery from interrupted operations.
"""
import inspect
import math
import time

import tinker
import torch

CLIPPING = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}


class LikelihoodMismatch(RuntimeError):
    def __init__(self, message, audits):
        super().__init__(message)
        self.audits = audits
        self.restored = False


class PolicyVersionMismatch(ValueError):
    pass


class RejectedOptimizerUpdate(RuntimeError):
    def __init__(self, loss_before, loss_after):
        super().__init__(
            f"Updated PPO loss did not improve: before={loss_before:.8g}, after={loss_after:.8g}"
        )
        self.loss_before = loss_before
        self.loss_after = loss_after
        self.restored = False


def make_datum(record, advantage, loss_divisor, *, completion_weights=False):
    prompt, completion = record["input_ids"], record["output_ids"]
    old = record["sampling_logps"]
    if not prompt or not completion or len(completion) != len(old):
        raise ValueError("Incomplete token/logprob record")
    if not math.isfinite(advantage) or not math.isfinite(loss_divisor) or loss_divisor <= 0:
        raise ValueError("Invalid advantage/divisor")
    if any(not math.isfinite(value) for value in old):
        raise ValueError("Nonfinite sampling logprob")
    offset = len(prompt) - 1
    tokens = prompt + completion
    scaled = float(torch.tensor(advantage, dtype=torch.float32) / loss_divisor)
    loss_inputs = {
        "target_tokens": tokens[1:],
        "logprobs": [0.] * offset + old,
        "advantages": [0.] * offset + [scaled] * len(completion),
    }
    if completion_weights:
        loss_inputs["weights"] = [0.] * offset + [1.] * len(completion)
    return tinker.Datum(
        model_input=tinker.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs=loss_inputs,
    )


def split_records(episodes, advantages, token_budget, max_records):
    active = [
        (record, advantage)
        for episode, values in zip(episodes, advantages, strict=True)
        for record, advantage in zip(episode, values, strict=True)
        if advantage != 0
    ]
    if not active:
        raise ValueError("No nonzero per-turn advantages")
    chunks, chunk = [], []
    tokens = 0
    for record, advantage in active:
        size = len(record["input_ids"]) + len(record["output_ids"]) - 1
        if chunk and (tokens + size > token_budget or len(chunk) >= max_records):
            chunks.append(chunk)
            chunk, tokens = [], 0
        chunk.append((record, advantage))
        tokens += size
    if chunk:
        chunks.append(chunk)
    return chunks


def _completion_audits(records, logprobs, mean_limit=0.05, max_limit=1.):
    if len(records) != len(logprobs):
        raise LikelihoodMismatch("Training result count mismatch", [])
    audits = []
    for (record, _), values in zip(records, logprobs, strict=True):
        values = values.detach().float().flatten()
        offset = len(record["input_ids"]) - 1
        current = values[offset:]
        old = torch.tensor(record["sampling_logps"], dtype=torch.float32, device=current.device)
        if values.numel() != offset + old.numel() or not torch.isfinite(current).all():
            raise LikelihoodMismatch("Training completion logprobs have invalid shape or values", audits)
        error = (current - old).abs()
        ratio = (current - old).exp()
        audits.append(dict(
            mean=float(error.mean()),
            max=float(error.max()),
            tokens=current.numel(),
            completion_mean_ratio=float(ratio.mean()),
            completion_clipped_fraction=float(((ratio < 0.8) | (ratio > 1.2)).float().mean()),
        ))
    if any(item["mean"] > mean_limit or item["max"] > max_limit for item in audits):
        raise LikelihoodMismatch("Completion likelihood guard failed", audits)
    return audits


def audit_result(records, result, mean_limit=0.05, max_limit=1.):
    values = [output["logprobs"].to_torch() for output in result.loss_fn_outputs]
    return _completion_audits(records, values, mean_limit, max_limit)


def _clipped_completion_loss(current, old, advantages, loss_divisor):
    ratio = (current - old).exp()
    clipped = ratio.clamp(CLIPPING["clip_low_threshold"], CLIPPING["clip_high_threshold"])
    return -torch.minimum(ratio * advantages, clipped * advantages).sum() / loss_divisor


def _score_data(chunk):
    return [
        make_datum(record, advantage, 1., completion_weights=True)
        for record, advantage in chunk
    ]


def _callback_objective(data, logprobs, loss_divisor):
    terms = []
    for datum, current in zip(data, logprobs, strict=True):
        mask = datum.loss_fn_inputs["weights"].to_torch().bool()
        old = datum.loss_fn_inputs["logprobs"].to_torch()[mask]
        advantages = datum.loss_fn_inputs["advantages"].to_torch()[mask]
        terms.append(_clipped_completion_loss(current.flatten()[mask], old, advantages, loss_divisor))
    return sum(terms)


async def _updated_objective(client, chunks, loss_divisor, await_call):
    losses = []
    for chunk in chunks:
        data = _score_data(chunk)
        forward_data = [
            tinker.Datum(model_input=datum.model_input, loss_fn_inputs={
                name: datum.loss_fn_inputs[name] for name in ("target_tokens", "weights")
            })
            for datum in data
        ]
        response = await await_call(client.forward(forward_data, "cross_entropy"))
        logprobs = [output["logprobs"].to_torch().flatten() for output in response.loss_fn_outputs]
        for datum, values in zip(data, logprobs, strict=True):
            if values.numel() != datum.model_input.length:
                raise RuntimeError("Post-step logprobs have an invalid shape")
        objective = float(_callback_objective(data, logprobs, loss_divisor))
        if not math.isfinite(objective):
            raise RuntimeError("Post-step PPO objective is nonfinite")
        losses.append(objective)
    return math.fsum(losses)


async def direct_await(value):
    return await value


async def backward(client, chunks, loss_divisor, pipeline_depth=1,
                   await_call=direct_await, on_result=None):
    """Accumulate checked callback gradients in order, without applying a step."""
    if pipeline_depth < 1:
        raise ValueError("Pipeline depth must be positive")
    if not chunks or any(not chunk for chunk in chunks):
        raise ValueError("Need at least one nonempty backward chunk")
    if not math.isfinite(loss_divisor) or loss_divisor <= 0:
        raise ValueError("Invalid loss divisor")

    all_audits, metrics, timings, losses = [], [], [], []
    for index, chunk in enumerate(chunks):
        data = _score_data(chunk)
        audits = []

        def loss(data, logprobs):
            audits[:] = _completion_audits(chunk, logprobs)
            objective = _callback_objective(data, logprobs, loss_divisor)
            if not torch.isfinite(objective):
                raise LikelihoodMismatch("Callback PPO loss is nonfinite", audits)
            return objective, {"ppo_callback_loss": float(objective.detach())}

        started = time.perf_counter()
        result = await await_call(client.forward_backward_custom(data, loss))
        if len(audits) != len(chunk):
            raise LikelihoodMismatch("Callback completed without its likelihood checks", audits)
        all_audits.extend(audits)
        losses.append(result.metrics["ppo_callback_loss"])
        metrics.append(result.metrics)
        timings.append(dict(chunk=index, submitted_to_received_seconds=time.perf_counter() - started))
        if on_result:
            value = on_result(index, result, audits)
            if inspect.isawaitable(value):
                await value
    return dict(
        audits=all_audits, chunk_metrics=metrics, timings=timings, loss_sum=math.fsum(losses),
        transport="ppo_callback", pipeline_depth=1,
        diagnostic_scope="Completion likelihoods checked in the callback before backward.",
    )


async def guarded_update(client, chunks, config, checkpoint, restore_checkpoint, pipeline_depth=1,
                         await_call=direct_await, on_result=None):
    versions = {record.get("behavior_version") for chunk in chunks for record, _ in chunk}
    if versions != {checkpoint}:
        raise PolicyVersionMismatch(
            "Strict on-policy update requires every behavior version to match the committed learner checkpoint"
        )
    try:
        summary = await backward(
            client, chunks, config["loss_divisor"], pipeline_depth, await_call, on_result
        )
    except LikelihoodMismatch as exc:
        # Earlier chunks can have accumulated gradients. Retire the entire
        # client before restoring model weights and optimizer state.
        await restore_checkpoint(checkpoint)
        exc.restored = True
        raise

    try:
        result = await await_call(client.optim_step(tinker.AdamParams(
            learning_rate=config["learning_rate"],
            beta1=config["adam_beta1"],
            beta2=config["adam_beta2"],
            eps=config["adam_eps"],
            weight_decay=config["weight_decay"],
            grad_clip_norm=config["grad_clip_norm"],
        )))
        norm = result.metrics["unclipped_grad_l2:mean"]
        if not math.isfinite(norm) or norm <= 0:
            raise RuntimeError("Mixed-reward update has no finite positive gradient")

        before = summary["loss_sum"]
        after = await _updated_objective(client, chunks, config["loss_divisor"], await_call)
        scale = math.fsum(
            abs(advantage) * len(record["output_ids"])
            for chunk in chunks for record, advantage in chunk
        ) / config["loss_divisor"]
        roundoff = 8 * torch.finfo(torch.float32).eps * scale
        if before - after <= roundoff:
            raise RejectedOptimizerUpdate(before, after)
    except Exception as exc:
        # The proposed optimizer step may have mutated both weights and Adam
        # state. Publish or resume only after checking the proposed objective.
        await restore_checkpoint(checkpoint)
        if isinstance(exc, RejectedOptimizerUpdate):
            exc.restored = True
        raise
    summary["post_step_loss_sum"] = after
    summary["ppo_improvement"] = before - after
    return summary, result
