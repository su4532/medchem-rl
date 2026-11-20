"""Small on-policy, multi-turn TRL GRPO run with explicit gradient evidence."""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import time

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
from trl import GRPOConfig, GRPOTrainer
from environment import Campaign, split_model_reply


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append(path, obj):
    with Path(path).open("a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")
        f.flush()


class Rollouts:
    def __init__(self, args, tokenizer):
        self.args, self.tokenizer = args, tokenizer
        self.specs, self.groups, self.rows = {}, [], []
        names = ["pim1"] if args.mode == "contacts" else args.environments
        for seed in args.seeds:
            for name in names:
                env = self.campaign(name, seed)
                prompt = env.initial_prompt()
                key = hashlib.sha256(prompt.encode()).hexdigest()
                self.specs[key] = (name, seed)
                self.rows.append({"prompt": prompt})
        self.group_counter = 0

    def campaign(self, name, seed):
        return Campaign(self.args.data, name, seed, self.args.horizon, self.args.mode == "contacts",
                        thinking=self.args.thinking, allow_stop=self.args.allow_stop,
                        prompt_version=getattr(self.args, "prompt_version", "legacy"),
                        prompt_json_encoding=self.args.prompt_json_encoding)

    def __call__(self, prompts, trainer):
        # TRL 1.17.1's RepeatSampler already repeats each dataset row G times.
        # Check the actual slice rather than multiplying it a second time.
        if len(prompts) != self.args.group_size or len(set(prompts)) != 1:
            raise ValueError(f"Expected one group of {self.args.group_size} identical prompts, got {len(prompts)}")
        name, seed = self.specs[hashlib.sha256(prompts[0].encode()).hexdigest()]
        model = trainer.accelerator.unwrap_model(trainer.model_wrapped)
        was_training = model.training
        model.eval()
        batch = {"prompt_ids": [], "completion_ids": [], "env_mask": [], "logprobs": None,
                 "episode_reward": []}
        group = {"group": self.group_counter, "optimizer_step_before": trainer.state.global_step,
                 "environment": name, "seed": seed, "mode": self.args.mode, "trajectories": []}
        if hasattr(self.args, "policy_checkpoint"):
            group["policy_checkpoint"] = self.args.policy_checkpoint
        try:
            for sample in range(len(prompts)):
                started = time.time()
                env = self.campaign(name, seed)
                initial = self.tokenizer.apply_chat_template(
                    env.initial_messages(prompts[sample]), tokenize=True,
                    add_generation_prompt=True, enable_thinking=self.args.thinking, return_dict=False)
                if not isinstance(initial, list) or not all(isinstance(i, int) for i in initial):
                    raise TypeError("Chat template must return a flat token-ID list")
                full, generated, mask = list(initial), [], []
                outputs, spans = [], []

                def inject(text):
                    # Append a real user turn and assistant prefix, all external/masked.
                    ids = self.tokenizer.encode("\n", add_special_tokens=False) + self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": text}], tokenize=True,
                        add_generation_prompt=True, enable_thinking=self.args.thinking, return_dict=False)
                    spans.append({"kind": "environment", "start": len(generated), "length": len(ids)})
                    full.extend(ids); generated.extend(ids); mask.extend([0] * len(ids))

                def generate(limit, stage):
                    if len(full) + limit > self.args.max_sequence_tokens:
                        raise RuntimeError("Trajectory exceeds the declared context limit; no silent truncation")
                    ids = torch.tensor([full], dtype=torch.long, device=trainer.accelerator.device)
                    input_length, generation_started = len(full), time.time()
                    with torch.no_grad():
                        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=limit, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            use_cache=True, pad_token_id=self.tokenizer.pad_token_id)
                    new = out[0, len(full):].tolist()
                    if not new:
                        raise RuntimeError("No generated tokens")
                    spans.append({"kind": "assistant", "stage": stage, "start": len(generated), "length": len(new)})
                    full.extend(new); generated.extend(new); mask.extend([1] * len(new))
                    text = self.tokenizer.decode(new, skip_special_tokens=True)
                    eos = model.generation_config.eos_token_id
                    eos = [eos] if isinstance(eos, int) else (eos or [])
                    ended = new[-1] in eos
                    record = {"text": text, "tokens": len(new), "stage": stage,
                        "input_tokens": input_length, "max_new_tokens": limit, "ended_with_eos": ended,
                        "hit_token_limit": len(new) == limit and not ended,
                        "elapsed_seconds": time.time() - generation_started}
                    try:
                        reasoning, answer = split_model_reply(text, self.args.thinking)
                        if not ended:
                            raise ValueError("Response ended at the output-token limit")
                        record.update(reasoning=reasoning, final_answer=answer, parse_error=None)
                        close_id = self.tokenizer.convert_tokens_to_ids("</think>")
                        record["reasoning_tokens"] = new.index(close_id) if self.args.thinking else 0
                    except ValueError as error:
                        record.update(reasoning=None, final_answer=None, parse_error=str(error), reasoning_tokens=None)
                        env.invalid = True
                        env.generation_failure = "output_token_limit" if not ended else "invalid_reasoning_format"
                    outputs.append(record)
                    print(json.dumps({"event":"response", "environment":name, "group":self.group_counter,
                        "sample":sample, "stage":stage, "tokens":record["tokens"],
                        "reasoning_tokens":record["reasoning_tokens"], "parse_error":record["parse_error"]}), flush=True)
                    return record["final_answer"]

                for turn in range(self.args.horizon):
                    text = generate(self.args.decision_max_new_tokens, "decision")
                    if text is None:
                        break
                    if not env.act(text):
                        break
                    if env.observation()["terminated"]:
                        break
                    inject(env.observation_prompt())
                contact_text = None
                if self.args.mode == "contacts" and not env.stopped and not env.invalid:
                    inject(env.terminal_prompt())
                    contact_text = generate(self.args.contact_max_new_tokens, "contacts")
                score = env.score(contact_text)
                assert len(generated) == len(mask) and any(mask)
                batch["prompt_ids"].append(initial)
                batch["completion_ids"].append(generated)
                batch["env_mask"].append(mask)
                batch["episode_reward"].append(score["reward"])
                trajectory = {"sample": sample, "score": score, "outputs": outputs,
                    "prompt_tokens": len(initial), "model_tokens": sum(mask), "environment_tokens": len(mask) - sum(mask),
                    "sequence_tokens": len(full), "transitions": env.transitions, "state": env.controller.state(),
                    "adapter_state": env.adapter_state(), "elapsed_seconds": time.time() - started,
                    "token_spans": spans}
                group["trajectories"].append(trajectory)
                append(self.args.output / "rollouts.jsonl", {**{k:v for k,v in group.items() if k != "trajectories"}, **trajectory})
                append(self.args.output / "tokens.jsonl", {"group": self.group_counter, "sample": sample,
                    "prompt_ids": initial, "completion_ids": generated, "env_mask": mask})
                print(json.dumps({"event": "rollout", "environment": name, "group": self.group_counter, "sample": sample, **score}), flush=True)
            rewards = batch["episode_reward"]
            group["reward_range"] = max(rewards) - min(rewards)
            group["potency_range"] = max(t["score"]["potency_gain"] for t in group["trajectories"]) - min(t["score"]["potency_gain"] for t in group["trajectories"])
            group["unique_action_paths"] = len({tuple(tr.get("action") for tr in t["transitions"]) for t in group["trajectories"]})
            self.groups.append(group)
            save(self.args.output / "groups.json", self.groups)
            self.group_counter += 1
            return batch
        finally:
            model.train(was_training)


class GradientEvidence(TrainerCallback):
    def __init__(self, output, rollouts):
        self.output, self.rollouts, self.records = output, rollouts, []
        self.before, self.pending = {}, None

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        params = {n:p for n,p in model.named_parameters() if p.requires_grad}
        self.before = {n:p.detach().float().cpu().clone() for n,p in params.items()}
        norm_sq = sum(float(p.grad.detach().float().square().sum().cpu()) for p in params.values() if p.grad is not None)
        self.pending = {"step": state.global_step + 1, "gradient_norm_after_clip": math.sqrt(norm_sq),
                        "gradient_finite": math.isfinite(norm_sq), "parameters_with_grad": sum(p.grad is not None for p in params.values()),
                        "environment": self.rollouts.groups[-1]["environment"],
                        "reward_range": self.rollouts.groups[-1]["reward_range"],
                        "potency_range": self.rollouts.groups[-1]["potency_range"]}

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.pending is None:
            raise RuntimeError("Optimizer callback did not capture gradients")
        delta_sq, changed = 0.0, 0
        for name, p in model.named_parameters():
            if name in self.before:
                delta = p.detach().float().cpu() - self.before[name]
                delta_sq += float(delta.square().sum())
                changed += int(torch.count_nonzero(delta))
        self.pending.update(parameter_delta_l2=math.sqrt(delta_sq), changed_parameters=changed)
        if not self.pending["gradient_finite"] or not math.isfinite(delta_sq):
            raise RuntimeError("Nonfinite gradients or update")
        self.records.append(self.pending)
        save(self.output / "gradient-evidence.json", self.records)
        print(json.dumps({"event": "optimizer_update", **self.pending}), flush=True)
        self.pending, self.before = None, {}

    def on_save(self, args, state, control, **kwargs):
        prefix = os.environ.get("RUN_S3_PREFIX")
        if prefix:
            subprocess.run(["aws", "s3", "sync", str(self.output), prefix + "/results/" + self.output.name + "/", "--only-show-errors"], check=True)


def environment_reward(episode_reward, **kwargs):
    return episode_reward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "data")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["traversal", "contacts"], default="traversal")
    p.add_argument("--environments", nargs="+", default=["pim1", "cdk9", "p2x3"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument("--horizon", type=int, default=3)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--max-sequence-tokens", type=int, default=32768)
    p.add_argument("--decision-max-new-tokens", type=int, default=4096)
    p.add_argument("--contact-max-new-tokens", type=int, default=4096)
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--allow-stop", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prompt-version", choices=["legacy", "explicit-v3"], default="explicit-v3")
    p.add_argument("--prompt-json-encoding", choices=["unicode", "ascii"], default="unicode",
                   help="Use actual Unicode symbols; ascii reproduces older escaped prompts")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if args.resume:
        p.error("Optimizer resumption with complete audit history is not implemented; use --adapter and a new output directory")
    if min(args.horizon, args.steps, args.decision_max_new_tokens, args.contact_max_new_tokens) < 1:
        p.error("Budgets and steps must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "experiment.json").exists():
        raise ValueError("Refusing to append a new experiment to existing rollout evidence")
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment must run on its authorized AWS CUDA instance")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    set_seed(20261030)
    model_spec = json.loads((Path(__file__).resolve().parent / "model.json").read_text())
    model_id, revision = model_spec["model_id"], model_spec["revision"]
    assert model_id == "Qwen/Qwen3-4B"
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    if args.max_sequence_tokens > model.config.max_position_embeddings:
        p.error("Requested context exceeds the model's native context")
    if args.adapter:
        model = PeftModel.from_pretrained(model, str(args.adapter), is_trainable=True)
        peft = None
    else:
        peft = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    rollout = Rollouts(args, tokenizer)
    config = GRPOConfig(output_dir=str(args.output), learning_rate=1e-5, lr_scheduler_type="constant", warmup_steps=0,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.group_size,
        num_generations=args.group_size, max_steps=args.steps, num_iterations=1,
        max_completion_length=args.max_sequence_tokens, beta=0.0, temperature=1.0, top_p=1.0, top_k=0,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        use_vllm=False, loss_type="grpo", scale_rewards="group", mask_truncated_completions=False,
        shuffle_dataset=False, remove_unused_columns=False, report_to="none", logging_steps=1,
        save_strategy="steps", save_steps=1, save_total_limit=2, seed=20261030, data_seed=20261030,
        chat_template_kwargs={"enable_thinking":args.thinking}, optim="adamw_torch", max_grad_norm=1.0)
    evidence = GradientEvidence(args.output, rollout)
    trainer = GRPOTrainer(model=model, args=config, reward_funcs=environment_reward,
        train_dataset=Dataset.from_list(rollout.rows), processing_class=tokenizer,
        peft_config=peft, rollout_func=rollout, callbacks=[evidence])
    save(args.output / "experiment.json", {"args": {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        "model": model_id, "requested_revision": revision, "model_commit": getattr(model.config, "_commit_hash", None),
        "packages": {k:importlib.metadata.version(k) for k in ["torch","trl","transformers","peft","accelerate","datasets"]},
        "device": torch.cuda.get_device_name(), "GPU_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "reward": "Best exact pActivity gain; contact mode adds fixed-baseline minus final Brier. Invalid action/vector penalty -1 is logged separately.",
        "masking": "Only generated assistant tokens carry loss. Environment feedback and new assistant prefixes have env_mask=0.",
        "condition": f"Qwen3-4B, LoRA r8 all-linear, thinking={args.thinking}, allow_stop={args.allow_stop}, free JSON sampling, full-vocabulary temperature 1.0; no network or file tools exposed to the policy.",
        "protocol": "explicit-v3" if args.prompt_version == "explicit-v3" else "reasoning-stop-v2", "source_sha256": {f:hashlib.sha256((Path(__file__).parent / f).read_bytes()).hexdigest() for f in ["train.py", "environment.py", "prompts/explicit-v3.txt"]}})
    started = time.time()
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    trainer.save_model(str(args.output / "adapter"))
    tokenizer.save_pretrained(args.output / "adapter")
    trainer.save_state()
    scores = [t["score"] for g in rollout.groups for t in g["trajectories"]]
    summary = {"mode": args.mode, "optimizer_steps": trainer.state.global_step, "rollout_groups": len(rollout.groups),
        "trajectories": len(scores), "assay_selections": sum(s["queries"] for s in scores),
        "invalid_trajectories": sum(s["invalid"] for s in scores), "valid_contact_vectors": sum(s["contact_valid"] is True for s in scores),
        "nonzero_gradient_steps": sum(e["gradient_norm_after_clip"] > 0 for e in evidence.records),
        "nonzero_parameter_update_steps": sum(e["parameter_delta_l2"] > 0 for e in evidence.records),
        "nonconstant_potency_groups": sum(g["potency_range"] > 0 for g in rollout.groups),
        "model_stops": sum(s.get("stopped_by_model", False) for s in scores),
        "generation_limit_hits": sum(o["hit_token_limit"] for g in rollout.groups for t in g["trajectories"] for o in t["outputs"]),
        "reasoning_responses": sum(bool(o.get("reasoning")) for g in rollout.groups for t in g["trajectories"] for o in t["outputs"]),
        "elapsed_seconds": time.time() - started, "peak_GPU_memory_bytes": torch.cuda.max_memory_allocated(),
        "qualification": "Plumbing and gradient test only; not a trained-performance or generalization claim."}
    save(args.output / "summary.json", summary)
    print(json.dumps({"event": "complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
