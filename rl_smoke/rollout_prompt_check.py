"""Inference-only prompt comparison at the policies used by thinking-stop-v2."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from train import Rollouts, save


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync(output):
    prefix = os.environ.get("RUN_S3_PREFIX")
    if prefix:
        subprocess.run(["aws", "s3", "sync", str(output), prefix + "/results/check/" + output.name + "/",
                        "--only-show-errors"], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policies", type=Path, required=True)
    p.add_argument("--prompt-json-encoding", choices=["unicode", "ascii"], default="unicode")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run on the authorized AWS CUDA instance")
    if args.output.exists():
        raise ValueError("Refusing to overwrite or append an experiment")
    args.output.mkdir(parents=True)
    source = Path(__file__).parent
    spec = json.loads((source / "model.json").read_text())
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    policy_map = {"pim1": None, "cdk9": "checkpoint-1", "p2x3": "checkpoint-2", "contacts": "adapter"}
    for mode, names in (("traversal", ["pim1", "cdk9", "p2x3"]), ("contacts", ["pim1"])):
        output = args.output / mode
        output.mkdir()
        cfg = SimpleNamespace(output=output, data=source / "data", mode=mode, environments=names,
            seeds=[1], horizon=3, group_size=4, thinking=True, allow_stop=True, prompt_version="explicit-v3",
            prompt_json_encoding=args.prompt_json_encoding,
            decision_max_new_tokens=4096, contact_max_new_tokens=4096, max_sequence_tokens=32768)
        rollouts = Rollouts(cfg, tokenizer)
        tokenizer.save_pretrained(output / "tokenizer")
        experiment = {"run_kind":"frozen_policy_prompt_comparison", "protocol":"explicit-v3",
            "model":spec["model_id"], "requested_revision":spec["revision"],
            "args":{k:str(v) if isinstance(v, Path) else v for k,v in vars(cfg).items()},
            "baseline":"thinking-stop-v2", "optimizer_updates":0,
            "sampling":{"temperature":1.0,"top_p":1.0,"top_k":0,
                        "note":"Independent seeded sampling streams; not paired baseline random draws."},
            "source_hashes":{f:sha(source/f) for f in ("environment.py", "train.py", "rollout_prompt_check.py", "prompts/explicit-v3.txt")},
            "policies":[]}
        save(output / "experiment.json", experiment)
        started = time.time()
        for i, (name, row) in enumerate(zip(names, rollouts.rows)):
            policy = policy_map["contacts" if mode == "contacts" else name]
            sample_seed = 20261030 + (3 if mode == "contacts" else i)
            set_seed(sample_seed)
            model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"],
                        dtype=torch.bfloat16, attn_implementation="sdpa")
            model.config.use_cache = False
            if policy is None:
                model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                                        target_modules="all-linear", task_type="CAUSAL_LM"))
                assert all(torch.count_nonzero(v) == 0 for n,v in model.named_parameters() if "lora_B" in n)
                info = {"name":"base_with_zero_B_LoRA", "baseline_group":"traversal/pim1", "adapter_hashes":{}}
            else:
                folder = args.policies / policy
                model = PeftModel.from_pretrained(model, str(folder), is_trainable=False)
                info = {"name":policy, "baseline_group":f"{mode}/{name}",
                        "adapter_hashes":{f:sha(folder/f) for f in ("adapter_config.json", "adapter_model.safetensors")}}
            model.to("cuda").eval()
            for param in model.parameters():
                param.requires_grad_(False)
            before = {n:v._version for n,v in model.named_parameters()}
            info.update(sample_seed=sample_seed, trainable_parameters=sum(v.numel() for v in model.parameters() if v.requires_grad))
            assert info["trainable_parameters"] == 0
            cfg.policy_checkpoint = info["name"]
            experiment["policies"].append(info)
            save(output / "experiment.json", experiment)
            trainer = SimpleNamespace(model_wrapped=model, state=SimpleNamespace(global_step=0),
                accelerator=SimpleNamespace(unwrap_model=lambda m:m, device=torch.device("cuda")))
            print(json.dumps({"event":"group_start", "mode":mode, "environment":name, **info}), flush=True)
            rollouts([row["prompt"]] * cfg.group_size, trainer)
            assert before == {n:v._version for n,v in model.named_parameters()}
            assert all(v.grad is None for v in model.parameters())
            info.update(parameter_versions_unchanged=True, gradients_absent=True,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated())
            save(output / "experiment.json", experiment)
            sync(output)
            del trainer, model
            gc.collect()
            torch.cuda.empty_cache()
        rows = [t for g in rollouts.groups for t in g["trajectories"]]
        save(output / "summary.json", {"mode":mode, "run_kind":"frozen_policy_prompt_comparison",
            "optimizer_steps":0, "trajectories":len(rows), "assay_selections":sum(r["score"]["queries"] for r in rows),
            "model_stops":sum(r["score"]["stopped_by_model"] for r in rows),
            "invalid":sum(r["score"]["invalid"] or r["score"]["contact_valid"] is False for r in rows),
            "output_limit_hits":sum(o["hit_token_limit"] for r in rows for o in r["outputs"]),
            "elapsed_seconds":time.time()-started})
        sync(output)
    print(json.dumps({"event":"complete", "optimizer_updates":0, "trajectories":16}), flush=True)


if __name__ == "__main__":
    main()
