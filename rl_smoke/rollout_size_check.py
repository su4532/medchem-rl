"""Frozen Qwen3-32B / Qwen3-4B comparison on the same CDK9 campaign."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from train import Rollouts, save

MODELS = {
    "qwen32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    "qwen4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA allocation required")
    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing experiment")
    args.output.mkdir(parents=True)
    source = Path(__file__).parent
    model_id, revision = MODELS[args.model]
    cfg = SimpleNamespace(output=args.output, data=source / "data", mode="traversal",
        environments=["cdk9"], seeds=[1], horizon=3, group_size=4, thinking=True,
        allow_stop=True, prompt_version="explicit-v3", prompt_json_encoding="unicode",
        decision_max_new_tokens=4096, contact_max_new_tokens=4096,
        max_sequence_tokens=32768, policy_checkpoint="original_published_weights")
    experiment = {"run_kind":"frozen_model_size_comparison", "protocol":"explicit-v3",
        "model":model_id, "requested_revision":revision, "optimizer_updates":0,
        "adapter":None, "quantization":None, "dtype":"bfloat16",
        "args":{k:str(v) if isinstance(v,Path) else v for k,v in vars(cfg).items()},
        "sampling":{"seed":20261031, "temperature":1.0, "top_p":1.0, "top_k":0,
            "note":"Same sampling configuration and starting seed; different models do not imply paired random draws."},
        "source_hashes":{f:hashlib.sha256((source/f).read_bytes()).hexdigest()
            for f in ("rollout_size_check.py","train.py","environment.py","prompts/explicit-v3.txt")}}
    save(args.output / "experiment.json", experiment)
    torch.set_num_threads(4)
    set_seed(20261031)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.save_pretrained(args.output / "tokenizer")
    print(json.dumps({"event":"loading_model", "model":model_id, "revision":revision}), flush=True)
    # Complete and verify the pinned snapshot before allocating model memory.
    # The Hub's complete-snapshot check also requires README/LICENSE files.
    snapshot = Path(snapshot_download(model_id, revision=revision))
    assert snapshot.name == revision
    # Stream shards directly to the GPU; a full CPU copy would nearly exhaust 64 GiB host RAM.
    model = AutoModelForCausalLM.from_pretrained(str(snapshot), local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"":"cuda:0"})
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert cfg.max_sequence_tokens <= model.config.max_position_embeddings
    versions = {n:p._version for n,p in model.named_parameters()}
    # Recent Transformers does not retain _commit_hash on every model config.
    experiment.update(resolved_revision=snapshot.name, snapshot_path=str(snapshot),
        config_commit_hash=getattr(model.config, "_commit_hash", None),
        parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=0,
        gpu=torch.cuda.get_device_name(), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    assert experiment["resolved_revision"] == revision
    save(args.output / "experiment.json", experiment)
    print(json.dumps({"event":"model_ready", "model":model_id,
        "allocated_bytes":torch.cuda.memory_allocated()}), flush=True)
    rollouts = Rollouts(cfg, tokenizer)
    trainer = SimpleNamespace(model_wrapped=model, state=SimpleNamespace(global_step=0),
        accelerator=SimpleNamespace(unwrap_model=lambda m:m, device=torch.device("cuda")))
    started = time.time()
    rollouts([rollouts.rows[0]["prompt"]] * cfg.group_size, trainer)
    assert versions == {n:p._version for n,p in model.named_parameters()}
    assert all(p.grad is None for p in model.parameters())
    experiment.update(parameter_versions_unchanged=True, gradients_absent=True,
        peak_allocated_bytes=torch.cuda.max_memory_allocated())
    save(args.output / "experiment.json", experiment)
    rows = rollouts.groups[0]["trajectories"]
    save(args.output / "summary.json", {"model":model_id, "mode":"traversal",
        "run_kind":experiment["run_kind"], "optimizer_steps":0, "trajectories":len(rows),
        "assay_selections":sum(r["score"]["queries"] for r in rows),
        "model_stops":sum(r["score"]["stopped_by_model"] for r in rows),
        "invalid":sum(r["score"]["invalid"] for r in rows),
        "output_limit_hits":sum(o["hit_token_limit"] for r in rows for o in r["outputs"]),
        "elapsed_seconds":time.time()-started})
    print(json.dumps({"event":"complete", "model":model_id, "trajectories":len(rows)}), flush=True)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
