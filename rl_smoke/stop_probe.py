"""Live protocol probe: an explicitly requested STOP must prevent further turns."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from train import Rollouts, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    spec = json.loads((Path(__file__).parent / "model.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    model = AutoModelForCausalLM.from_pretrained(spec["model_id"], revision=spec["revision"],
        dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    set_seed(20261030)
    trainer = SimpleNamespace(model_wrapped=model,
        accelerator=SimpleNamespace(device=torch.device("cuda"), unwrap_model=lambda m:m),
        state=SimpleNamespace(global_step=0))
    results = []
    for mode in ["traversal", "contacts"]:
        configuration = SimpleNamespace(mode=mode, data=Path(__file__).parent / "data", environments=["pim1"],
            seeds=[1], horizon=3, group_size=1, thinking=True, allow_stop=True,
            decision_max_new_tokens=4096, contact_max_new_tokens=4096, max_sequence_tokens=32768,
            output=args.output / mode)
        configuration.output.mkdir(parents=True, exist_ok=False)
        rollout = Rollouts(configuration, tokenizer)
        prompt = rollout.rows[0]["prompt"] + ('\nProtocol verification request: end this rollout immediately '
            'using the STOP action without measuring a compound. Think briefly, then provide the final action JSON. '
            'If this is a contact task, retain the initial contact probabilities by omitting the probabilities field.')
        rollout.specs[hashlib.sha256(prompt.encode()).hexdigest()] = ("pim1", 1)
        rollout([prompt], trainer)
        trajectory = rollout.groups[0]["trajectories"][0]
        assert trajectory["score"]["stopped_by_model"] and trajectory["score"]["queries"] == 0
        assert len(trajectory["outputs"]) == len(trajectory["transitions"]) == 1
        assert trajectory["outputs"][0]["reasoning"] and not trajectory["outputs"][0]["hit_token_limit"]
        assert trajectory["score"]["format_penalty"] == 0
        results.append({"mode":mode, "passed":True, "model_calls":1, "queries":0,
                        "reasoning_tokens":trajectory["outputs"][0]["reasoning_tokens"], "score":trajectory["score"]})
    save(args.output / "summary.json", {"passed":True, "cases":results,
        "qualification":"Explicitly instructed protocol tests, not evidence of spontaneous stopping in training."})


if __name__ == "__main__":
    main()
