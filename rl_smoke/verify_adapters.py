"""Compare actual saved adapter tensors, independently of Trainer callbacks."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def inspect(path):
    tensors = load_file(str(path), device="cpu")
    assert tensors and all(torch.isfinite(t).all().item() for t in tensors.values())
    return tensors, {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "bytes": path.stat().st_size, "tensor_count": len(tensors),
        "parameters": sum(t.numel() for t in tensors.values()), "finite": True,
        "nonzero_lora_B_parameters": sum(int(torch.count_nonzero(t)) for k,t in tensors.items() if ".lora_B." in k)}


def difference(before, after):
    assert before.keys() == after.keys()
    deltas = [(after[k].float() - before[k].float()) for k in before]
    norm = sum(float(d.double().square().sum()) for d in deltas) ** .5
    count = sum(int(torch.count_nonzero(d)) for d in deltas)
    assert norm > 0 and count > 0, "Saved adapter weights did not change"
    return {"l2_difference": norm, "changed_parameters": count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("initial", type=Path)
    parser.add_argument("traversal", type=Path)
    parser.add_argument("contacts", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    initial, i = inspect(args.initial)
    traversal, t = inspect(args.traversal)
    contacts, c = inspect(args.contacts)
    assert i["nonzero_lora_B_parameters"] == 0, "Reference checkpoint is not the zero-update adapter"
    result = {"passed": True, "initial": i, "traversal": t, "contacts": c,
        "initial_to_traversal": difference(initial, traversal),
        "traversal_to_contacts": difference(traversal, contacts)}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
