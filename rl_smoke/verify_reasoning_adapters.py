"""Compare the independently saved adapters across the single contact update."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    paths = [args.results / name / "adapter/adapter_model.safetensors" for name in ["traversal", "contacts"]]
    before, after = [load_file(str(path),device="cpu") for path in paths]
    assert before.keys() == after.keys()
    total, changed, squared = 0, 0, 0.0
    for key in before:
        a,b=before[key],after[key]
        assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        delta=b.float()-a.float()
        total+=a.numel()
        changed+=int(torch.count_nonzero(delta))
        squared+=float(delta.square().sum())
    norm=math.sqrt(squared)
    evidence=json.loads((args.results / "contacts/gradient-evidence.json").read_text())
    assert len(evidence)==1
    assert math.isclose(norm,evidence[0]["parameter_delta_l2"],rel_tol=1e-6,abs_tol=1e-9)
    assert changed==evidence[0]["changed_parameters"]
    result={"passed":True,"all_saved_tensors_finite":True,"parameters":total,
        "changed_parameters":changed,"contact_update_delta_l2":norm,
        "matches_optimizer_callback":True,"sha256":{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (args.results / "adapter-comparison.json").write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == "__main__":
    main()
