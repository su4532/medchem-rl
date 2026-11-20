"""Replay saved model trajectories and verify the evidence for this RL smoke run."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

from environment import Campaign, split_model_reply


def read(path):
    return json.loads(Path(path).read_text())


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10), (actual, expected)


def audit(directory, data):
    experiment = read(directory / "experiment.json")
    summary = read(directory / "summary.json")
    groups = read(directory / "groups.json")
    gradients = read(directory / "gradient-evidence.json")
    rows = [json.loads(line) for line in (directory / "rollouts.jsonl").read_text().splitlines()]
    contact_mode = summary["mode"] == "contacts"
    args = experiment["args"]
    assert experiment["model"] == "Qwen/Qwen3-4B"
    assert experiment["requested_revision"] == read(Path(__file__).parent / "model.json")["revision"]
    assert len(groups) == len(gradients) == summary["optimizer_steps"] == args["steps"]
    assert len(rows) == sum(len(g["trajectories"]) for g in groups) == summary["trajectories"]
    by_key = {(r["group"], r["sample"]): r for r in rows}
    tokens = {(r["group"], r["sample"]):r for r in
              (json.loads(line) for line in (directory / "tokens.jsonl").read_text().splitlines())} if (directory / "tokens.jsonl").exists() else None
    assert len(by_key) == len(rows)
    aggregate = {}
    for group, grad in zip(groups, gradients):
        assert group["optimizer_step_before"] + 1 == grad["step"]
        assert group["environment"] == grad["environment"]
        assert len(group["trajectories"]) == args["group_size"]
        rewards, potency, contact_gains = [], [], []
        for t in group["trajectories"]:
            row = by_key[(group["group"], t["sample"])]
            assert all(row[k] == v for k, v in t.items())
            env = Campaign(data, group["environment"], group["seed"], args["horizon"], contact_mode,
                           thinking=args.get("thinking", False), allow_stop=args.get("allow_stop", False))
            for output in t["outputs"]:
                if "final_answer" in output and not output.get("parse_error"):
                    reasoning, answer = split_model_reply(output["text"], args["thinking"])
                    assert answer == output["final_answer"] and reasoning == output["reasoning"]
                    assert output["ended_with_eos"] and not output["hit_token_limit"]
            for i, transition in enumerate(t["transitions"]):
                assert transition["before"] == env.observation()
                output = t["outputs"][i]
                if "final_answer" in output:
                    reasoning, answer = split_model_reply(output["text"], args["thinking"])
                    assert answer == output["final_answer"] and reasoning == output["reasoning"]
                else:
                    answer = output["text"]
                assert transition["completion"] == answer
                env.act(transition["completion"])
                assert env.transitions[-1] == transition
            assert env.controller.state() == t["state"]
            last_output = t["outputs"][-1]
            if last_output.get("parse_error"):
                env.invalid = True
                env.generation_failure = "output_token_limit" if not last_output["ended_with_eos"] else "invalid_reasoning_format"
            if "adapter_state" in t:
                assert env.adapter_state() == t["adapter_state"]
            contact_text = last_output.get("final_answer", last_output["text"]) if contact_mode else None
            expected = env.score(contact_text)
            assert expected == t["score"], (expected, t["score"])
            assert t["model_tokens"] == sum(o["tokens"] for o in t["outputs"])
            assert t["sequence_tokens"] == t["prompt_tokens"] + t["model_tokens"] + t["environment_tokens"]
            assert 0 < t["sequence_tokens"] <= args["max_sequence_tokens"]
            if tokens is not None:
                trace = tokens[group["group"], t["sample"]]
                assert len(trace["prompt_ids"]) == t["prompt_tokens"]
                assert len(trace["completion_ids"]) == len(trace["env_mask"])
                assert sum(trace["env_mask"]) == t["model_tokens"]
                offset, output_index = 0, 0
                for span in t["token_spans"]:
                    assert span["start"] == offset
                    model_span = span["kind"] == "assistant"
                    assert trace["env_mask"][offset:offset+span["length"]] == [int(model_span)]*span["length"]
                    if model_span:
                        output = t["outputs"][output_index]
                        assert output["input_tokens"] == t["prompt_tokens"] + offset
                        assert output["tokens"] == span["length"] <= output["max_new_tokens"]
                        assert output["input_tokens"] + output["max_new_tokens"] <= args["max_sequence_tokens"]
                        output_index += 1
                    offset += span["length"]
                assert offset == len(trace["completion_ids"]) and output_index == len(t["outputs"])
            rewards.append(expected["reward"])
            potency.append(expected["potency_gain"])
            contact_gains.append(expected["contact_gain"])
            env_record = aggregate.setdefault(group["environment"], {"trajectories": 0, "assays": 0,
                "invalid": 0, "rewards": [], "potency_gains": [], "contact_gains": [], "brier_scores": [],
                "gradient_norms": [], "parameter_delta_l2": [], "variable_potency_updates": 0})
            env_record["trajectories"] += 1
            env_record["assays"] += expected["queries"]
            env_record["invalid"] += int(expected["invalid"] or expected["contact_valid"] is False)
            env_record["rewards"].append(expected["reward"])
            env_record["potency_gains"].append(expected["potency_gain"])
            if contact_mode:
                env_record["contact_gains"].append(expected["contact_gain"])
                if expected["final_brier"] is not None:
                    env_record["brier_scores"].append(expected["final_brier"])
        close(max(rewards)-min(rewards), group["reward_range"])
        close(max(potency)-min(potency), group["potency_range"])
        close(grad["reward_range"], group["reward_range"])
        close(grad["potency_range"], group["potency_range"])
        assert grad["gradient_finite"] and math.isfinite(grad["gradient_norm_after_clip"])
        assert math.isfinite(grad["parameter_delta_l2"]) and grad["parameters_with_grad"] > 0
        env_record["gradient_norms"].append(grad["gradient_norm_after_clip"])
        env_record["parameter_delta_l2"].append(grad["parameter_delta_l2"])
        if group["potency_range"] > 0 and grad["gradient_norm_after_clip"] > 0 and grad["parameter_delta_l2"] > 0:
            env_record["variable_potency_updates"] += 1
    assert summary["assay_selections"] == sum(e["assays"] for e in aggregate.values())
    assert summary["nonzero_gradient_steps"] == sum(g["gradient_norm_after_clip"] > 0 for g in gradients)
    assert summary["nonzero_parameter_update_steps"] == sum(g["parameter_delta_l2"] > 0 for g in gradients)
    adapter = directory / "adapter/adapter_model.safetensors"
    assert adapter.is_file() and adapter.stat().st_size > 1000
    trainer_state = read(directory / "trainer_state.json")
    assert trainer_state["global_step"] == summary["optimizer_steps"]
    # A parameter change alone can be optimizer momentum; require a nonzero current gradient too.
    evidence = {"replay_passed": True, "run": str(directory), "summary": summary,
        "environments": aggregate, "adapter_bytes": adapter.stat().st_size,
        "adapter_sha256": hashlib.sha256(adapter.read_bytes()).hexdigest(),
        "loss_mask_and_input_lengths_verified": tokens is not None,
        "source_qualification": read(data / "manifest.json")["qualification"]}
    if contact_mode:
        evidence["contact_reward_varies"] = any(
            len({t["score"]["contact_gain"] for t in g["trajectories"]}) > 1 for g in groups)
        evidence["equal_potency_pairs_with_different_contact_reward"] = sum(
            a["score"]["potency_gain"] == b["score"]["potency_gain"]
            and a["score"]["format_penalty"] == b["score"]["format_penalty"]
            and a["score"]["contact_gain"] != b["score"]["contact_gain"]
            for g in groups for a,b in itertools.combinations(g["trajectories"], 2))
        evidence["contact_update_verified"] = evidence["contact_reward_varies"] and any(
            g["gradient_norm_after_clip"] > 0 and g["parameter_delta_l2"] > 0 for g in gradients)
        evidence["contact_only_advantage_update_steps"] = [
            grad["step"] for group,grad in zip(groups, gradients)
            if group["potency_range"] == 0
            and len({t["score"]["format_penalty"] for t in group["trajectories"]}) == 1
            and len({t["score"]["contact_gain"] for t in group["trajectories"]}) > 1
            and grad["gradient_norm_after_clip"] > 0 and grad["parameter_delta_l2"] > 0]
    else:
        evidence["all_three_environments_present"] = set(aggregate) == {"pim1", "cdk9", "p2x3"}
        evidence["assay_reward_gradient_verified"] = any(e["variable_potency_updates"] > 0 for e in aggregate.values())
        evidence["each_environment_assay_reward_gradient_verified"] = all(e["variable_potency_updates"] > 0 for e in aggregate.values())
    return evidence


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {"runs": [audit(directory, args.data) for directory in args.runs]}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"replay_passed": True, "runs": len(result["runs"])}))
