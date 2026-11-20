"""Replay and validate inference-only prompt comparison without claiming RL updates."""
import argparse
import json
from pathlib import Path
from environment import Campaign, split_model_reply


def audit(directory, data):
    experiment = json.loads((directory / "experiment.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    args = experiment["args"]
    rows = [json.loads(s) for s in (directory / "rollouts.jsonl").read_text().splitlines()]
    assert experiment["run_kind"] == "frozen_policy_prompt_comparison"
    assert summary["optimizer_steps"] == experiment["optimizer_updates"] == 0
    assert args["prompt_version"] == "explicit-v3"
    assert len(rows) == summary["trajectories"] == (4 if args["mode"] == "contacts" else 12)
    for policy in experiment["policies"]:
        assert policy["trainable_parameters"] == 0
        assert policy["parameter_versions_unchanged"] and policy["gradients_absent"]
    for row in rows:
        env = Campaign(data, row["environment"], row["seed"], args["horizon"], args["mode"] == "contacts",
            allow_stop=True, thinking=True, prompt_version="explicit-v3")
        for output in row["outputs"]:
            if output["parse_error"]:
                env.invalid = True
                env.generation_failure = "output_token_limit" if not output["ended_with_eos"] else "invalid_reasoning_format"
                continue
            reasoning, answer = split_model_reply(output["text"], True)
            assert (reasoning, answer) == (output["reasoning"], output["final_answer"])
            if output["stage"] == "decision":
                index = len(env.transitions)
                assert row["transitions"][index]["before"] == env.observation()
                env.act(answer)
                assert row["transitions"][index] == env.transitions[-1]
        last = row["outputs"][-1]
        expected = env.score(last["final_answer"] if last["stage"] == "contacts" else None)
        assert expected == row["score"], (expected, row["score"])
        assert env.controller.state() == row["state"]
        assert env.adapter_state() == row["adapter_state"]
        assert row["model_tokens"] == sum(o["tokens"] for o in row["outputs"])
        assert row["sequence_tokens"] == row["prompt_tokens"] + row["model_tokens"] + row["environment_tokens"]
        assert row["sequence_tokens"] <= args["max_sequence_tokens"]
    assert sum(r["score"]["queries"] for r in rows) == summary["assay_selections"]
    return {"run":str(directory), "passed":True, "trajectories":len(rows), "optimizer_updates":0,
            "unchanged_policies_verified":True, "scores_and_observations_replayed":True}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = [audit(folder,args.data) for folder in args.runs]
    args.output.write_text(json.dumps({"runs":results},indent=2)+'\n')
    print(json.dumps({"passed":True,"trajectories":sum(r["trajectories"] for r in results)}))
