"""Replay frozen model-size comparison results without changing historical evidence."""
import argparse
import json
from pathlib import Path
from environment import Campaign, split_model_reply


def audit(directory, data):
    experiment = json.loads((directory/"experiment.json").read_text())
    summary = json.loads((directory/"summary.json").read_text())
    args = experiment["args"]
    assert experiment["run_kind"] == "frozen_model_size_comparison"
    assert experiment["optimizer_updates"] == summary["optimizer_steps"] == 0
    assert experiment["adapter"] is None and experiment["quantization"] is None
    assert experiment["parameter_versions_unchanged"] and experiment["gradients_absent"]
    assert experiment["trainable_parameters"] == 0
    assert experiment["requested_revision"] == experiment["resolved_revision"]
    assert args["prompt_json_encoding"] == "unicode"
    rows = list(map(json.loads,(directory/"rollouts.jsonl").read_text().splitlines()))
    assert len(rows) == summary["trajectories"] == 4
    for row in rows:
        env = Campaign(data,row["environment"],row["seed"],args["horizon"],
            allow_stop=args["allow_stop"],thinking=args["thinking"],
            prompt_version=args["prompt_version"],prompt_json_encoding=args["prompt_json_encoding"])
        for output in row["outputs"]:
            if output["parse_error"]:
                env.invalid = True
                env.generation_failure = "output_token_limit" if not output["ended_with_eos"] else "invalid_reasoning_format"
                continue
            reasoning, answer = split_model_reply(output["text"],True)
            assert (reasoning,answer) == (output["reasoning"],output["final_answer"])
            index = len(env.transitions)
            assert row["transitions"][index]["before"] == env.observation()
            env.act(answer)
            assert row["transitions"][index] == env.transitions[-1]
        assert env.score() == row["score"]
        assert env.controller.state() == row["state"]
        assert env.adapter_state() == row["adapter_state"]
        assert row["sequence_tokens"] == row["prompt_tokens"]+row["model_tokens"]+row["environment_tokens"]
        assert row["sequence_tokens"] <= args["max_sequence_tokens"]
    assert sum(r["score"]["queries"] for r in rows) == summary["assay_selections"]
    return {"model":experiment["model"],"passed":True,"trajectories":len(rows),"optimizer_updates":0}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs",type=Path,nargs="+")
    p.add_argument("--data",type=Path,default=Path(__file__).parent/"data")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    result = {"runs":[audit(d,args.data) for d in args.runs]}
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
