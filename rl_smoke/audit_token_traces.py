"""Verify exact prompt/feedback tokens and response masks in reasoning rollouts."""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from environment import Campaign, split_model_reply


def audit(directory, data, tokenizer_directory=None):
    saved_tokenizer = directory / ("tokenizer" if (directory / "tokenizer").exists() else "adapter")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_directory or saved_tokenizer, local_files_only=True)
    args = json.loads((directory / "experiment.json").read_text())["args"]
    traces = {(r["group"], r["sample"]): r for r in map(json.loads,
        (directory / "tokens.jsonl").read_text().splitlines())}
    records = []
    for row in map(json.loads, (directory / "rollouts.jsonl").read_text().splitlines()):
        env = Campaign(data, row["environment"], row["seed"], args["horizon"],
                       args["mode"] == "contacts", allow_stop=args["allow_stop"], thinking=args["thinking"],
                       prompt_version=args.get("prompt_version", "legacy"),
                       prompt_json_encoding=args.get("prompt_json_encoding", "ascii"))
        trace = traces[row["group"], row["sample"]]
        def prefix(text, initial=False):
            return tokenizer.apply_chat_template(env.initial_messages(text) if initial else [{"role":"user", "content":text}],
                tokenize=True, add_generation_prompt=True, enable_thinking=args["thinking"], return_dict=False)
        assert prefix(env.initial_prompt(), initial=True) == trace["prompt_ids"]
        full = list(trace["prompt_ids"])
        spans = iter(row["token_spans"])
        for i, output in enumerate(row["outputs"]):
            if i:
                span = next(spans)
                assert span["kind"] == "environment"
                text = env.terminal_prompt() if output["stage"] == "contacts" else env.observation_prompt()
                expected = tokenizer.encode("\n", add_special_tokens=False) + prefix(text)
                actual = trace["completion_ids"][span["start"]:span["start"]+span["length"]]
                assert expected == actual
                assert trace["env_mask"][span["start"]:span["start"]+span["length"]] == [0]*len(actual)
                full.extend(actual)
            span = next(spans)
            assert span["kind"] == "assistant" and span["stage"] == output["stage"]
            actual = trace["completion_ids"][span["start"]:span["start"]+span["length"]]
            assert tokenizer.decode(actual, skip_special_tokens=True) == output["text"]
            assert output["input_tokens"] == len(full)
            assert trace["env_mask"][span["start"]:span["start"]+span["length"]] == [1]*len(actual)
            if not output["parse_error"]:
                reasoning, answer = split_model_reply(output["text"], args["thinking"])
                assert reasoning == output["reasoning"] and answer == output["final_answer"]
                assert actual.index(tokenizer.convert_tokens_to_ids("</think>")) == output["reasoning_tokens"]
            records.append({"group":row["group"], "sample":row["sample"], "response":i,
                "input_tokens":len(full), "output_tokens":len(actual),
                "input_ids_sha256":hashlib.sha256(json.dumps(full,separators=(",", ":")).encode()).hexdigest()})
            full.extend(actual)
            if output["stage"] == "decision" and output["final_answer"] is not None:
                env.act(output["final_answer"])
        assert next(spans, None) is None
        assert full == trace["prompt_ids"] + trace["completion_ids"]
    return {"run":str(directory), "passed":True, "responses":len(records),
            "exact_initial_prompts_verified":True, "exact_feedback_tokens_verified":True,
            "reasoning_and_action_loss_masks_verified":True, "records":records}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--data", type=Path, default=Path(__file__).parent / "data")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer-directory", type=Path)
    args = p.parse_args()
    results = [audit(d,args.data,args.tokenizer_directory) for d in args.runs]
    args.output.write_text(json.dumps({"runs":results},indent=2)+'\n')
    print(json.dumps({"passed":True, "responses":sum(r["responses"] for r in results)}))
