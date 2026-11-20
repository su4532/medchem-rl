"""Decode historical model inputs for a read-only prompt/role display."""
import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent / "results/thinking-stop-v2"


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    root=p.parse_args().root
    review = json.loads((root / "reasoning-review.json").read_text())
    displays = {}
    response_count = 0
    for mode in dict.fromkeys(row["mode"] for row in review["rows"]):
        folder=root/mode
        args = json.loads((folder / "experiment.json").read_text())["args"]
        ensure_ascii = args.get("prompt_json_encoding", "ascii") == "ascii"
        tokenizer = Tokenizer.from_file(str(folder / ('tokenizer' if (folder/'tokenizer').exists() else 'adapter') / 'tokenizer.json'))
        traces = {(r["group"],r["sample"]):r for r in map(json.loads,
            (root / mode / "tokens.jsonl").read_text().splitlines())}
        im_start = tokenizer.token_to_id("<|im_start|>")
        im_end = tokenizer.token_to_id("<|im_end|>")
        newline = tokenizer.encode("\n",add_special_tokens=False).ids
        assert len(newline)==1

        def roles(ids):
            result=[]
            for i,token in enumerate(ids):
                if token==im_start:
                    end=ids.index(newline[0],i+1)
                    result.append(tokenizer.decode(ids[i+1:end],skip_special_tokens=False))
            return result

        def user_messages(ids):
            result=[]
            for i,token in enumerate(ids):
                if token != im_start:
                    continue
                role_end=ids.index(newline[0],i+1)
                role=tokenizer.decode(ids[i+1:role_end],skip_special_tokens=False)
                if role == 'user':
                    content_end=ids.index(im_end,role_end+1)
                    result.append(tokenizer.decode(ids[role_end+1:content_end],skip_special_tokens=False))
            return result

        for row in [r for r in review["rows"] if r["mode"]==mode]:
            trace=traces[row["group"],row["sample"]]
            initial=tokenizer.decode(trace["prompt_ids"],skip_special_tokens=False)
            messages=row.get('initial_messages',[{"role":"user","content":row['initial_prompt']}])
            system=row.get('system_prompt')
            expected=''.join('<|im_start|>'+m['role']+'\n'+m['content']+'<|im_end|>\n' for m in messages)+'<|im_start|>assistant\n'
            assert initial==expected
            observation=json.dumps(row.get('initial_observation') or row["transitions"][0]["before"],separators=(",", ":"),ensure_ascii=ensure_ascii)
            assert row["initial_prompt"].endswith(observation)
            instruction_text=row["initial_prompt"][:-len(observation)]
            decisions=[]
            for span,output in zip([s for s in row["token_spans"] if s["kind"]=="assistant"],row["outputs"]):
                ids=trace["prompt_ids"]+trace["completion_ids"][:span["start"]]
                assert len(ids)==output["input_tokens"]
                role_names=roles(ids)
                assert "developer" not in role_names and "tool" not in role_names
                assert role_names==(['system'] if system else [])+[v for _ in range(len(decisions)+1) for v in ("user","assistant")]
                serialized=tokenizer.decode(ids,skip_special_tokens=False)
                users=user_messages(ids)
                assert len(users)==len(decisions)+1
                assert users[0]==next(m['content'] for m in messages if m['role']=='user')
                decisions.append({"input_tokens":len(ids),"message_roles":role_names,
                    "input_ids_sha256":hashlib.sha256(json.dumps(ids,separators=(",", ":")).encode()).hexdigest(),
                    "user_prompt":users[-1],"user_messages":users,
                    "serialized_input":serialized})
                response_count+=1
            displays[row["key"]]={"system_message":system,"developer_message":None,
                "instruction_role":"system" if system else "user","instruction_text":system or instruction_text,
                "initial_messages":messages,
                "initial_serialized_input":initial,"decisions":decisions,
                "verification":"Decoded from saved prompt_ids and completion_ids using the run's saved tokenizer; matched against the saved/reconstructed initial prompt and recorded input lengths.",
                "history_policy":"Assay feedback is appended as a user turn. Prior assistant outputs, including their generated reasoning, remain in subsequent model inputs. Each input ends with an assistant generation prefix. " + ('The initial system instructions remain in every input. No developer or tool-role message is present.' if system else 'No system, developer, or tool-role message is present.')}
    result={"rows":displays,"verified_rollouts":len(displays),"verified_model_inputs":response_count,
            "system_message_count":sum(v['system_message'] is not None for v in displays.values()),"note":"Historical display only; saved model inputs and outputs were not changed."}
    destination=root / "prompt-display.json"
    temporary=destination.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
    temporary.replace(destination)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}))


if __name__=="__main__": main()
