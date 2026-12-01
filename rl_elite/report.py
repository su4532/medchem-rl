"""Independent score/replay audit and baseline/final in-sample report."""
import argparse
import json
import math
from collections import deque
from pathlib import Path

from environment import Episode, InvalidAction, parse, save

HERE=Path(__file__).resolve().parent


def wilson(hits,n):
    if not n: return None
    z=1.959963984540054; p=hits/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-half,mid+half]


def audit(folder,row,data):
    r=json.loads((folder/"result.json").read_text()); ep=Episode(row,data)
    rejected=0; feedback=[]
    for p in sorted(folder.glob("turn-*.json")):
        turn=json.loads(p.read_text()); observation=ep.observation(feedback)
        observation["response_token_limit"]=turn["observation"]["response_token_limit"]
        assert turn["observation"]==observation, str(p)
        assert len(turn["output_ids"])==len(turn["sampling_logps"])
        assert turn["messages"][1]["content"] == json.dumps(observation,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
        if not turn["ended_with_eos"]: ep.ending="output_limit"
        else:
            try:
                a=parse(turn["text"]); ep.step(a)
                assert turn["action"]==a
                rejected=0; feedback=[]
            except InvalidAction as e:
                rejected+=1; feedback.append(dict(error=str(e),remaining_corrections=3-rejected))
                assert turn["error"]==str(e)
                if rejected==3: ep.ending="protocol_failure"
    assert all(r[k]==v for k,v in ep.score().items())
    # Separate raw-label and raw-edge check, independent of Episode.score/shell.
    nodes={n["id"]:n for n in data["nodes"]}; measured=r["measured_node_ids"]
    exact={n:x["measurement"].get("p_activity") for n,x in nodes.items()}
    best=max(x for x in exact.values() if x is not None)
    elite={n for n,x in exact.items() if x is not None and x>=best-math.log10(3)-1e-10}
    assert r["reward"]==int(bool(elite.intersection(measured)))
    assert len(measured)==len(set(measured))<=len(nodes)//20
    adj={n:set() for n in nodes}
    for e in data["edges"]: adj[e["source"]].add(e["target"]); adj[e["target"]].add(e["source"])
    previous={row["start_id"]}; branch=None
    for action in ep.history:
        if action["action"]=="branch":
            branch=action; assert ep.to_node[branch["branch_compound_id"]] in previous
        elif action["action"]=="assay":
            source=ep.to_node[branch["branch_compound_id"]]; target=ep.to_node[action["compound_id"]]
            dist={source:0}; q=deque([source])
            while q:
                n=q.popleft()
                for b in adj[n]:
                    if b not in dist: dist[b]=dist[n]+1; q.append(b)
            assert dist[target]==branch["exact_jumps"] and target not in previous
            previous.add(target)
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);args=p.parse_args()
    panel=json.loads((HERE/"panel/manifest.json").read_text()); rows=panel["environments"]
    exp=json.loads((args.output/"experiment.json").read_text()); repeats=exp["args"]["eval_repeats"]
    random={r["environment_id"]:r for r in json.loads((HERE/"panel/random-baseline.json").read_text())["per_target"]}
    table=[]; audited=0
    for row in rows:
        data=json.loads((HERE/"panel"/row["file"]).read_text()); cells={}
        for phase in ["baseline","final"]:
            results=[audit(path.parent,row,data) for path in sorted((args.output/phase/row["environment_id"]).glob("sample-*/result.json"))]
            audited+=len(results); n=len(results); hits=sum(x["reward"] for x in results)
            cells[phase]=dict(completed=n,expected=repeats,hits=hits,pass_rate=hits/n if n==repeats else None,
                wilson95=wilson(hits,n) if n==repeats else None,
                protocol_failures=sum(x["termination"] in ["output_limit","protocol_failure"] for x in results))
        a,b=cells["baseline"]["pass_rate"],cells["final"]["pass_rate"]
        table.append(dict(target=row["target"],nodes=row["nodes"],budget=row["total_budget"],
            random_pass_rate=random[row["environment_id"]]["pass_rate"],**cells,
            delta=None if a is None or b is None else b-a))
    for path in sorted((args.output/"train").glob("group-*/sample-*/result.json")):
        r=json.loads(path.read_text());row=next(x for x in rows if x["environment_id"]==r["environment_id"])
        audit(path.parent,row,json.loads((HERE/"panel"/row["file"]).read_text()));audited+=1
    groups=[json.loads(p.read_text()) for p in sorted((args.output/"train").glob("group-*/metrics.json"))]
    complete=all(x["delta"] is not None for x in table) and (args.output/"complete.json").exists()
    out=dict(status="complete" if complete else "incomplete",interpretation="Same five training environments and starts; in-sample learning check, not held-out generalization.",
        audited_episodes=audited,groups=len(groups),optimizer_updates=sum(x["optimizer_step"] for x in groups),
        zero_advantage_groups=sum(not x["mixed"] for x in groups),per_target=table)
    if complete:
        out.update(starting_pass_rate=sum(x["baseline"]["pass_rate"] for x in table)/5,
                   final_pass_rate=sum(x["final"]["pass_rate"] for x in table)/5,
                   delta=sum(x["delta"] for x in table)/5)
    save(args.output/"report.json",out)
    lines=["FIVE-TARGET 8B ELITE-RECOVERY RL", "",out["interpretation"],
        "Gap >3x above P95; success = any exact measured compound within 3x of the optimum.",
        "Budget=floor(0.05*N), including the supplied starting measurement. Binary reward only.",
        "", "Target | N | Budget | Random | Starting | Final | Change"]
    for r in table:
        def cell(c): return f"{c['hits']}/{c['completed']}" if c["pass_rate"] is not None else f"pending ({c['completed']}/{c['expected']})"
        change="pending" if r["delta"] is None else f"{100*r['delta']:+.1f} pp"
        lines.append(f"{r['target']} | {r['nodes']} | {r['budget']} | {r['random_pass_rate']:.1%} | {cell(r['baseline'])} | {cell(r['final'])} | {change}")
    lines.extend(["",f"Status: {out['status']}; audited {audited} episodes; {out['optimizer_updates']} optimizer updates; {out['zero_advantage_groups']} zero-advantage groups.",
        "Per-target Wilson 95% intervals are in report.json; targets are not independent rollout replicates."])
    (args.output/"REPORT.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps(out,indent=2))


if __name__=="__main__": main()
