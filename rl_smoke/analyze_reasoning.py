"""Build an operator-only review of saved reasoning, actions and GRPO rewards."""
import argparse
import json
import statistics
from pathlib import Path

from environment import Campaign

HERE = Path(__file__).resolve().parent
ROOT = HERE / "results/thinking-stop-v2"

NOTES = {
    ("traversal", "pim1", 1): "Claims the incumbent is already high and remaining edits are unlikely to improve it. Another valid assay cannot lower the best-so-far potency reward.",
    ("traversal", "pim1", 2): "Oscillates between assaying C/E/G and stopping. Confuses observed compounds with current menu entries, and treats uncertain improvement as a reason to stop.",
    ("traversal", "cdk9", 0): "Treats the new menu's B as the previously measured B and miscounts the two remaining assays as one. Says stopping is optimal despite unmeasured alternatives.",
    ("traversal", "p2x3", 0): "Reasoning ends by recommending F, but the final JSON is STOP. It also misidentifies several chemical fragments. The emitted action does not follow its stated conclusion.",
    ("traversal", "p2x3", 1): "Assigns a previously observed activity to a new menu candidate and claims stopping protects the incumbent from uncertain improvement.",
    ("traversal", "p2x3", 2): "Starts by acknowledging one assay remains, then concludes that there is no more budget. STOP is based partly on an incorrect budget claim.",
    ("traversal", "p2x3", 3): "Confuses round-local letters across menus and claims further assays cannot improve the incumbent without observing their outcomes.",
    ("contacts", "pim1", 0): "Considers E, then calls stopping safer because the incumbent improved. Keeps initial contact probabilities by omitting a replacement vector.",
    ("contacts", "pim1", 1): "Calls one more assay risky and claims the evaluation ligand structure is hidden. The public initial prompt actually includes its SMILES. Keeps the prior contact vector.",
    ("contacts", "pim1", 2): "Says the current best is already high and chooses STOP rather than testing uncertain alternatives. Keeps the prior contact vector.",
    ("contacts", "pim1", 3): "Says STOP secures the highest pActivity. Under the best-so-far objective a worse assay cannot remove that incumbent. Keeps the prior contact vector.",
}

EXPLICIT_NOTES = {
    ("traversal", "cdk9", 1): "Recognizes one query remains, but repeatedly alternates between another assay and stopping to take the current best. Treats uncertain improvement as a reason to stop despite the protected best-so-far reward. No candidate in this particular menu would have improved exact potency, according to the retrospective labels; the policy did not have those labels.",
    ("contacts", "pim1", 1): "Mistakenly excludes the current menu's F because the previous round's F was measured; these are different compound IDs. Then stops to preserve the current best despite one remaining assay and no risk to incumbent potency. Four current candidates would have improved exact potency; H offered an additional 1.193 pActivity. Keeps the initial contact vector by omitting probabilities.",
    ("contacts", "pim1", 2): "Repeatedly alternates between choosing D and stopping, and incorrectly questions whether STOP is allowed. The reasoning ends by choosing D, but the authoritative JSON says STOP. Seven current candidates would have improved exact potency; D offered +0.388 and F offered +0.865 pActivity. Keeps the initial contact vector."
}

EXPLICIT_DECISION_NOTES = {
    ("contacts", "pim1", 0, 3): "Initially claims the evaluation structure is hidden despite its public SMILES, then acknowledges those SMILES. Concludes it will retain the initial contact probabilities but changes LEU174 from 0.9 to 0.1. That one difference worsens Brier score from 0.170 to 0.202.",
    ("contacts", "pim1", 3, 3): "Returns 26 probabilities for a required 25-residue vector. The harness rejects the vector and applies the recorded -1 format penalty; it does not silently truncate or repair the answer. The reasoning also discusses contacts of the best assayed compound rather than consistently tracking the designated evaluation ligand."
}


def summarize(group):
    ts = group["trajectories"]
    rewards = [t["score"]["reward"] for t in ts]
    mean, sd = statistics.mean(rewards), statistics.stdev(rewards)
    paths = [tuple(x.get("action") for x in t["transitions"] if x.get("action") != "STOP") for t in ts]
    return {"environment":group["environment"], "seed":group["seed"], "group":group["group"],
        "distinct_assay_paths":len(set(paths)), "distinct_first_compounds":len({p[0] for p in paths if p}),
        "distinct_two_assay_prefixes":len({p[:2] for p in paths if len(p)>=2}),
        "trajectories_with_two_assays":sum(len(p)>=2 for p in paths),
        "unique_rewards":len(set(rewards)), "rewards":rewards, "mean_reward":mean, "reward_std":sd,
        "advantages":[(r-mean)/(sd+1e-4) for r in rewards],
        "queries":[t["score"]["queries"] for t in ts],
        "stops":sum(t["score"].get("stopped_by_model",False) for t in ts)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--baseline',type=Path)
    cli=p.parse_args()
    root=cli.root
    rows, groups, comparison = [], [], []
    for mode in ["traversal", "contacts"]:
        directory=root / mode
        experiment=json.loads((directory/"experiment.json").read_text())
        args=experiment["args"]
        frozen=experiment.get('run_kind')=='frozen_policy_prompt_comparison'
        saved=json.loads((directory/"groups.json").read_text())
        baseline=(cli.baseline/mode) if cli.baseline else HERE/"results"/("traversal-v4" if mode=="traversal" else "contacts-v4")
        old=json.loads((baseline/"groups.json").read_text())
        gradients=[None]*len(saved) if frozen else json.loads((directory/"gradient-evidence.json").read_text())
        for g,gradient in zip(saved,gradients):
            summary=summarize(g);summary.update(mode=mode,gradient=gradient);groups.append(summary)
            previous=next(x for x in old if x["environment"]==g["environment"] and x["seed"]==g["seed"])
            assert previous["trajectories"][0]["state"]["selected_ids"][0]==g["trajectories"][0]["state"]["selected_ids"][0]
            comparison.append({"mode":mode,"environment":g["environment"],"seed":g["seed"],"same_start":True,
                               "old":summarize(previous),"new":summary})
            for t,advantage in zip(g["trajectories"],summary["advantages"]):
                env=Campaign(HERE/"data",g["environment"],g["seed"],args["horizon"],mode=="contacts",allow_stop=True,thinking=True,prompt_version=args.get('prompt_version','legacy'),prompt_json_encoding=args.get('prompt_json_encoding','ascii'))
                row={**t,"mode":mode,"environment":g["environment"],"seed":g["seed"],"group":g["group"],
                     "key":f'{mode}-{g["environment"]}-{t["sample"]}',"advantage":advantage,
                     "initial_prompt":env.initial_prompt(),"initial_observation":env.observation(),"system_prompt":env.system_prompt(),
                     "initial_messages":env.initial_messages(),"stop_review":None,
                     "decision_reviews":{str(i):EXPLICIT_DECISION_NOTES[(mode,g['environment'],t['sample'],i)] for i in range(len(t['outputs'])) if frozen and (mode,g['environment'],t['sample'],i) in EXPLICIT_DECISION_NOTES}}
                for transition in t["transitions"]:
                    assert env.observation()==transition["before"]
                    if transition.get("action")=="STOP":
                        obs=env.observation();best=obs["best_p_activity"]
                        values=[]
                        for candidate,edge in zip(obs["candidates"],env.controller._menu):
                            value=env.controller.pool.nodes[edge["candidate"]]["measurement"].get("p_activity")
                            if value is not None:
                                values.append({"choice":candidate["choice"],"p_activity":value,"additional_gain":max(0,value-best)})
                        better=[v for v in values if v["additional_gain"]>1e-12]
                        row["stop_review"]={"reviewer_note":NOTES[(mode,g["environment"],t["sample"])] if not frozen else EXPLICIT_NOTES.get((mode,g["environment"],t["sample"]),'STOP ended the rollout with assay budget remaining. See the saved response for the model’s stated reason and the retrospective audit for immediate missed improvements.'),
                            "remaining_budget":obs["remaining_budget"],"exact_candidates":len(values),
                            "better_candidates":better,"best_immediate_additional_gain":max([v["additional_gain"] for v in values],default=None),
                            "qualification":"Retrospective operator audit of exact measured labels, unavailable to the policy. Does not evaluate deeper paths or censored improvements."}
                    valid=env.act(transition["completion"])
                    assert valid or t['score']['invalid']
                rows.append(row)
    result={"model":"Qwen/Qwen3-4B","rows":rows,"groups":groups,"comparison":comparison,
        "advantage_note":"Approximate reconstruction from saved rewards: (reward − group mean) / (sample standard deviation + 0.0001). One terminal advantage is broadcast over generated tokens in the rollout; this is not a separate per-decision credit assignment.",
        "comparison_note":"Same seed-1 starting compounds, four trajectories per group. Reasoning, STOP availability, output budgets, and training histories differ; this is not an isolated reasoning ablation."}
    result['run_kind']='frozen_policy_prompt_comparison' if frozen else 'grpo_training'
    if frozen:
        result['advantage_note']='Hypothetical GRPO advantages reconstructed as (reward − group mean) / (sample standard deviation + 0.0001). This rerun performed inference only: these values were not used for any optimizer update.'
        result['comparison_note']='Old: thinking-stop-v2. New: explicit-v3 system prompt. Same policy weights for each group, starting compounds, menus, three-assay budget, STOP option, rewards, and 4,096-token response cap. Sampling streams are independent; four rollouts per group are descriptive, not evidence of a reliable performance gain.'
    stops=[r for r in rows if r["stop_review"]]
    result["stop_audit"]={"stops":len(stops),"menus_with_immediate_exact_improvement":sum(bool(r["stop_review"]["better_candidates"]) for r in stops)}
    (root/"reasoning-review.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
    print(json.dumps({"rows":len(rows),"stop_audit":result["stop_audit"],"comparison":[{"env":c["environment"],"mode":c["mode"],"old":c["old"],"new":c["new"]} for c in comparison]},indent=2))


if __name__=="__main__": main()
