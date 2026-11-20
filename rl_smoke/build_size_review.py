"""Prepare the existing transcript viewer for a frozen model-size comparison."""
import argparse
import json
from pathlib import Path
from analyze_reasoning import summarize
from environment import Campaign


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    roots = {key:args.root/key for key in ("qwen4b", "qwen32b")}
    ceiling_path = args.root/"operator-ceiling.json"
    ceiling = json.loads(ceiling_path.read_text()) if ceiling_path.exists() else None
    notes_path = args.root/"reviewer-notes.json"
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else {}
    summaries = {}
    for key,root in roots.items():
        group = json.loads((root/"traversal/groups.json").read_text())[0]
        summaries[key] = summarize(group)
    comparison = [{"environment":"cdk9", "mode":"traversal", "seed":1,
        "same_start":True, "old":summaries["qwen4b"], "new":summaries["qwen32b"]}]
    initial_observations = []
    for key,root in roots.items():
        folder = root/"traversal"
        experiment = json.loads((folder/"experiment.json").read_text())
        config = experiment["args"]
        group = json.loads((folder/"groups.json").read_text())[0]
        rows = []
        for trajectory,advantage in zip(group["trajectories"],summaries[key]["advantages"]):
            env = Campaign(Path(__file__).parent/"data",group["environment"],group["seed"],config["horizon"],
                allow_stop=True,thinking=True,prompt_version=config["prompt_version"],
                prompt_json_encoding=config["prompt_json_encoding"])
            initial_observations.append(env.observation())
            row = {**trajectory,"mode":"traversal","environment":group["environment"],
                "seed":group["seed"],"group":group["group"],
                "key":f'traversal-{group["environment"]}-{trajectory["sample"]}',"advantage":advantage,
                "initial_prompt":env.initial_prompt(),"initial_observation":env.observation(),
                "system_prompt":env.system_prompt(),"initial_messages":env.initial_messages(),
                "stop_review":None,"decision_reviews":notes.get(key,{}).get(f'traversal-{group["environment"]}-{trajectory["sample"]}',{})}
            for transition in trajectory["transitions"]:
                assert transition["before"] == env.observation()
                if transition.get("action") == "STOP":
                    obs = env.observation()
                    values = []
                    for candidate,edge in zip(obs["candidates"],env.controller._menu):
                        value = env.controller.pool.nodes[edge["candidate"]]["measurement"].get("p_activity")
                        if value is not None:
                            values.append({"choice":candidate["choice"],"p_activity":value,
                                "additional_gain":max(0,value-obs["best_p_activity"])})
                    row["stop_review"] = {"reviewer_note":"The model ended the episode voluntarily. See the response and remaining budget.",
                        "remaining_budget":obs["remaining_budget"],"exact_candidates":len(values),
                        "better_candidates":[v for v in values if v["additional_gain"]>1e-12],
                        "best_immediate_additional_gain":max([v["additional_gain"] for v in values],default=None),
                        "qualification":"Retrospective measured labels, unavailable to the policy; does not evaluate deeper paths."}
                env.act(transition["completion"])
            rows.append(row)
        result = {"model":experiment["model"], "run_kind":"frozen_model_size_comparison", "rows":rows,
            "experiment":experiment,
            "groups":[{**summaries[key],"mode":"traversal","gradient":None}], "comparison":comparison,
            "run_description":f'{experiment["model"]} · 4 frozen rollouts · CDK9 · Three-assay maximum · Seed 1 · October 31, 2026',
            "advantage_note":"Hypothetical GRPO advantages only. Neither model was trained or given an adapter in this comparison.",
            "comparison_note":"Arrows compare fresh Qwen3-4B → Qwen3-32B. Both use published BF16 weights, identical Unicode prompts and starting menus, a three-assay budget, STOP, thinking enabled, a 4,096-token response cap, and sampling temperature=1, top_p=1, top_k=0. Four rollouts on one campaign are exploratory; potency reward and chemical explanation quality must be assessed separately."}
        if ceiling:
            result["operator_ceiling"] = ceiling
            result["comparison_note"] += (f' An exhaustive operator audit gives a reachable three-assay ceiling of +{ceiling["max_gain_within_three_assays"]:.3f} pActivity; uniform random selection has expected gain +{ceiling["uniform_random_expected_gain"]:.3f}. These hidden-label calculations were not given to either model.')
        (root/"reasoning-review.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n')
    assert all(obs == initial_observations[0] for obs in initial_observations)
    print(json.dumps({"matched_initial_observations":len(initial_observations),"comparison":comparison}))


if __name__ == "__main__":
    main()
