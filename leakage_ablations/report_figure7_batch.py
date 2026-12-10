"""Build Figure 7 from replayed matched pairs and an offline legal-random control."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from leakage_ablations.assay_run import write_json
from leakage_ablations.figure7_batch import (
    BatchEpisode, CONDITIONS, MODELS, PROTOCOL, SETTINGS, digest, load_bundles, parse_action, read, seed_for,
)
from leakage_ablations.offline_experiments import acquire
from leakage_ablations.worlds import score_elite_recall


def inspect(bundle, model, condition, folder):
    path = folder / "result.json"
    if not path.is_file():
        status = folder / "status.json"
        return read(status) if status.is_file() else {
            "status": "incomplete" if (folder / "run.json").is_file() else "not_started"
        }
    seed = seed_for(bundle)
    run = read(folder / "run.json")
    if (run["model"] != MODELS[model] or run["settings"] != SETTINGS or run["protocol"] != PROTOCOL
            or run["bundle_sha256"] != digest(bundle) or run["seed"] != seed or run["condition"] != condition):
        raise ValueError(f"Run metadata differs from the matched protocol in {folder}")

    episode = BatchEpisode(bundle, condition, seed)
    turn = 0
    while not episode.terminal():
        turn += 1
        for correction in range(3):
            stem = f"turn-{turn:03d}-action-{correction + 1}"
            receipts = list(folder.glob(f"{stem}-delivery-*.receipt.json"))
            if len(receipts) != 1:
                raise ValueError(f"Expected a unique reply for {stem} in {folder}")
            receipt = receipts[0]
            request = read(receipt.with_name(receipt.name.replace(".receipt.json", ".request.json")))
            if request["messages"] != episode.messages(correction > 0) or request["model"] != MODELS[model]:
                raise ValueError(f"Saved model input differs for {stem} in {folder}")
            try:
                episode.apply(parse_action(read(receipt)["response"]["text"]))
            except ValueError:
                if correction == 2:
                    raise
            else:
                break
    saved = read(path)
    observed = {"status": "completed" if episode.terminal() == "budget_exhausted" else "frontier_exhausted",
                **episode.summary()}
    if saved != observed:
        raise ValueError(f"Saved outcome differs from replay in {folder}")
    return saved


def legal_random(bundle, repeats=32):
    seed = seed_for(bundle)
    episode = BatchEpisode(bundle, "shuffled", seed)
    start = bundle["start_id"]
    rows = []
    for repeat in range(repeats):
        ids = acquire(episode.shells, episode.records, start, bundle["budget"], f"{seed}:random:{repeat}",
                      "legal_random")
        if len(ids) != bundle["budget"]:
            raise ValueError("Legal random failed to spend the matched assay budget")
        rows.append({
            key: score_elite_recall(world, ids, start)["final_elite_recall_percent"]
            for key, world in (("shuffled_world", episode.worlds.observation_data),
                               ("misleading_feedback", episode.worlds.evaluation_data))
        })
    return rows


def compare(bundles, results):
    views = []
    for index, bundle in enumerate(bundles, start=1):
        arms = {model: {
            condition: inspect(bundle, model, condition, results / model / f"view-{index:02d}" / condition)
            for condition in CONDITIONS
        } for model in MODELS}
        matched = all(arm["status"] == "completed" for conditions in arms.values() for arm in conditions.values())
        views.append({"view_id": bundle["view_id"], "target": bundle["target"], "budget": bundle["budget"],
                      "arms": arms, "matched": matched, "legal_random": legal_random(bundle)})
    paired = [view for view in views if view["matched"]]
    panels = {}
    for control in ("shuffled_world", "misleading_feedback"):
        panels[control] = {
            model: {
                "real": mean(view["arms"][model]["real"]["scores"]["real_feedback"]["final_elite_recall_percent"]
                             for view in paired),
                "control": mean(view["arms"][model]["shuffled"]["scores"][control]["final_elite_recall_percent"]
                                for view in paired),
            } for model in MODELS
        } if paired else {}
        if paired:
            panels[control]["legal_random"] = mean(mean(row[control] for row in view["legal_random"])
                                                   for view in paired)
    return {
        "protocol": PROTOCOL, "budget_percent": 10, "planned_views": len(views),
        "matched_views": len(paired), "random_repeats_per_view": 32,
        "coverage": {model: dict(Counter(arm["status"] for view in views for arm in view["arms"][model].values()))
                     for model in MODELS},
        "panels": panels, "views": views,
    }


def plot(result, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from leakage_ablations.plot_offline import finish

    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4.1), layout="constrained")
    for ax, (key, title) in zip(axes, (("shuffled_world", "A  Shuffled-world scoring"),
                                       ("misleading_feedback", "B  Original-world scoring"))):
        panel = result["panels"][key]
        for model, name, color, offset in (("qwen", "Qwen", "#266892", -0.18),
                                            ("inkling", "Inkling", "#ac5525", 0.18)):
            ax.bar([offset, 1 + offset], [panel[model]["real"], panel[model]["control"]],
                   width=0.32, label=name, color=color)
        ax.bar(2, panel["legal_random"], width=0.40, label="Legal random", color="#8f806b")
        ax.set(xticks=[0, 1, 2], xticklabels=["Real\nfeedback", "Control\nfeedback", "Legal\nrandom"],
               title=title, ylim=(0, None))
    axes[0].set_ylabel("Mean elite recall (%)")
    axes[1].legend(frameon=False, fontsize=8)
    figure.suptitle(f"Figure 7 | 10% assay allowance | {result['matched_views']}/{result['planned_views']} matched views")
    finish(figure, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bundles", "results", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    result = compare(load_bundles(args.bundles), args.results)
    write_json(args.output, result)
    print(f"{result['matched_views']}/{result['planned_views']} common matched views. Coverage: {result['coverage']}")
    if result["matched_views"]:
        plot(result, args.output.with_suffix(""))


if __name__ == "__main__":
    main()
