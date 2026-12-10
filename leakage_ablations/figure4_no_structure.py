"""Package and score the paired no-structure Figure 4 control."""

import argparse
import json
from math import log10
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from leakage_ablations.assay_recall import score, sha256
from leakage_ablations.assay_requests import CONTEXT_SYSTEM, FIGURE4_CONTEXT_BY_STRUCTURE
from leakage_ablations.assay_run import validated_jobs, write_json
from leakage_ablations.report_figure4 import MODELS, collect


def read(path):
    return json.loads(path.read_bytes())


def prepare(original):
    schema = FIGURE4_CONTEXT_BY_STRUCTURE.get(original.get("schema"))
    if schema is None:
        raise ValueError("Use a structured Figure 4 request bundle")
    requests = {}
    for sample_id, messages in validated_jobs(original, 50):
        content = json.loads(messages[1]["content"])
        del content["smiles"]
        requests[sample_id] = [
            {"role": "system", "content": CONTEXT_SYSTEM},
            {"role": "user", "content": json.dumps(content, sort_keys=True, ensure_ascii=False)},
        ]
    bundle = {"schema": schema, "sample_sha256": original["sample_sha256"],
              "requests": requests}
    validated_jobs(bundle, 50)
    return bundle


def package(original, output):
    bundle = prepare(original)
    payload = (json.dumps(bundle, indent=2) + "\n").encode()
    package_dir = Path(__file__).parent
    with ZipFile(output, "x", ZIP_DEFLATED) as archive:
        for name in ("__init__.py", "assay_recall.py", "assay_requests.py", "assay_run.py"):
            archive.write(package_dir / name, f"leakage_ablations/{name}")
        archive.writestr("requests.json", payload)
        archive.writestr("requests.sha256", sha256(payload) + "  requests.json\n")
        archive.writestr("run_figure4_hyak.sh", (package_dir / "run_figure4_hyak.sh").read_text())
    return len(bundle["requests"])


def saved_settings(folder, sample_id):
    intent = read(folder / f"{sample_id}.request.json")
    request = {key: value for key, value in intent["request"].items()
               if key not in {"messages", "input_ids"}}
    return intent["endpoint"], request


def compare(original, sample, original_results, control_results):
    control = prepare(original)
    models = {}
    for model in MODELS:
        structured = original_results / model
        no_structure = control_results / model
        captures = {
            "with_structure": collect(original, sample, structured, model),
            "without_structure": collect(control, sample, no_structure, model),
        }
        scored = {name: {row["sample_id"] for row in capture["scores"]["rows"] if row["status"] == "scored"}
                  for name, capture in captures.items()}
        common = scored["with_structure"] & scored["without_structure"]
        for sample_id in common:
            if saved_settings(structured, sample_id) != saved_settings(no_structure, sample_id):
                raise ValueError(f"{model} settings changed between conditions for {sample_id}")
        paired = {"records": {key: row for key, row in sample["records"].items() if key in common}}
        model_result = {
            "paired_count": len(common),
            "coverage": {name: capture["scores"]["status_counts"] for name, capture in captures.items()},
        }
        for name, capture in captures.items():
            result = score(paired, {key: capture["predictions"][key] for key in common})
            errors = [row["absolute_error"] for row in result["rows"]]
            model_result[name] = {**result, "within_threefold": sum(error <= log10(3) for error in errors),
                                  "within_tenfold": sum(error <= 1 for error in errors)}
        models[model] = model_result
    return {"sample_sha256": original["sample_sha256"], "planned_per_model": len(original["requests"]),
            "models": models}


def plot(result, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from leakage_ablations.plot_offline import finish

    figure, axes = plt.subplots(1, 2, figsize=(9.4, 4.1), sharex=True, sharey=True, layout="constrained")
    for ax, (model, label) in zip(axes, (("qwen", "Qwen3.6-35B-A3B"), ("inkling", "Inkling 2 Mini"))):
        row = result["models"][model]
        n = row["paired_count"]
        for name, legend, color, style in (
            ("with_structure", "With structure", "#266892", "-"),
            ("without_structure", "Target and assay only", "#765789", "--"),
        ):
            errors = sorted(entry["absolute_error"] for entry in row[name]["rows"])
            ax.step([0, *errors], [i / n for i in range(n + 1)], where="post",
                    label=legend, color=color, linestyle=style, linewidth=1.8)
        ax.axvline(log10(3), color="0.65", linestyle=":", linewidth=1)
        ax.axvline(1, color="0.65", linestyle=":", linewidth=1)
        ax.set(title=f"{label} ({n} paired compounds)", xlabel="Absolute pActivity error (log10 units)",
               xlim=(0, None), ylim=(0, 1.02))
        ax.legend(loc="lower right", frameon=False)
    axes[0].set_ylabel("Cumulative fraction")
    figure.suptitle("Figure 4 | Effect of showing the compound structure")
    finish(figure, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("package")
    make.add_argument("--requests", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    report = commands.add_parser("report")
    for arg in ("evaluation", "original-results", "control-results", "output"):
        report.add_argument(f"--{arg}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "package":
        print(f"Packaged {package(read(args.requests), args.output)} target-and-assay-only requests.")
        return
    original = read(args.evaluation / "requests.json")
    sample = read(args.evaluation / "sample.private.json")
    result = compare(original, sample, args.original_results, args.control_results)
    write_json(args.output, result)
    compact = {model: {
        "paired": row["paired_count"],
        "mae_with_structure": row["with_structure"]["exact_view_macro_mae"],
        "mae_target_and_assay_only": row["without_structure"]["exact_view_macro_mae"],
        "coverage": row["coverage"],
    } for model, row in result["models"].items()}
    print(json.dumps(compact))
    if all(row["paired_count"] for row in result["models"].values()):
        plot(result, args.output.with_suffix(""))


if __name__ == "__main__":
    main()
