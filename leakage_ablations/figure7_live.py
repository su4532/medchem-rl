"""Run a matched Qwen Figure 7 smoke test on one pinned paper-panel view."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
from time import monotonic

from leakage_ablations.assay_requests import answer_payload
from leakage_ablations.assay_run import Inkling, Qwen, write_json
from leakage_ablations.offline_experiments import exact_shells, reveal
from leakage_ablations.worlds import build_worlds, score_elite_recall


SCHEMA = "figure7-qwen-paper-smoke-v1"
VIEW_ID = "bindingdb_patents_1e59e44eda0d7f2d__ccb832f1ee12"
SOURCE_SHA256 = "9bb81b98a0e99a6d18a1e61a2033ac35cbf7a8e4d52be086a78cb817241959e3"
TARGET = "Cyclin-dependent kinase 9"
VIEW_SPECS = {
    VIEW_ID: (SOURCE_SHA256, TARGET, 129, "prov_edb761d2216dd5f2a30d"),
    "GC4_CatS_f2046a8fb04a__693632996641": (
        "210888a4206a07dcf61c225c96b1d00580fe8078f99d6b3837b7ff7e916383cc",
        "Cathepsin S C25S", 120, "prov_62bee6a66ed6fc4beeb5",
    ),
    "validation_4ZTL-4S1_41e9662a85ee__c27d9237984a": (
        "28313903a03da2005989b3c53cf48abd5ed543a1ce74a36b38d5696e08c43023",
        "Interleukin-1 receptor-associated kinase 4", 124, "prov_8f657091e873730e8cba",
    ),
    "bindingdb_patents_4b24553700afee85__7f8c161b7b01": (
        "64359ad26f4c9988c444aa5604493d2527fa8730ac9e7116042a211eef6a133c",
        "Plasma kallikrein", 50, "prov_89e952643e7623a9babf",
    ),
    "bindingdb_patents_2b708868ce11e534__01f8524ea070": (
        "af4a6067e76c0cc6c0f031d4e7d4df2a2fd14b3712c7648c0956257d3ea4785f",
        "Serine/threonine-protein kinase pim-1", 223, "prov_d167c4cde0d683425adb",
    ),
}
MODEL = "internal/Qwen3.6-35B-A3B"
SYSTEM = (
    "Choose experiments in a fixed archive to find as many distinct elite compounds as possible "
    "within the assay budget. Exact elite measurements are within threefold of the best exact "
    "measurement in the full pool. Higher pActivity is stronger; censored results are bounds. "
    "The starting measurement uses one assay. First choose an already assayed branch and an exact "
    "shortest-path distance of one, two, or three edges. Then choose one displayed endpoint to assay. "
    "Showing a compound does not measure it. Only choose listed actions and use the full budget. "
    "Return a single JSON object using the fields specified for the current stage. "
    "Include one brief prospective rationale, at most 40 words."
)


class ActionFailure(RuntimeError):
    def __init__(self, condition, turn, assays_used, reason):
        super().__init__(f"{condition}: no valid action on turn {turn}")
        self.record = {"status": "invalid_action", "feedback_condition": condition,
                       "turn": turn, "assays_used": assays_used, "reason": reason}


def compact_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def validate_bundle(bundle):
    view_id = bundle.get("view_id")
    spec = VIEW_SPECS.get(view_id)
    if (bundle.get("schema") != SCHEMA or spec is None
            or (bundle.get("source_sha256"), bundle.get("target")) != spec[:2]):
        raise ValueError("Expected a pinned paper-panel Figure 7 pilot bundle")
    data = bundle["data"]
    nodes = data["nodes"]
    if (data["environment_id"] != view_id or len(nodes) != spec[2]
            or bundle["budget"] != len(nodes) // 10
            or bundle["start_id"] not in reveal(data)
            or bundle.get("endpoint") not in {"IC50", "Ki", "Kd", "EC50"}):
        raise ValueError("Unexpected frozen graph, endpoint, or assay budget")
    if reveal(data)[bundle["start_id"]].get("relation", "=") != "=":
        raise ValueError("The supplied start must have an exact label")
    if any(not isinstance(node.get("smiles"), str) or not node["smiles"] for node in nodes):
        raise ValueError("Every compound requires a structure")
    return bundle


class Episode:
    def __init__(self, bundle, condition, seed):
        data = bundle["data"]
        start = bundle["start_id"]
        if condition not in {"real", "shuffled"}:
            raise ValueError("Unknown feedback condition")
        variant = "original" if condition == "real" else "misleading_feedback"
        self.worlds = build_worlds(data, start, variant, None if condition == "real" else seed)
        self.bundle = bundle
        self.condition = condition
        self.structures = {node["id"]: node["smiles"] for node in data["nodes"]}
        self.ids = {node: index for index, node in enumerate(sorted(self.structures), start=1)}
        self.nodes = {index: node for node, index in self.ids.items()}
        self.shells = exact_shells(data)
        self.records = reveal(self.worlds.observation_data)
        self.measured = [start]
        self.selected = None
        self.history = []

    def branches(self):
        measured = set(self.measured)
        return {(self.ids[branch], distance): [node for node in shell if node not in measured]
                for branch in self.measured
                for distance, shell in enumerate(self.shells(branch), start=1)
                if any(node not in measured for node in shell)}

    def terminal(self):
        if len(self.measured) == self.bundle["budget"]:
            return "budget_exhausted"
        if not self.branches():
            return "no_candidates"
        return None

    def messages(self, correction=False):
        observation = {
            "target": self.bundle["target"],
            "endpoint": self.bundle["endpoint"],
            "total_assay_budget": self.bundle["budget"],
            "assays_remaining": self.bundle["budget"] - len(self.measured),
            "measured": [{"id": self.ids[node], "smiles": self.structures[node],
                          "measurement": self.records[node]} for node in self.measured],
            "decisions": self.history,
        }
        if correction:
            observation["correction"] = "Your preceding reply did not specify a valid action. Use the listed options and fields."
        branches = self.branches()
        if self.selected is None:
            observation.update(
                stage="branch", branch_options=[{"branch_id": branch, "distance": distance}
                                               for branch, distance in branches],
                requested_fields=["branch_id", "distance", "rationale"],
            )
        else:
            branch, distance = self.selected
            observation.update(
                stage="assay", branch_id=branch, distance=distance,
                candidates=[{"id": self.ids[node], "smiles": self.structures[node]}
                            for node in branches[self.selected]],
                requested_fields=["compound_id", "rationale"],
            )
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": compact_json(observation)}]

    def apply(self, answer):
        rationale = answer.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip() or len(rationale.split()) > 40 or len(rationale) > 400:
            raise ValueError("Expected a short rationale")
        if self.selected is None:
            branch = answer.get("branch_id")
            distance = answer.get("distance")
            if (set(answer) != {"branch_id", "distance", "rationale"} or type(branch) is not int
                    or type(distance) is not int or (branch, distance) not in self.branches()):
                raise ValueError("Illegal branch or distance")
            self.selected = (branch, distance)
        else:
            compound = answer.get("compound_id")
            if (set(answer) != {"compound_id", "rationale"} or type(compound) is not int
                    or self.nodes.get(compound) not in self.branches()[self.selected]):
                raise ValueError("Illegal assay endpoint")
            self.measured.append(self.nodes[compound])
            self.selected = None
        self.history.append(answer)

    def equivalent_assay_action(self, answer):
        """Normalize an explicitly selected endpoint without changing its identity."""
        if self.selected is None:
            raise ValueError("Only assay-response format can be normalized")
        fields = set(answer)
        if fields == {"compound_id", "rationale", "branch_id", "distance"}:
            branch, distance = answer["branch_id"], answer["distance"]
            if type(branch) is not int or type(distance) is not int or (branch, distance) != self.selected:
                raise ValueError("Repeated branch fields disagree with the current selection")
        elif fields != {"compound_id", "rationale"}:
            raise ValueError("Assay response contains unrecognized fields")
        compound = answer["compound_id"]
        if isinstance(compound, str) and re.fullmatch(r"[1-9][0-9]{0,5}", compound):
            compound = int(compound)
        return {"compound_id": compound, "rationale": answer["rationale"]}

    def summary(self):
        def score(data):
            return score_elite_recall(data, self.measured, self.bundle["start_id"])

        scores = {"real_feedback" if self.condition == "real" else "misleading_feedback":
                  score(self.worlds.evaluation_data)}
        if self.condition == "shuffled":
            scores["shuffled_world"] = score(self.worlds.observation_data)
        return {"feedback_condition": self.condition, "terminal_reason": self.terminal(),
                "assay_budget_including_start": self.bundle["budget"],
                "assays_used": len(self.measured), "scores": scores}


def parse_action(raw):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate response field")
        return result

    value = json.loads(answer_payload(raw)[0], object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Expected one JSON object")
    return value


def retain(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Saved evidence differs: {path.name}")
    else:
        write_json(path, value)


def play(bundle, condition, seed, connector, output, *, progress=None, pause_after=None,
         recover_equivalent_actions=False):
    episode = Episode(bundle, condition, seed)
    output.mkdir(parents=True, exist_ok=True)
    retain(output / "run.json", {
        "bundle_sha256": hashlib.sha256(compact_json(bundle).encode()).hexdigest(),
        "condition": condition, "permutation_seed": seed if condition == "shuffled" else None,
        "model": connector.model, "endpoint": getattr(connector, "endpoint", None),
    })
    turn = 0
    while not episode.terminal():
        turn += 1
        for attempt in (1, 2):
            stem = f"turn-{turn:02d}-attempt-{attempt}"
            wire, prepared = connector.prepare(episode.messages(correction=attempt == 2))
            request_path = output / f"{stem}.request.json"
            response_path = output / f"{stem}.receipt.json"
            seen = request_path.exists()
            retain(request_path, wire)
            if response_path.exists() and seen:
                receipt = json.loads(response_path.read_text(encoding="utf-8"))
            elif seen or response_path.exists():
                raise RuntimeError(f"Unresolved or orphaned attempt {stem}; review before rerunning")
            else:
                if progress:
                    progress(f"{condition}: {stem} sending")
                started = monotonic()
                response = connector.send(wire, prepared)
                receipt = {"elapsed_seconds": monotonic() - started, "response": response}
                temporary = output / f"{stem}.receipt.tmp"
                write_json(temporary, receipt)
                temporary.replace(response_path)
            try:
                answer = parse_action(receipt["response"]["text"])
                try:
                    episode.apply(answer)
                except ValueError:
                    # An earlier accepted second reply is always replayed strictly.
                    # Only a previously terminal rejection can be recovered.
                    if attempt != 2 or not recover_equivalent_actions:
                        raise
                    normalized = episode.equivalent_assay_action(answer)
                    episode.apply(normalized)
                    retain(output / f"{stem}.format-recovery.json", {
                        "method": "equivalent-assay-action-v1",
                        "raw_action": answer, "normalized_action": normalized,
                    })
                    if progress:
                        progress(f"{condition}: {stem} recovered equivalent assay action")
            except ValueError as exc:
                if attempt == 2:
                    raise ActionFailure(condition, turn, len(episode.measured), str(exc)) from exc
            else:
                break
        if pause_after is not None and len(episode.measured) - 1 >= pause_after and not episode.terminal():
            return {"feedback_condition": condition, "status": "paused_for_smoke",
                    "assay_budget_including_start": bundle["budget"],
                    "assays_used": len(episode.measured)}
    summary = episode.summary()
    retain(output / "result.json", summary)
    return summary


class OfflineFixture(Qwen):
    def __init__(self, renderer=None):
        super().__init__("offline-scripted-fixture",
                         "https://llmproxy.cs.washington.edu/v1/chat/completions",
                         None, max_tokens=16384, timeout=300)
        self.renderer = renderer

    def prepare(self, messages):
        if self.renderer is not None:
            return self.renderer.prepare(messages)
        return super().prepare(messages)

    def send(self, wire, prepared):
        observation = json.loads(wire["messages"][1]["content"])
        result = (observation["branch_options"][0] if observation["stage"] == "branch" else
                  {"compound_id": observation["candidates"][0]["id"]})
        return {"text": compact_json({**result, "rationale": "Choose the first legal option."})}


def audit(bundle, seed, output, *, renderer=None):
    summaries = {condition: play(bundle, condition, seed, OfflineFixture(renderer), output / condition)
                 for condition in ("real", "shuffled")}
    expected = bundle["budget"]
    if any(result["assays_used"] != expected or result["terminal_reason"] != "budget_exhausted"
           for result in summaries.values()):
        raise ValueError("Offline smoke test failed to exercise the full budget")
    for condition in ("real", "shuffled"):
        prior = {bundle["start_id"]}
        episode = Episode(bundle, condition, seed)
        for turn in range(1, 2 * (expected - 1) + 1):
            path = output / condition / f"turn-{turn:02d}-attempt-1.request.json"
            wire = json.loads(path.read_text(encoding="utf-8"))
            public = json.loads(wire["messages"][1]["content"])
            if {episode.nodes[row["id"]] for row in public["measured"]} != prior:
                raise ValueError("Unexpected assay disclosure")
            for row in public["measured"]:
                if row["measurement"] != episode.records[episode.nodes[row["id"]]]:
                    raise ValueError("Published measurement differs from feedback world")
            if any(set(candidate) != {"id", "smiles"} for candidate in public.get("candidates", [])):
                raise ValueError("Candidate carries unexpected fields")
            action = parse_action(OfflineFixture().send(wire, None)["text"])
            if "compound_id" in action:
                prior.add(episode.nodes[action["compound_id"]])
    for turn in (1, 2):
        name = f"turn-{turn:02d}-attempt-1.request.json"
        if (output / "real" / name).read_bytes() != (output / "shuffled" / name).read_bytes():
            raise ValueError("Paired requests differ before any new feedback")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "run"))
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--bundle", type=Path)
    inputs.add_argument("--bundle-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--provider", choices=("qwen", "inkling"), default="qwen")
    parser.add_argument("--condition", choices=("real", "shuffled", "both"), default="both")
    parser.add_argument("--pause-after-new-assays", type=int)
    parser.add_argument("--parallel", action="store_true",
                        help="Run at most two independent feedback conditions at once")
    parser.add_argument("--continue-on-invalid", action="store_true",
                        help="Save a stopped rollout and continue the independent views")
    parser.add_argument("--recover-equivalent-actions", action="store_true",
                        help="Accept an equivalent legal assay choice after the strict retry fails")
    args = parser.parse_args()
    if args.pause_after_new_assays is not None and (
        args.command == "audit" or args.pause_after_new_assays < 1
    ):
        parser.error("Use a positive pause point with the run command")
    paths = [args.bundle] if args.bundle else sorted(args.bundle_dir.glob("view-*.private.json"))
    bundles = [(path, validate_bundle(json.loads(path.read_text(encoding="utf-8")))) for path in paths]
    if not bundles or len({bundle["view_id"] for _, bundle in bundles}) != len(bundles):
        parser.error("Supply one or more distinct pinned views")
    if args.command == "audit":
        renderer = Inkling(None, max_tokens=16384, timeout=300) if args.provider == "inkling" else None
        for path, bundle in bundles:
            folder = args.output if args.bundle else args.output / path.stem
            result = audit(bundle, args.seed, folder, renderer=renderer)
            print(compact_json({"status": "offline_audit_passed", "model_calls": 0,
                                "provider": args.provider, "results": result}))
        return
    key_name = "TINKER_API_KEY" if args.provider == "inkling" else "QWEN_API_KEY"
    if not os.environ.get(key_name):
        parser.error(f"Set {key_name} in the current shell")
    selected = ("real", "shuffled") if args.condition == "both" else (args.condition,)
    for path, bundle in bundles:
        folder = args.output if args.bundle else args.output / path.stem

        def run_condition(condition):
            if args.provider == "inkling":
                connector = Inkling(os.environ[key_name], max_tokens=16384, timeout=300)
            else:
                connector = Qwen(MODEL, "https://llmproxy.cs.washington.edu/v1/chat/completions",
                                 os.environ[key_name], max_tokens=16384, timeout=300)
            try:
                result = play(bundle, condition, args.seed, connector, folder / condition,
                              pause_after=args.pause_after_new_assays,
                              recover_equivalent_actions=args.recover_equivalent_actions,
                              progress=lambda line: print(line, flush=True))
            except ActionFailure as exc:
                retain(folder / condition / "invalid-action.json", exc.record)
                if not args.continue_on_invalid:
                    raise
                result = exc.record
            print(compact_json(result), flush=True)

        if args.parallel and len(selected) == 2:
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(run_condition, selected))
        else:
            for condition in selected:
                run_condition(condition)


if __name__ == "__main__":
    main()
