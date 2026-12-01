import copy
import itertools
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from multienv.data import VERSION, canonical, numeric_record, ranked_decile, resolve_interval, save
from multienv.environment import Episode, InvalidAction, parse


def point(value):
    return dict(lower=value, upper=value, lower_strict=False, upper_strict=False)


def measurement(value, relation="="):
    return dict(raw_value=str(value), unit="nM", relation=relation, value_kind="numeric",
        numeric_value=str(value), category_definitions="", canonical_numeric=dict(value=value, relation=relation, unit="nM"))


def fixture():
    return dict(protocol=VERSION, environment_id="fixture", start_id="n0", total_budget=5,
        public_context=dict(target="Test target", endpoint="IC50"),
        nodes=[dict(id=f"n{i}", smiles=f"structure-{i}", measurement=dict(p_activity=5+i*.02, relation="=")) for i in range(100)],
        edges=[dict(source="n0", target=f"n{i}") for i in range(1, 100)],
        endpoints={
            "E001": dict(name="Solubility", target="Test article", unit="nM", conditions="Fixed pH", private_canary="SECRET",
                measurements={f"n{i}": [measurement(i)] for i in range(100)}),
            "E002": dict(name="Other assay", target="Cells", unit="nM", conditions="Fixed incubation",
                measurements={"n1": [measurement(123456789)]})},
        secondary_objectives=[dict(endpoint_id="E001", direction="higher", purpose="Higher solubility is better")],
        secret_provenance="SECRET")


def act(ep, action, **kwargs):
    return ep.step(dict(action=action, rationale="Choose an informative experiment.", **kwargs))


def assay_potency(ep, node):
    act(ep, "choose_mode", mode="potency")
    act(ep, "branch", branch_compound_id=ep.to_id["n0"], exact_jumps=1)
    return act(ep, "assay_potency", compound_id=ep.to_id[node])


def assay_endpoint(ep, node, key="E001"):
    act(ep, "choose_mode", mode="endpoint")
    return act(ep, "assay_endpoint", compound_id=ep.to_id[node], endpoint_id=key)


class RankTests(unittest.TestCase):
    def test_nearest_rank_and_inclusive_ties(self):
        r = ranked_decile({str(i): point(min(i, 90)) for i in range(101)}, "higher")
        self.assertEqual(r["nominal_top_count"], 11)
        self.assertEqual(len(r["guaranteed"]), 11)
        self.assertEqual(r["guaranteed"], r["possible"])
        self.assertEqual(len(ranked_decile({str(i): point(1) for i in range(20)}, "lower")["guaranteed"]), 20)

    def test_directions(self):
        values = {str(i): point(i) for i in range(100)}
        self.assertEqual(set(ranked_decile(values, "higher")["guaranteed"]), {str(i) for i in range(90, 100)})
        self.assertEqual(set(ranked_decile(values, "lower")["guaranteed"]), {str(i) for i in range(10)})

    def test_censored_can_certify(self):
        values = {str(i): point(i) for i in range(10)}
        values["best"] = dict(lower=100, upper=None, lower_strict=True, upper_strict=False)
        self.assertIn("best", ranked_decile(values, "higher")["guaranteed"])
        values["small"] = dict(lower=None, upper=-1, lower_strict=False, upper_strict=True)
        self.assertIn("small", ranked_decile(values, "lower")["guaranteed"])

    def test_censored_ambiguity_is_not_empty(self):
        values = {str(i): dict(lower=10, upper=None, lower_strict=True, upper_strict=False) for i in range(20)}
        r = ranked_decile(values, "higher")
        self.assertFalse(r["guaranteed"])
        self.assertEqual(len(r["possible"]), 20)

    def test_strict_bound_at_tie(self):
        values = {"a": point(10), "b": dict(lower=10, upper=None, lower_strict=True, upper_strict=False)}
        r = ranked_decile(values, "higher")
        self.assertEqual(r["guaranteed"], ["b"])
        self.assertEqual(r["possible"], ["b"])

    def test_rank_envelopes_against_exhaustive_assignments(self):
        # An independent enumerator, including every closed-interval endpoint and
        # midpoint, validates ranking without reusing the bisect implementation.
        rng = random.Random(42)
        for _ in range(50):
            intervals, support = {}, []
            for i in range(4):
                lo = rng.randrange(3)
                hi = rng.randrange(lo, 4)
                intervals[str(i)] = dict(lower=lo, upper=hi, lower_strict=False, upper_strict=False)
                support.append(sorted({lo, hi, (lo+hi)/2}))
            for direction in ("lower", "higher"):
                worlds = []
                for assignment in itertools.product(*support):
                    best = (min if direction == "lower" else max)(assignment)
                    worlds.append({str(i) for i, value in enumerate(assignment) if value == best})
                result = ranked_decile(intervals, direction)
                self.assertEqual(set(result["guaranteed"]), set.intersection(*worlds))
                self.assertEqual(set(result["possible"]), set.union(*worlds))

    def test_second_rank_against_exhaustive_assignments(self):
        intervals = {str(i): dict(lower=i//2, upper=i//2+1, lower_strict=False, upper_strict=False) for i in range(11)}
        for direction in ("lower", "higher"):
            worlds = []
            for assignment in itertools.product(*[(v["lower"], v["upper"]) for v in intervals.values()]):
                boundary = sorted(assignment, reverse=direction == "higher")[1]
                worlds.append({str(i) for i,v in enumerate(assignment) if v >= boundary} if direction == "higher"
                              else {str(i) for i,v in enumerate(assignment) if v <= boundary})
            result = ranked_decile(intervals, direction)
            self.assertEqual(result["nominal_top_count"], 2)
            self.assertEqual(set(result["guaranteed"]), set.intersection(*worlds))
            self.assertEqual(set(result["possible"]), set.union(*worlds))

    def test_conflicting_values_not_averaged(self):
        interval, reason = resolve_interval([measurement(1), measurement(2)])
        self.assertIsNone(interval)
        self.assertEqual(reason, "conflicting_exact_values")

    def test_bounds_intersect_and_conflicts_quarantined(self):
        interval, reason = resolve_interval([measurement(1, ">"), measurement(3, "<=")])
        self.assertIsNone(reason)
        self.assertEqual(interval, dict(lower=1, upper=3, lower_strict=True, upper_strict=False))
        self.assertIsNone(resolve_interval([measurement(3, ">"), measurement(3, "<=")])[0])
        self.assertIsNone(resolve_interval([measurement(3), measurement(3, "<")])[0])

    def test_unit_conversion_and_logged_direction(self):
        r = dict(unit="μM", value_kind="numeric", relation=">", numeric_value="10")
        self.assertEqual(numeric_record(r), dict(value=10000., relation=">", unit="nM"))
        r.update(unit="pIC50", numeric_value="7")
        self.assertEqual(numeric_record(r), dict(value=100., relation="<", unit="nM"))
        r.update(unit="unknown")
        self.assertIsNone(numeric_record(r))


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.ep = Episode(self.data)

    def test_initial_blinding(self):
        text = canonical(self.ep.observation())
        for hidden in ("SECRET", "123456789", "canonical_numeric", "certified_joint", "source_url"):
            self.assertNotIn(hidden, text)
        self.assertEqual(self.ep.observation()["available_modes"], ["potency", "endpoint"])
        self.assertNotIn("available_choices", self.ep.observation())

    def test_two_modes_share_budget_and_reveal_only_chosen_result(self):
        result = assay_potency(self.ep, "n99")
        self.assertEqual(result["assay_cost"], 1)
        self.assertEqual(self.ep.assays_used, 2)
        self.assertFalse(self.ep.evaluate()["joint_success"])
        result = assay_endpoint(self.ep, "n99")
        self.assertEqual(self.ep.assays_used, 3)
        self.assertEqual(len(result["observation"]["endpoint_history"]), 1)
        score = self.ep.evaluate()
        self.assertTrue(score["joint_success"])
        self.assertEqual(score["joint_recall_percent"], 10.)
        self.assertEqual(self.ep.stage, "mode")
        self.assertIsNone(self.ep.terminal)  # No first-hit stop.

    def test_both_orders_for_start_and_new_compound(self):
        assay_endpoint(self.ep, "n0")
        self.assertEqual(self.ep.assays_used, 2)
        assay_potency(self.ep, "n99")
        assay_endpoint(self.ep, "n99")
        self.assertEqual(self.ep.assays_used, 4)

    def test_endpoint_requires_prior_potency(self):
        act(self.ep, "choose_mode", mode="endpoint")
        before = self.ep.state()
        with self.assertRaises(InvalidAction):
            act(self.ep, "assay_endpoint", compound_id=self.ep.to_id["n99"], endpoint_id="E001")
        self.assertEqual(before, self.ep.state())

    def test_missing_endpoint_request_is_not_charged(self):
        act(self.ep, "choose_mode", mode="endpoint")
        before = self.ep.state()
        with self.assertRaises(InvalidAction):
            act(self.ep, "assay_endpoint", compound_id=self.ep.to_id["n0"], endpoint_id="E002")
        self.assertEqual(before, self.ep.state())

    def test_duplicate_endpoint_not_charged(self):
        assay_endpoint(self.ep, "n0")
        assay_potency(self.ep, "n1")  # Another eligible endpoint keeps this mode available.
        act(self.ep, "choose_mode", mode="endpoint")
        before = self.ep.state()
        with self.assertRaises(InvalidAction):
            act(self.ep, "assay_endpoint", compound_id=self.ep.to_id["n0"], endpoint_id="E001")
        self.assertEqual(self.ep.state(), before)

    def test_all_choices_without_cap_and_no_display_unlock(self):
        act(self.ep, "choose_mode", mode="potency")
        act(self.ep, "branch", branch_compound_id=self.ep.to_id["n0"], exact_jumps=1)
        self.assertEqual(len(self.ep.observation()["available_choices"]), 99)
        self.assertEqual(len(self.ep.measured), 1)
        with self.assertRaises(InvalidAction):
            act(self.ep, "branch", branch_compound_id=self.ep.to_id["n99"], exact_jumps=1)
        self.assertNotIn("n99", self.ep.measured)

    def test_exact_two_jump_path_does_not_measure_intermediate(self):
        self.data["edges"] = [dict(source=f"n{i}", target=f"n{i+1}") for i in range(99)]
        ep = Episode(self.data)
        act(ep, "choose_mode", mode="potency")
        act(ep, "branch", branch_compound_id=ep.to_id["n0"], exact_jumps=2)
        self.assertEqual(ep.observation()["available_choices"], [dict(compound_id=ep.to_id["n2"], smiles="structure-2")])
        act(ep, "assay_potency", compound_id=ep.to_id["n2"])
        self.assertEqual(ep.measured, ["n0", "n2"])

    def test_invalid_bool_extra_fields_and_repeated_potency(self):
        before = self.ep.state()
        for action in [dict(action="choose_mode", mode="potency", rationale="Choose.", secret="x"),
                       dict(action="branch", branch_compound_id=True, exact_jumps=1, rationale="Choose.")]:
            with self.assertRaises(InvalidAction):
                self.ep.step(action)
            self.assertEqual(before, self.ep.state())
        assay_potency(self.ep, "n1")
        act(self.ep, "choose_mode", mode="potency")
        act(self.ep, "branch", branch_compound_id=self.ep.to_id["n0"], exact_jumps=1)
        before = self.ep.state()
        with self.assertRaises(InvalidAction):
            act(self.ep, "assay_potency", compound_id=self.ep.to_id["n1"])
        self.assertEqual(before, self.ep.state())

    def test_budget_and_stop(self):
        ep = Episode(self.data, budget=2)
        assay_endpoint(ep, "n0")
        self.assertEqual(ep.terminal, "budget_exhausted")
        with self.assertRaises(InvalidAction):
            act(ep, "choose_mode", mode="potency")
        act(self.ep, "stop")
        self.assertEqual(self.ep.terminal, "model_stop")

    def test_idempotency_revision_and_replay(self):
        action = dict(action="choose_mode", mode="endpoint", rationale="Choose an assay.")
        first = self.ep.step(action, request_id="request-1", expected_revision=0)
        snapshot = self.ep.state()
        self.assertEqual(first, self.ep.step(action, request_id="request-1", expected_revision=0))
        self.assertEqual(snapshot, self.ep.state())
        action2 = dict(action="assay_endpoint", compound_id=self.ep.to_id["n0"], endpoint_id="E001", rationale="Measure solubility.")
        with self.assertRaises(InvalidAction):
            self.ep.step(action2, expected_revision=0)
        result = self.ep.step(action2, request_id="request-2", expected_revision=1)
        restored = Episode.restore(self.data, json.loads(canonical(self.ep.state())))
        self.assertEqual(restored.observation(), self.ep.observation())
        self.assertEqual(restored.evaluate(), self.ep.evaluate())
        self.assertEqual(restored.step(action2, request_id="request-2"), result)
        self.assertEqual(restored.assays_used, 2)
        with self.assertRaises(InvalidAction):
            restored.step(action, request_id="request-2")

    def test_null_and_ambiguous_reward_are_none(self):
        self.data["secondary_objectives"][0]["direction"] = "lower"
        ep = Episode(self.data)
        self.assertEqual(ep.evaluate()["joint_objective_status"], "empty_certified")
        self.assertIsNone(ep.evaluate()["reward"])
        self.data["secondary_objectives"][0]["direction"] = "higher"
        self.data["endpoints"]["E001"]["measurements"] = {f"n{i}": [measurement(10, ">")] for i in range(100)}
        ep = Episode(self.data)
        self.assertEqual(ep.evaluate()["joint_objective_status"], "censoring_unresolved")
        self.assertIsNone(ep.evaluate()["joint_recall_percent"])

    def test_censored_joint_can_be_recovered(self):
        self.data["endpoints"]["E001"]["measurements"]["n99"] = [measurement(200, ">")]
        ep = Episode(self.data)
        assay_potency(ep, "n99")
        result = assay_endpoint(ep, "n99")
        self.assertEqual(result["result"]["measurements"][0]["relation"], ">")
        self.assertTrue(ep.evaluate()["joint_success"])

    def test_paired_world_blinding_and_positive_control(self):
        variant = copy.deepcopy(self.data)
        for node in variant["nodes"][1:]:
            node["measurement"]["p_activity"] += 10
        for records in variant["endpoints"]["E001"]["measurements"].values():
            records[0]["canonical_numeric"]["value"] *= -1
            records[0]["raw_value"] = "HIDDEN-CANARY"
        a, b = Episode(self.data), Episode(variant)
        self.assertNotEqual(a.evaluate()["joint_objective_status"], b.evaluate()["joint_objective_status"])
        self.assertEqual(a.observation(), b.observation())
        self.assertNotEqual(dict(a.observation(), leak=a.evaluate()), dict(b.observation(), leak=b.evaluate()))
        for ep in (a, b):
            act(ep, "choose_mode", mode="potency")
            act(ep, "branch", branch_compound_id=ep.to_id["n0"], exact_jumps=1)
        self.assertEqual(a.observation(), b.observation())
        act(a, "assay_potency", compound_id=a.to_id["n99"])
        act(b, "assay_potency", compound_id=b.to_id["n99"])
        self.assertNotEqual(a.observation(), b.observation())  # Purchased result changes.

    def test_restore_rejects_modified_environment(self):
        altered = copy.deepcopy(self.data)
        altered["nodes"][1]["measurement"]["p_activity"] += 1
        with self.assertRaises(ValueError):
            Episode.restore(altered, self.ep.state())

    def test_invalid_primary_bounds_rejected(self):
        self.data["nodes"][0]["measurement"]["p_activity_upper"] = 0
        with self.assertRaises(ValueError):
            Episode(self.data)

    def test_parser_rejects_duplicates_nonfinite_and_extra_objects(self):
        for text in ['{"action":"stop","action":"branch"}', '{"value":NaN}', '{} {}', '[]']:
            with self.assertRaises(InvalidAction):
                parse(text)

    def test_file_cli_and_persistent_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root/"env.json", self.data)
            base = [sys.executable, "-m", "multienv"]
            flags = ["--environment", str(root/"env.json"), "--state", str(root/"state.json"), "--output", str(root/"obs.json")]
            subprocess.run(base+["init"]+flags, check=True, capture_output=True)
            save(root/"action.json", dict(action="stop", rationale="Stop this episode."))
            subprocess.run(base+["step"]+flags+["--action", str(root/"action.json"), "--request-id", "stop"], check=True, capture_output=True)
            subprocess.run(base+["evaluate"]+flags, check=True, capture_output=True)
            self.assertEqual(json.loads((root/"obs.json").read_text())["termination_reason"], "model_stop")

    def test_concurrent_cli_requests_do_not_lose_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save(root/"env.json", self.data)
            flags = ["--environment", str(root/"env.json"), "--state", str(root/"state.json")]
            base = [sys.executable, "-m", "multienv"]
            subprocess.run(base+["init"]+flags+["--output", str(root/"initial.json")], check=True, capture_output=True)
            save(root/"action.json", dict(action="choose_mode", mode="endpoint", rationale="Inspect the endpoint options."))
            workers = [subprocess.Popen(base+["step"]+flags+["--action", str(root/"action.json"),
                "--output", str(root/f"result-{i}.json"), "--expected-revision", "0", "--request-id", f"request-{i}"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE) for i in range(2)]
            for worker in workers:
                _, error = worker.communicate(timeout=10)
                self.assertEqual(worker.returncode, 0, error.decode())
            results = [json.loads((root/f"result-{i}.json").read_text()) for i in range(2)]
            self.assertEqual(sum("error" in r for r in results), 1)
            self.assertEqual(len(json.loads((root/"state.json").read_text())["events"]), 1)


if __name__ == "__main__":
    unittest.main()
