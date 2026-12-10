import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from leakage_ablations.figure7_live import ActionFailure, Episode, OfflineFixture, audit, parse_action, play


def fixture():
    return {
        "target": "Synthetic fixture", "endpoint": "IC50", "budget": 3,
        "start_id": "a", "data": {
            "nodes": [{"id": node, "smiles": smiles, "measurement": {
                "p_activity": value, "relation": "=",
            }} for node, smiles, value in (("a", "C", 5), ("b", "CC", 9), ("c", "CCC", 7), ("d", "CCCC", 4))],
            "edges": [{"source": a, "target": b} for a, b in (("a", "b"), ("b", "c"), ("c", "d"))],
        },
    }


class Figure7LiveTests(unittest.TestCase):
    def test_hidden_labels_are_invariant_until_purchase(self):
        original = fixture()
        changed = copy.deepcopy(original)
        changed["data"]["nodes"][1]["measurement"]["p_activity"] = 1234
        first = Episode(original, "real", 0)
        second = Episode(changed, "real", 0)
        self.assertEqual(first.messages(), second.messages())
        branch = {"branch_id": 1, "distance": 1, "rationale": "Explore a nearby structure."}
        for episode in (first, second):
            episode.apply(branch)
        self.assertEqual(first.messages(), second.messages())
        for episode in (first, second):
            episode.apply({"compound_id": 2, "rationale": "Test a close analog."})
        self.assertNotEqual(first.messages(), second.messages())

    def test_intermediate_and_illegal_choices_do_not_use_budget(self):
        state = Episode(fixture(), "real", 0)
        state.apply({"branch_id": 1, "distance": 2, "rationale": "Explore a two-hop link."})
        public = json.loads(state.messages()[1]["content"])
        self.assertEqual(public["candidates"], [{"id": 3, "smiles": "CCC"}])
        with self.assertRaisesRegex(ValueError, "Illegal assay endpoint"):
            state.apply({"compound_id": 2, "rationale": "Test an intermediate."})
        self.assertEqual(len(state.measured), 1)
        state.apply({"compound_id": 3, "rationale": "Test the displayed endpoint."})
        self.assertEqual(state.measured, ["a", "c"])

    def test_audit_exercises_both_worlds_and_resume_uses_saved_calls(self):
        bundle = fixture()
        with TemporaryDirectory() as directory:
            path = Path(directory)
            result = audit(bundle, 23, path)
            self.assertEqual(result["real"]["assays_used"], 3)
            self.assertEqual(result["shuffled"]["assays_used"], 3)
            self.assertEqual(set(result["shuffled"]["scores"]), {"misleading_feedback", "shuffled_world"})
            fixture_connector = OfflineFixture()
            fixture_connector.send = lambda *args: self.fail("Resume must not resend")
            self.assertEqual(play(bundle, "real", 23, fixture_connector, path / "real"), result["real"])

    def test_parser_rejects_duplicate_fields(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_action('{"compound_id":2,"compound_id":3,"rationale":"Test."}')

    def test_renderer_audit_prepares_wire_without_sampling(self):
        rendered = []

        def render(messages):
            rendered.append(messages)
            return {"messages": messages, "input_ids": [1, 2, 3]}, None

        renderer = SimpleNamespace(
            prepare=render,
            send=lambda *args: self.fail("Offline renderer audit must not sample"),
        )
        with TemporaryDirectory() as directory:
            output = Path(directory)
            result = audit(fixture(), 23, output, renderer=renderer)
            self.assertEqual(result["real"]["assays_used"], 3)
            self.assertEqual(len(rendered), 8)
            wire = json.loads((output / "real/turn-01-attempt-1.request.json").read_text())
            self.assertEqual(wire["input_ids"], [1, 2, 3])

    def test_failed_assay_records_partial_budget_without_terminal_score(self):
        class InvalidAssay(OfflineFixture):
            def send(self, wire, prepared):
                if json.loads(wire["messages"][1]["content"])["stage"] == "assay":
                    return {"text": '{"compound_id":999,"rationale":"Try an invalid ID."}'}
                return super().send(wire, prepared)

        with TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(ActionFailure) as recorded:
                play(fixture(), "real", 23, InvalidAssay(), output)
            self.assertEqual(recorded.exception.record["assays_used"], 1)
            self.assertEqual(recorded.exception.record["turn"], 2)
            self.assertFalse((output / "result.json").exists())

    def test_explicit_format_recovery_reuses_rejected_receipts(self):
        class AlternateFormat(OfflineFixture):
            def send(self, wire, prepared):
                obs = json.loads(wire["messages"][1]["content"])
                if obs["stage"] == "assay":
                    return {"text": json.dumps({
                        "compound_id": str(obs["candidates"][0]["id"]),
                        "branch_id": obs["branch_id"], "distance": obs["distance"],
                        "rationale": "Test a displayed compound.",
                    })}
                return super().send(wire, prepared)

        with TemporaryDirectory() as directory:
            output = Path(directory)
            with self.assertRaises(ActionFailure):
                play(fixture(), "real", 23, AlternateFormat(), output)
            path = output / "turn-02-attempt-2.receipt.json"
            original_bytes = path.read_bytes()
            result = play(fixture(), "real", 23, AlternateFormat(), output,
                          recover_equivalent_actions=True)
            self.assertEqual(path.read_bytes(), original_bytes)
            recovery = json.loads((output / "turn-02-attempt-2.format-recovery.json").read_text())
            self.assertIsInstance(recovery["raw_action"]["compound_id"], str)
            self.assertEqual(recovery["normalized_action"]["compound_id"],
                             int(recovery["raw_action"]["compound_id"]))
            self.assertEqual(result["assays_used"], 3)

    def test_format_recovery_cannot_override_branch_or_legal_menu(self):
        state = Episode(fixture(), "real", 0)
        state.apply({"branch_id": 1, "distance": 1, "rationale": "Explore an adjacent node."})
        with self.assertRaisesRegex(ValueError, "disagree"):
            state.equivalent_assay_action({
                "branch_id": 1, "distance": 2, "compound_id": 2, "rationale": "Choose an endpoint.",
            })
        equivalent = state.equivalent_assay_action({"compound_id": "3", "rationale": "Choose an endpoint."})
        with self.assertRaisesRegex(ValueError, "Illegal assay endpoint"):
            state.apply(equivalent)
        self.assertEqual(state.measured, ["a"])

    def test_pause_and_resume_does_not_change_the_assay_budget(self):
        connector = OfflineFixture()
        with TemporaryDirectory() as directory:
            path = Path(directory)
            result = play(fixture(), "real", 23, connector, path, pause_after=1)
            self.assertEqual(result["status"], "paused_for_smoke")
            self.assertEqual(result["assay_budget_including_start"], 3)
            self.assertFalse((path / "result.json").exists())
            self.assertEqual(play(fixture(), "real", 23, connector, path)["assays_used"], 3)
