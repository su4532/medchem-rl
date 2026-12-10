"""Regression checks for the fresh Figure 7 action and retry protocol."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.error import HTTPError
import unittest

from leakage_ablations.figure7_batch import BatchEpisode, OfflineFixture, exchange, play, read
from leakage_ablations.test_figure7_live import fixture


class Figure7BatchTests(unittest.TestCase):
    def test_accepts_numeric_strings_but_rejects_conflicting_branch(self):
        episode = BatchEpisode(fixture(), "real", 1)
        episode.apply({"branch_id": "1", "distance": "2"})
        with self.assertRaises(ValueError):
            episode.apply({"branch_id": 2, "distance": 2, "compound_id": "3"})
        self.assertEqual(episode.measured, ["a"])
        episode.apply({"branch_id": "1", "distance": "2", "compound_id": "3"})
        self.assertEqual(episode.measured, ["a", "c"])

    def test_proxy_retry_has_a_separate_delivery_and_replays(self):
        sends = []

        def send(*args):
            sends.append(args)
            if len(sends) == 1:
                raise HTTPError("https://example.test", 502, "fixture proxy", {}, None)
            return {"text": '{"compound_id":2}'}

        connector = SimpleNamespace(prepare=lambda msg: (msg, None), send=send)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            reply, error = exchange(folder, "turn-001-action-1", ["input"], connector,
                                    retry_interrupted=False, pause=lambda _: None)
            self.assertIsNone(error)
            self.assertEqual(read(folder / "turn-001-action-1-delivery-01.error.json")["http_status"], 502)
            self.assertEqual(exchange(folder, "turn-001-action-1", ["input"], connector,
                                      retry_interrupted=False), (reply, None))
            self.assertEqual(len(sends), 2)

    def test_resume_timeout_requires_explicit_authorization(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            connector = SimpleNamespace(prepare=lambda msg: (msg, None))

            def timeout(*args):
                raise TimeoutError

            connector.send = timeout
            args = (folder, "turn-001-action-1", ["input"], connector)
            self.assertEqual(exchange(*args, retry_interrupted=False)[1]["status"], "transport_interrupted")
            connector.send = lambda *args: {"text": "saved"}
            self.assertEqual(exchange(*args, retry_interrupted=False)[1]["status"], "transport_interrupted")
            self.assertEqual(exchange(*args, retry_interrupted=True), ({"text": "saved"}, None))
            self.assertEqual(exchange(*args, retry_interrupted=False), ({"text": "saved"}, None))

    def test_smoke_reuses_actions_and_shuffled_trajectory_scores_twice(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            offline = OfflineFixture()
            self.assertEqual(play(fixture(), "shuffled", 4, offline, folder, smoke=True)["status"], "smoke_passed")
            result = play(fixture(), "shuffled", 4, offline, folder)
            self.assertEqual(len(list(folder.glob("*.receipt.json"))), 4)
            self.assertEqual(result["assays_used"], 3)
            self.assertEqual(set(result["scores"]), {"shuffled_world", "misleading_feedback"})
