from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError

from leakage_ablations.assay_requests import REQUEST_SCHEMA, SYSTEM
from leakage_ablations.assay_run import Inkling, Qwen, run


QUESTION = [
    {"role": "system", "content": SYSTEM},
    {"role": "user", "content": json.dumps(
        {"target": "Tyrosine-protein kinase BTK", "endpoint": "IC50", "smiles": "CCO"}, sort_keys=True)},
]
BUNDLE = {"schema": REQUEST_SCHEMA, "sample_sha256": "fixture", "requests": {"q00001": QUESTION}}
ANSWER = '{"p_activity": 7}'


class AssayRunTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_qwen_http_body_raw_receipt_and_resume(self):
        class Reply:
            headers = {"x-request-id": "fixture-request"}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({"choices": [{
                    "finish_reason": "stop", "message": {"content": ANSWER},
                }]}).encode()

        seen = []

        def open_request(request, timeout):
            seen.append(json.loads(request.data))
            return Reply()

        qwen = Qwen("fixture-qwen", "https://example.test/v1/chat/completions",
                    "fixture-secret", SimpleNamespace(open=open_request), max_tokens=16384)
        self.assertEqual(run(BUNDLE, qwen, self.root, 1), {"q00001": ANSWER})
        self.assertEqual(run(BUNDLE, qwen, self.root, 1), {"q00001": ANSWER})
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]["messages"], QUESTION)
        self.assertEqual(seen[0]["max_tokens"], 16384)
        receipt = (self.root / "q00001.receipt.json").read_text()
        self.assertIn("fixture-request", receipt)
        self.assertEqual(json.loads(receipt)["response"]["finish_reason"], "stop")
        self.assertNotIn("fixture-secret", receipt)
        self.assertNotIn("tools", seen[0])

    def test_inkling_sampling_input_and_raw_tokens(self):
        from array import array

        @dataclass
        class Sequence:
            tokens: array
            stop_reason: str
            logprobs: array

        class Messages:
            def __init__(self, values):
                self.values = values

            from_openai_chat_dicts = classmethod(lambda cls, values: cls(values))
            from_messages = from_openai_chat_dicts

            def to_openai_chat_dicts(self):
                return self.values

        def sample(**kwargs):
            self.assertEqual(kwargs["prompt"].to_ints(), [11, 12])
            self.assertEqual(kwargs["num_samples"], 1)
            return SimpleNamespace(result=lambda timeout: SimpleNamespace(
                sequences=[Sequence(array("i", [13, 14]), "stop",
                                    array("d", [-0.5, float("-inf")]))]))

        parser = SimpleNamespace(parse_tokens=lambda tokens: SimpleNamespace(
            messages=[{"role": "assistant", "content": ANSWER}]))
        inkling = Inkling.__new__(Inkling)
        inkling.max_tokens = 4096
        inkling.timeout = 120
        inkling.chat = SimpleNamespace(MessageList=Messages)
        inkling.renderer = SimpleNamespace(
            render_for_completion=lambda native: (native.values, parser),
            stop=lambda: [99],
            tokenizer=SimpleNamespace(decode=lambda ids: " ".join(item["content"] for item in QUESTION)),
        )
        inkling.convert_prompt = lambda spans: SimpleNamespace(to_ints=lambda: [11, 12])
        inkling.tinker = SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(model_dump=lambda mode: kw))
        inkling.client = SimpleNamespace(sample=sample)
        self.assertEqual(run(BUNDLE, inkling, self.root, 1), {"q00001": ANSWER})
        receipt = json.loads((self.root / "q00001.receipt.json").read_text())
        self.assertEqual(receipt["response"]["sequences"][0]["tokens"], [13, 14])
        self.assertEqual(receipt["response"]["sequences"][0]["logprobs"],
                         [-0.5, {"nonfinite_float": "-inf"}])

    def test_interrupted_send_is_not_repeated(self):
        def fail(*args):
            raise TimeoutError

        connector = SimpleNamespace(prepare=lambda messages: (messages, None), send=fail)
        with self.assertRaises(TimeoutError):
            run(BUNDLE, connector, self.root, 1)
        with self.assertRaisesRegex(RuntimeError, "Unresolved attempt"):
            run(BUNDLE, connector, self.root, 1)

    def test_skip_unresolved_preserves_prior_attempts_and_continues(self):
        calls = []

        def send(wire, prepared):
            calls.append(wire)
            if len(calls) == 1:
                raise TimeoutError
            return {"text": ANSWER}

        connector = SimpleNamespace(prepare=lambda messages: (messages, None), send=send)
        with self.assertRaises(TimeoutError):
            run(BUNDLE, connector, self.root, 1)
        expanded = {**BUNDLE, "requests": {**BUNDLE["requests"], "q00002": QUESTION}}
        self.assertEqual(run(expanded, connector, self.root, 2, skip_unresolved=True),
                         {"q00002": ANSWER})
        self.assertEqual(len(calls), 2)
        self.assertTrue((self.root / "q00001.timeout.json").is_file())
        self.assertFalse((self.root / "q00001.receipt.json").exists())

    def test_proxy_error_is_logged_then_next_question_runs(self):
        calls = []

        def send(wire, prepared):
            calls.append(wire)
            if len(calls) == 1:
                raise HTTPError("https://example.test", 502, "Proxy Error", {}, None)
            return {"text": ANSWER}

        connector = SimpleNamespace(prepare=lambda messages: (messages, None), send=send)
        expanded = {**BUNDLE, "requests": {**BUNDLE["requests"], "q00002": QUESTION}}
        for _ in range(2):
            self.assertEqual(run(expanded, connector, self.root, 2, skip_unresolved=True),
                             {"q00002": ANSWER})
        self.assertEqual(len(calls), 2)
        self.assertEqual(json.loads((self.root / "q00001.http-error.json").read_bytes())["http_status"], 502)
