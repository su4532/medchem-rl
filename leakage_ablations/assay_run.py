"""Send prepared Figure 4 requests and retain per-question inference receipts."""

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
import json
import math
import os
from pathlib import Path
import re
from time import monotonic
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from leakage_ablations.assay_requests import (
    CONTEXT_SYSTEM, FIGURE4_CONTEXT_BY_STRUCTURE, FIGURE4_CONTEXT_SCHEMA, FIGURE4_FOLLOWUP_VIEWS,
    FIGURE4_SCHEMA, FIGURE4_VIEWS, FIGURE5_SCHEMA, PILOT_TARGETS, REQUEST_SCHEMA, SYSTEM,
)


INKLING_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def receipt_value(value):
    """Convert SDK arrays and scalars without discarding response evidence."""
    if is_dataclass(value):
        return receipt_value(asdict(value))
    if callable(getattr(value, "model_dump", None)):
        return receipt_value(value.model_dump(mode="python"))
    if isinstance(value, dict):
        return {key: receipt_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [receipt_value(item) for item in value]
    if callable(getattr(value, "tolist", None)):
        return receipt_value(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": repr(value)}
    return value


def public_messages(messages, *, paper=False, targets=FIGURE4_VIEWS):
    if not isinstance(messages, list) or len(messages) != 2:
        raise ValueError("Expected two public messages")
    system, user = messages
    if system != {"role": "system", "content": SYSTEM}:
        raise ValueError("Unexpected system message")
    if set(user) != {"role", "content"} or user["role"] != "user":
        raise ValueError("Unexpected user message envelope")
    content = json.loads(user["content"])
    if (
        set(content) != {"target", "endpoint", "smiles"}
        or not isinstance(content["target"], str)
        or not isinstance(content["endpoint"], str)
        or (
            (content["target"] not in targets or targets[content["target"]] != content["endpoint"]) if paper else
            (content["target"] not in PILOT_TARGETS
             or content["endpoint"] not in {"IC50", "Ki", "Kd", "EC50"})
        )
        or not isinstance(content["smiles"], str)
        or not content["smiles"]
        or any(char.isspace() for char in content["smiles"])
        or json.dumps(content, sort_keys=True, ensure_ascii=not paper) != user["content"]
        or (paper and not re.fullmatch(r"[A-Za-z0-9+@=#$%().\[\]/\\*:\-]+", content["smiles"]))
    ):
        raise ValueError("Unexpected public question fields")
    return messages


def context_messages(messages, *, targets=FIGURE4_VIEWS):
    if (not isinstance(messages, list) or len(messages) != 2
            or messages[0] != {"role": "system", "content": CONTEXT_SYSTEM}):
        raise ValueError("Unexpected no-structure system message")
    user = messages[1]
    if not isinstance(user, dict) or set(user) != {"role", "content"} or user["role"] != "user":
        raise ValueError("Unexpected no-structure user message")
    content = json.loads(user["content"])
    if (not isinstance(content, dict) or set(content) != {"target", "endpoint"}
            or not isinstance(content["target"], str)
            or content["target"] not in targets
            or content["endpoint"] != targets[content["target"]]
            or user["content"] != json.dumps(content, sort_keys=True, ensure_ascii=False)):
        raise ValueError("No-structure requests must contain only the pinned target and endpoint")
    return messages


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Qwen:
    def __init__(self, model, endpoint, api_key, opener=None, *, max_tokens=4096, timeout=120):
        parsed = urlsplit(endpoint)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password
                or parsed.query or parsed.fragment):
            raise ValueError("Qwen requires an HTTPS endpoint without credentials or query parameters")
        self.model = model
        self.endpoint = endpoint
        self.api_key = api_key
        self.opener = opener or build_opener(NoRedirect())
        self.max_tokens = max_tokens
        self.timeout = timeout

    def prepare(self, messages):
        return {
            "model": self.model, "messages": messages, "temperature": 1.0,
            "max_tokens": self.max_tokens, "stream": False,
        }, None

    def send(self, wire, _):
        request = Request(self.endpoint, data=json.dumps(wire).encode("utf-8"),
                          headers={"Content-Type": "application/json",
                                   "Authorization": f"Bearer {self.api_key}"})
        with self.opener.open(request, timeout=self.timeout) as response:
            body = response.read().decode("utf-8", errors="replace").replace(self.api_key, "[redacted]")
            request_id = response.headers.get("x-request-id")
        finish_reason = None
        try:
            result = json.loads(body)
            choice = result["choices"][0]
            finish_reason = choice["finish_reason"]
            text = choice["message"]["content"] if finish_reason == "stop" else ""
        except (KeyError, IndexError, TypeError, ValueError):
            text = ""
        return {"text": text if isinstance(text, str) else "",
                "raw_body": body, "provider_request_id": request_id,
                "finish_reason": finish_reason}


class Inkling:
    model = INKLING_MODEL

    def __init__(self, api_key, *, max_tokens=4096, timeout=120, display_name="LeadOptBench Figure 4"):
        import tinker
        from tml_renderers import chat, renderers
        from tml_renderers.tinker import token_spans_to_tinker_model_input

        self.tinker = tinker
        self.chat = chat
        self.convert_prompt = token_spans_to_tinker_model_input
        self.renderer = renderers.Inkling2(effort=0.05)
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.client = None
        self.display_name = display_name

    def prepare(self, messages):
        native = self.chat.MessageList.from_openai_chat_dicts(messages)
        if native.to_openai_chat_dicts() != messages:
            raise ValueError("Inkling message conversion changed the question")
        spans, parser = self.renderer.render_for_completion(native)
        prompt = self.convert_prompt(spans)
        ids = prompt.to_ints()
        decoded = self.renderer.tokenizer.decode(ids)
        if any(item["content"] not in decoded for item in messages):
            raise ValueError("Inkling renderer dropped question content")
        params = self.tinker.SamplingParams(max_tokens=self.max_tokens, temperature=1.0,
                                            top_p=1.0, top_k=-1, stop=self.renderer.stop())
        return {
            "model": self.model, "messages": messages, "effort": 0.05,
            "input_ids": ids, "num_samples": 1,
            "sampling_params": params.model_dump(mode="json"),
        }, (prompt, params, parser)

    def send(self, wire, prepared):
        prompt, params, parser = prepared
        if self.client is None:
            service = self.tinker.ServiceClient(api_key=self.api_key, display_name=self.display_name)
            self.client = service.create_sampling_client(base_model=self.model).result(timeout=self.timeout)
        reply = self.client.sample(prompt=prompt, sampling_params=params,
                                   num_samples=wire["num_samples"]).result(timeout=self.timeout)
        sequence = reply.sequences[0]
        records = [receipt_value(item) for item in reply.sequences]
        try:
            parsed = parser.parse_tokens(sequence.tokens)
            native = self.chat.MessageList.from_messages(parsed.messages)
            answers = [msg["content"] for msg in native.to_openai_chat_dicts()
                       if msg.get("role") == "assistant" and isinstance(msg.get("content"), str)]
            text = answers[0] if len(answers) == 1 and sequence.stop_reason != "length" else ""
        except (ValueError, RuntimeError, TypeError):
            text = ""
        return {"text": text, "sequences": records}


def write_json(path, value):
    serialized = json.dumps(value, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(serialized)


def validated_jobs(bundle, limit):
    schema = bundle.get("schema")
    if limit < 1:
        raise ValueError("Expected a positive request limit")
    if schema == FIGURE5_SCHEMA:
        from leakage_ablations import figure5_requests

        figure5_requests.audit(bundle)
        return sorted(bundle["requests"].items())[:limit]
    structured = schema in FIGURE4_CONTEXT_BY_STRUCTURE
    context_only = schema in FIGURE4_CONTEXT_BY_STRUCTURE.values()
    targets = FIGURE4_VIEWS if schema in {FIGURE4_SCHEMA, FIGURE4_CONTEXT_SCHEMA} else FIGURE4_FOLLOWUP_VIEWS
    if schema == REQUEST_SCHEMA:
        validate = public_messages
    elif structured:
        validate = lambda messages: public_messages(messages, paper=True, targets=targets)
    elif context_only:
        validate = lambda messages: context_messages(messages, targets=targets)
    else:
        from leakage_ablations import compound_recall
        if schema != compound_recall.SCHEMA:
            raise ValueError("Unknown request bundle schema")
        validate = compound_recall.public_messages
    jobs = list(sorted(bundle["requests"].items()))
    if not jobs:
        raise ValueError("Request bundle is empty")
    paper = structured or context_only
    for sample_id, messages in jobs if paper else jobs[:limit]:
        if not re.fullmatch(r"q\d{5}", sample_id):
            raise ValueError("Invalid sample ID")
        validate(messages)
    if paper:
        counts = Counter(json.loads(messages[1]["content"])["target"] for _, messages in jobs)
        if counts != {target: 10 for target in targets}:
            raise ValueError("Expected 10 questions per paper target")
        if structured and len({messages[1]["content"] for _, messages in jobs}) != len(jobs):
            raise ValueError("Duplicate target, endpoint, and structure in paper sample")
    return jobs[:limit]


def run(bundle, connector, output, limit, *, skip_unresolved=False, progress=None):
    jobs = validated_jobs(bundle, limit)

    output.mkdir(parents=True, exist_ok=True)
    replies = {}
    for sample_id, messages in jobs:
        wire, prepared = connector.prepare(messages)
        intent = {"sample_sha256": bundle["sample_sha256"], "request": wire,
                  "endpoint": getattr(connector, "endpoint", None)}
        request_path = output / f"{sample_id}.request.json"
        receipt_path = output / f"{sample_id}.receipt.json"
        if request_path.exists():
            if json.loads(request_path.read_text(encoding="utf-8")) != intent:
                raise ValueError(f"Request changed on resume: {sample_id}")
            if not receipt_path.exists():
                if skip_unresolved:
                    if progress:
                        progress(f"{sample_id}: skipped unresolved attempt")
                    continue
                raise RuntimeError(f"Unresolved attempt for {sample_id}. Review before retrying.")
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        else:
            if receipt_path.exists():
                raise RuntimeError(f"Receipt has no matching request: {sample_id}")
            write_json(request_path, intent)
            start = monotonic()
            if progress:
                progress(f"{sample_id}: sending")
            try:
                reply = connector.send(wire, prepared)
            except TimeoutError:
                write_json(output / f"{sample_id}.timeout.json", {
                    "status": "unresolved_timeout", "elapsed_seconds": monotonic() - start,
                })
                if not skip_unresolved:
                    raise
                if progress:
                    progress(f"{sample_id}: timed out; proceeding to the next question")
                continue
            except Exception as exc:
                sdk_error = getattr(getattr(connector, "tinker", None), "APIStatusError", None)
                if isinstance(exc, HTTPError):
                    status = exc.code
                    exc.close()
                elif sdk_error is not None and isinstance(exc, sdk_error):
                    status = exc.status_code
                else:
                    raise
                if not skip_unresolved or status not in {429, 500, 502, 503, 504}:
                    raise
                write_json(output / f"{sample_id}.http-error.json", {
                    "status": "unresolved_http_error", "http_status": status,
                    "elapsed_seconds": monotonic() - start,
                })
                if progress:
                    progress(f"{sample_id}: HTTP {status}; proceeding to the next question")
                continue
            receipt = {"elapsed_seconds": monotonic() - start, "response": reply}
            temporary = output / f"{sample_id}.receipt.tmp"
            write_json(temporary, receipt)
            temporary.replace(receipt_path)
            if progress:
                progress(f"{sample_id}: saved reply")
        replies[sample_id] = receipt["response"]["text"]
    return replies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("qwen", "inkling"), required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--qwen-max-tokens", type=int, default=4096)
    parser.add_argument("--qwen-timeout", type=int, default=120)
    parser.add_argument("--inkling-max-tokens", type=int, default=4096)
    parser.add_argument("--inkling-timeout", type=int, default=120)
    parser.add_argument("--skip-unresolved", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.qwen_max_tokens < 1 or args.qwen_timeout < 1:
        parser.error("Qwen token limit and timeout must be positive")
    if args.inkling_max_tokens < 1 or args.inkling_timeout < 1:
        parser.error("Inkling token limit and timeout must be positive")
    if args.provider == "qwen":
        names = ("QWEN_MODEL", "QWEN_ENDPOINT") if args.audit_only else (
            "QWEN_MODEL", "QWEN_ENDPOINT", "QWEN_API_KEY")
    else:
        names = () if args.audit_only else ("TINKER_API_KEY",)
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        parser.error("Set the required environment variables: " + ", ".join(missing))
    bundle = json.loads(args.requests.read_text(encoding="utf-8"))
    if args.provider == "qwen":
        connector = Qwen(os.environ["QWEN_MODEL"], os.environ["QWEN_ENDPOINT"],
                         None if args.audit_only else os.environ["QWEN_API_KEY"],
                         max_tokens=args.qwen_max_tokens, timeout=args.qwen_timeout)
    else:
        figure = 5 if bundle.get("schema") == FIGURE5_SCHEMA else 4
        connector = Inkling(None if args.audit_only else os.environ["TINKER_API_KEY"],
                            max_tokens=args.inkling_max_tokens, timeout=args.inkling_timeout,
                            display_name=f"LeadOptBench Figure {figure}")
    if args.audit_only:
        wires = {}
        for sample_id, messages in validated_jobs(bundle, args.limit):
            wires[sample_id], _ = connector.prepare(messages)
        if args.output.exists():
            if json.loads(args.output.read_text(encoding="utf-8")) != wires:
                raise ValueError("Existing audit differs from current requests or settings")
        else:
            write_json(args.output, wires)
        return
    replies = run(bundle, connector, args.output, args.limit,
                  skip_unresolved=args.skip_unresolved,
                  progress=lambda message: print(message, flush=True))
    response_path = args.output / f"raw-text-{len(replies)}.json"
    if response_path.exists():
        if json.loads(response_path.read_text(encoding="utf-8")) != replies:
            raise ValueError("Exported response text differs from receipts")
    else:
        write_json(response_path, replies)
    print(f"Exported {len(replies)} replies to {response_path}", flush=True)


if __name__ == "__main__":
    main()
