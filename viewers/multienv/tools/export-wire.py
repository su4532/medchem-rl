"""Export recorded request bodies and provider output for the trajectory viewer.

Request files are copied byte-for-byte and checked against forwarding receipts.
Provider final responses are extracted from recorded SSE, not reconstructed
from decoded actions. Internal reasoning payloads are omitted and labeled.
"""
import argparse
import copy
import hashlib
import json
import shutil
import zipfile
from pathlib import Path


RUNS = {
    "irak4-50": "multienv-astra-low-20261201-irak4-efflux-50pct",
    "irak4-10": "multienv-astra-low-20261130-irak4-efflux",
    "menin-10": "multienv-astra-light-20261130-menin-v2",
}
NOTE = "Internal reasoning payload omitted; visible model output is preserved."


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def redact(value):
    if isinstance(value, dict):
        if value.get("type") == "reasoning":
            return dict(type="reasoning", id=value.get("id"), omitted=True, note=NOTE)
        if str(value.get("type", "")).startswith("response.reasoning"):
            return dict(type="viewer.omitted_internal_reasoning", original_type=value["type"], note=NOTE)
        return {k: redact(v) for k, v in value.items() if k != "encrypted_content"}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def export(project, site):
    registry = json.loads((site / "runs.json").read_text())
    reports = []
    for row in registry["runs"]:
        source = project / "output" / RUNS[row["id"]]
        data = json.loads((site / row["data"]).read_text())
        destination = site / row["base"]
        call_index, original_files, modified_streams = [], [], 0
        for step in data["steps"]:
            step["wire_attempts"] = []
            if step["index"] == 0:
                continue
            directory = source / "decisions" / f"decision-{step['index']-1:03d}"
            transition = json.loads((directory / "transition.json").read_text())
            for attempt in sorted(directory.glob("attempt-*")):
                if not (attempt / "response.json").exists():
                    continue
                number = int(attempt.name.split("-")[-1])
                receipt = json.loads((attempt / "forwarding-receipt.json").read_text())
                validation = json.loads((attempt / "cache-validation.json").read_text())
                request_file, sdk_file, stream_file = [attempt / n for n in (
                    "upstream-wire-request.json", "sdk-wire-request.json", "upstream-response.sse")]
                assert digest(request_file) == receipt["upstream_request_sha256"]
                assert digest(sdk_file) == receipt["sdk_request_sha256"]
                assert digest(stream_file) == validation["upstream_response_sha256"]
                request = json.loads(request_file.read_text())
                assert not any(x.get("type") == "reasoning" for x in request["input"])
                events = []
                for line in stream_file.read_text().splitlines():
                    if line.startswith("data: "):
                        try:
                            events.append(json.loads(line[6:]))
                        except ValueError:
                            pass
                finals = [e["response"] for e in events if e.get("type") in (
                    "response.completed", "response.failed", "response.incomplete") and isinstance(e.get("response"), dict)]
                assert finals, "Missing recorded terminal provider response"
                response = finals[-1]
                visible = redact(response)
                omitted = sum(x.get("type") == "reasoning" for x in response.get("output", []))
                assert [x for x in visible.get("output", []) if x.get("type") != "reasoning"] == [
                    x for x in response.get("output", []) if x.get("type") != "reasoning"]
                path = destination / "wire-v2" / f"decision-{step['index']:03d}-attempt-{number}"
                path.mkdir(parents=True, exist_ok=True)
                for src, name in ((request_file, "request.json"), (sdk_file, "sdk-request.json"),
                                  (attempt / "response.json", "sdk-receipt.json")):
                    shutil.copyfile(src, path / name)
                    assert digest(src) == digest(path / name)
                write_json(path / "provider-response.json", visible)
                write_json(path / "output-items.json", visible.get("output", []))
                stream_changed = any(redact(e) != e for e in events)
                if not stream_changed:
                    shutil.copyfile(stream_file, path / "provider-stream.sse")
                    assert digest(stream_file) == digest(path / "provider-stream.sse")
                else:
                    modified_streams += 1
                    lines = []
                    for line in stream_file.read_text().splitlines(keepends=True):
                        if line.startswith("data: "):
                            try:
                                value = json.loads(line[6:])
                                filtered = redact(value)
                                if filtered != value:
                                    line = "data: " + json.dumps(filtered, ensure_ascii=False) + "\n"
                            except ValueError:
                                pass
                        lines.append(line)
                    (path / "provider-stream.redacted.sse").write_text("".join(lines))
                base = path.relative_to(site).as_posix() + "/"
                metadata = dict(decision=step["index"], attempt=number,
                    accepted=number == transition["attempt"], model=request["model"],
                    effort=request.get("reasoning", {}).get("effort"), request_url=base+"request.json",
                    sdk_request_url=base+"sdk-request.json", response_url=base+"provider-response.json",
                    output_url=base+"output-items.json", receipt_url=base+"sdk-receipt.json",
                    stream_url=base+("provider-stream.redacted.sse" if stream_changed else "provider-stream.sse"),
                    request_verbatim=True, stream_verbatim=not stream_changed, internal_reasoning_items_omitted=omitted,
                    request_sha256=digest(request_file), sdk_request_sha256=digest(sdk_file),
                    original_stream_sha256=digest(stream_file), exported_response_sha256=digest(path/"provider-response.json"),
                    input_message_roles=[x["role"] for x in request["input"] if x.get("type") == "message"],
                    input_item_types=[x.get("type") for x in request["input"]],
                    output_item_types=[x.get("type") for x in response.get("output", [])])
                step["wire_attempts"].append(metadata)
                call_index.append(metadata)
                original_files.extend(path.iterdir())
        write_json(destination / "model-io-index.json", dict(calls=call_index,
            scope="Recorded provider request bodies, final response objects extracted from SSE, output items, and SSE streams. Request and unchanged-stream bytes match original evidence hashes. Internal reasoning payloads are omitted and labeled.",
            new_model_calls=0))
        archive = destination / "model-io.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(destination / "model-io-index.json", "model-io-index.json")
            for file in original_files:
                z.write(file, file.relative_to(destination).as_posix())
            z.writestr("README.txt", """MODEL REQUESTS AND OUTPUTS

request.json: byte-identical body actually forwarded to the model provider, including instructions, ordered roles/messages, tool schemas and model parameters.
sdk-request.json: original SDK body before the harness transport transform; this is distinct from the forwarded provider request.
provider-response.json: recorded final response object extracted from response.completed in the provider SSE stream.
output-items.json: that response's output items, including exact native tool arguments and rationale text.
provider-stream.sse: original byte-identical recorded provider response stream.
provider-stream.redacted.sse: one explicitly labeled stream with internal reasoning payloads omitted. Its other visible output is retained.
sdk-receipt.json: the harness's decoded receipt, provided separately from original provider output.

The model used native tool calls, so its visible output is the function call and arguments, including the prospective rationale. No model text is invented or expanded. Provider-internal prompts are not available in these logs. Authentication headers are not part of these recorded request bodies.
""")
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
        target = destination / "data-wire-v2.json"
        write_json(target, data)
        row["data"] = target.relative_to(site).as_posix()
        row["downloads"].append("model-io.zip")
        reports.append(dict(run=row["id"], calls=len(call_index), original_request_bodies_verified=True,
            original_streams_verified=len(call_index)-modified_streams, reasoning_redacted_streams=modified_streams,
            all_visible_output_preserved=True, archive_bytes=archive.stat().st_size, new_model_calls=0))
    write_json(site / "runs-wire-v2.json", registry)
    write_json(site.parent / "wire-export-validation.json", dict(status="PASS", runs=reports, exporter_sha256=digest(Path(__file__))))
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--site", type=Path, required=True)
    args = p.parse_args()
    export(args.project.resolve(), args.site.resolve())
