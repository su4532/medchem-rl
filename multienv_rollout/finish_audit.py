"""Complete the v2 negative wire checks from its four saved SDK generations.

The original audit's instruction-mutation selector matched an additional-tools
item carrying a role but no content. Preserve those requests and source hashes;
this checker uses typed message selection and performs no new SDK/model calls.
"""
import argparse
import copy
import json
from pathlib import Path

from multienv.data import digest, save
from . import protocol
from .run import check_sources


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    out = p.parse_args().output.resolve()
    check_sources(out)
    reports = []
    for directory in sorted((out / "offline-audit").glob("case-*")):
        public = json.loads((directory / "public.json").read_text())
        original = json.loads((directory / "sdk-wire-request.json").read_text())
        wire = json.loads((directory / "upstream-wire-request.json").read_text())
        response = json.loads((directory / "response.json").read_text())
        validation = json.loads((directory / "cache-validation.json").read_text())
        assert digest(directory / "upstream-response.sse") == validation["upstream_response_sha256"]
        assert wire == protocol.transform(original, public, protocol.MODEL, protocol.EFFORT)
        assert all(s not in json.dumps(wire) for s in ("AGENTS.md", "OFFLINE_PRIVATE_REASONING_CANARY", "certified_joint_node_ids"))
        messages = [x for x in wire["input"] if x.get("type") == "message"]
        assert "".join(x["content"][0]["text"] for x in messages[1:]) == protocol.render_input(public)
        assert wire["model"] == protocol.MODEL and wire["reasoning"]["effort"] == "low"
        protocol.decode_calls(response["calls"])
        for change in ("model", "effort", "continuation", "reasoning", "instructions", "tools"):
            bad = copy.deepcopy(original)
            if change == "model": bad["model"] = "incorrect-model"
            elif change == "effort": bad["reasoning"]["effort"] = "high"
            elif change == "continuation": bad["previous_response_id"] = "previous"
            elif change == "reasoning": bad["input"].append(dict(type="reasoning", encrypted_content="PRIVATE"))
            elif change == "tools": bad["tools"] = [dict(name="shell")]
            else: next(x for x in bad["input"] if x.get("type") == "message" and x.get("role") == "developer")["content"][0]["text"] += " AGENTS"
            try:
                protocol.transform(bad, public, protocol.MODEL, protocol.EFFORT)
            except ValueError:
                pass
            else:
                raise AssertionError(change)
        reports.append(dict(stage=public["stage"], thread_id=response["thread_id"]))
    assert len(reports) == 4 and len({r["thread_id"] for r in reports}) == 4
    report = dict(status="PASS", live_inference_calls=0, official_sdk_generations=4, stages=reports,
        configuration_sha256=digest(out / "configuration.json"),
        checker_sha256=digest(__file__),
        completion_note="Four SDK generations and immutable response evidence preserved; completed negative checks with typed-message selector after original audit selector error.",
        checks=["Model/low effort", "All four stage-native tools", "Fresh isolated persistent threads",
                "No inherited instructions or prior reasoning", "Exact public content", "24 adversarial wire mutations rejected"])
    save(out / "offline-audit/audit.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
