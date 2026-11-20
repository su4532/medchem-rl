"""Validate real tool transitions and replay; never calls an external model."""
import json
import subprocess
import sys
from pathlib import Path

from mimo_viewer import Episode, OUT, SOURCE, load_module, make_demo, read, sha, snapshot, state_hash


def main():
    results = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        results.append({"check": name, "passed": True})

    before = {v["path"]: sha(SOURCE / v["path"]) for v in read(OUT / "provenance.json")["files"]}
    demo = make_demo()
    steps = demo["steps"]
    check("12 recorded states, including reset and final", len(steps) == 12)
    check("Two deterministic passes at final; three judgments unscored", [i["status"] for i in steps[-1]["diagnostics"]["items"]] == ["pass", "pass", "not_run", "not_run", "not_run"])
    check("No inferred official reward", all(s["diagnostics"]["reward"] is None for s in steps))
    check("Initial task is incomplete", steps[0]["diagnostics"]["items"][0]["status"] == "fail")
    check("Weekend is rejected without mutation", steps[7]["observation"]["error"]["code"] == "WEEKEND_DATE_NOT_ALLOWED" and steps[7]["state_sha256"] == steps[6]["state_sha256"])
    check("Duplicate is rejected without mutation", steps[9]["observation"]["error"]["code"] == "DUPLICATE_INSPECTION_REFERENCE" and steps[9]["state_sha256"] == steps[8]["state_sha256"])
    check("Only the valid call mutates database rows", [s["index"] for s in steps if s["changes"]] == [8])
    check("Exactly one scheduled header added", len(steps[8]["changes"]) == 1 and len(steps[8]["changes"][0]["added"]) == 1 and not steps[8]["changes"][0]["removed"])
    check("Final response terminates local episode", steps[-1]["done"])
    check("Evaluator-only fields absent from transcript", all(all(k not in json.dumps(s["messages"]) for k in ["pass_anchor", "check_scheduled_session_postcondition", "state_sha256", "historical_rows_unchanged"]) for s in steps))
    check("No hidden reasoning/AGENTS inserted", all("AGENTS.md" not in json.dumps(s["messages"]) and not any("reasoning" in m for m in s["messages"]) for s in steps))
    e = Episode("replay-test")
    for expected in steps[1:]:
        action = expected["action"]
        if expected["kind"] == "tool":
            e.call(action["tool"], action["arguments"])
        else:
            e.finish(action["final_response"])
        got = e.steps[-1]
        for key in ("state", "state_sha256", "observation", "changes", "messages", "diagnostics", "done"):
            check(f"Replay step {expected['index']}: {key}", got[key] == expected[key])
    try:
        e.call("des_quality_inspections.search_inspection_sessions", {"facility_id": "FAC-DES-1500J"})
    except ValueError:
        stopped = True
    else:
        stopped = False
    check("No actions after final response", stopped)
    e.reset()
    check("Reset restores all database rows and transcript", e.steps[0]["state"] == steps[0]["state"] and e.steps[0]["messages"] == steps[0]["messages"])
    for tool, arguments in [("not_a_tool", {}), ("des_quality_inspections.create_inspection_session", {}), ("workspace.read_workbook", {"sheet": "Performance Summary", "limit": -1}), ([], {})]:
        count = len(e.steps)
        h = e.steps[-1]["state_sha256"]
        e.call(tool, arguments)
        check("Rejected adapter attempt retained: " + str(tool), len(e.steps) == count + 1 and "error" in e.steps[-1]["observation"] and e.steps[-1]["state_sha256"] == h)
    count = len(e.steps)
    h = e.steps[-1]["state_sha256"]
    e.call("servicenow_facilities.search_facility_requests", {"facility_id": 7})
    last = e.steps[-1]
    check("Unexpected released-tool exception retained", len(e.steps) == count + 1 and last["observation"].get("error_category") == "tool_execution_error" and last["observation"]["error"]["code"] == "AttributeError")
    check("Unexpected exception state independently measured", last["state_sha256"] == h and not last["changes"])
    # Verify that an exception AFTER a commit does not get labeled unchanged.
    def commit_then_raise():
        import sqlite3
        with sqlite3.connect(e.path / "system/des_quality_inspections/state.db") as con:
            con.execute("UPDATE inspection_sessions SET complaint_context='local failure-injection test' WHERE inspection_id='INSP-2024-0215-068'")
        raise RuntimeError("Injected failure after commit")
    e.functions["local_test.commit_then_raise"] = commit_then_raise
    e.call("local_test.commit_then_raise", {})
    last = e.steps[-1]
    check("Exception after commit records real state change", last["observation"].get("error_category") == "tool_execution_error" and last["state_sha256"] != h and len(last["changes"]) == 1)
    e.reset()
    action = steps[8]["action"]
    e.call(action["tool"], {**action["arguments"], "inspection_date": "2024-02-15"})
    check("Documented source gap: used weekday accepted", "error" not in e.steps[-1]["observation"] and all(x["status"] == "pass" for x in e.steps[-1]["diagnostics"]["items"] if x["method"] == "rule"))
    # Import official verifier in a process with no inherited judge credentials.
    # No missing-judge result is treated as a policy reward.
    child = "import importlib.util,json,sys; s=importlib.util.spec_from_file_location('official',sys.argv[1]);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);print(json.dumps(m.verify(env_path=sys.argv[2],agent_output='Local test.')))"
    run = subprocess.run([sys.executable, "-B", "-c", child, str(SOURCE / "verify.py"), str(e.path)],
                         env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True, timeout=20)
    raw = json.loads(run.stdout.strip().splitlines()[-1])
    (OUT / "official-judge-unavailable.json").write_text(json.dumps(raw, indent=2))
    check("Official missing-judge error is explicit", raw.get("reward_error") == "judge_crashed")
    check("Observer rule diagnostics do not mutate databases", state_hash(snapshot(e.path)) == e.steps[-1]["state_sha256"])
    after = {path: sha(SOURCE / path) for path in before}
    check("All 23 downloaded files unchanged", before == after)
    for entry in read(OUT / "provenance.json")["files"]:
        check("Pinned source SHA-256: " + entry["path"], after[entry["path"]] == entry["sha256"])
    result = {"status": "PASS", "checks": results, "check_count": len(results),
              "model_calls": 0, "real_external_mutations": 0,
              "replay_scope": "Selected scripted actions: observations, exact local transcript, logical SQLite snapshots, diagnostics and termination match. Other tools can use time/UUIDs; no universal determinism claim.",
              "context_characters": {"initial": steps[0]["context_characters"], "final": steps[-1]["context_characters"]}}
    (OUT / "validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}, indent=2))


if __name__ == "__main__":
    main()
