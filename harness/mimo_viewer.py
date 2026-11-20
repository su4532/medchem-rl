"""Local teaching viewer for one pinned XiaomiMiMo environment.

Uses unmodified released Python tool functions on disposable SQLite copies.
The local file reader, episode wrapper, replay, and UI are our adaptations.
No model calls, external services, Docker, or benchmark execution.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import shutil
import sqlite3
import threading
import types
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output/mimo-environment-viewer-20261113"
TASK_ID = "s3k_1144_government_public_en_t1_rl_005"
SOURCE = OUT / "upstream/dataset/general/envs" / TASK_ID
STATIC = ROOT / "harness/mimo_viewer"
DATASET_REV = "e8e81e4945270b6212204bad99de1e598f7fb077"
SYSTEM = "Local demonstration: solve the supplied task using the available tools. Tool outputs and your visible actions are retained in order. Finish with a final response. Evaluator diagnostics and database snapshots are not supplied as observations."
LOCK = threading.RLock()


def plain(value):
    return json.loads(json.dumps(value, default=str, ensure_ascii=False))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snapshot(root):
    result = {}
    for db in sorted((root / "system").glob("*/state.db")):
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            con.row_factory = sqlite3.Row
            tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
            result[db.parent.name] = {
                t: [dict(r) for r in con.execute('SELECT * FROM "' + t.replace('"', '""') + '" ORDER BY rowid')]
                for t in tables
            }
    return result


def state_hash(state):
    return hashlib.sha256(json.dumps(state, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def state_diff(before, after):
    changes = []
    for db in sorted(set(before) | set(after)):
        for table in sorted(set(before.get(db, {})) | set(after.get(db, {}))):
            old = before.get(db, {}).get(table, [])
            new = after.get(db, {}).get(table, [])
            removed = [r for r in old if r not in new]
            added = [r for r in new if r not in old]
            if added or removed:
                changes.append(dict(database=db, table=table, added=added, removed=removed))
    return changes


class Episode:
    def __init__(self, name="sandbox"):
        if name not in {"sandbox", "demo", "test", "replay-test"}:
            raise ValueError("Unknown local workspace")
        self.path = OUT / "sessions" / name
        self.reset()

    def reset(self):
        if self.path.exists():
            shutil.rmtree(self.path)
        self.path.mkdir(parents=True)
        for part in ("system", "tools"):
            shutil.copytree(SOURCE / part, self.path / part)
        (self.path / "workspace").mkdir()
        for db in (self.path / "system").glob("*/state.db"):
            shutil.copy2(db, db.with_name("state.db.pinned_backup"))
        self.modules = {f.stem: load_module(f, "mimo_local_" + f.stem + "_" + self.path.name)
                        for f in (self.path / "tools").glob("*.py")}
        self.functions = {}
        for name, mod in self.modules.items():
            for fn, value in vars(mod).items():
                if inspect.isfunction(value) and value.__module__ == mod.__name__ and not fn.startswith("_"):
                    self.functions[name + "." + fn] = value
        self.meta = read(SOURCE / "verifier_meta.json")
        # Only the two reviewed deterministic functions are executed here.
        # The copied official check_code is untouched and contains no judge calls.
        self.rules = types.ModuleType("mimo_official_rules")
        exec(compile(self.meta["check_code"], str(SOURCE / "verifier_meta.json"), "exec"), self.rules.__dict__)
        self.catalog = self.tool_catalog()
        self.messages = [dict(role="system", content=SYSTEM),
                         *read(OUT / "task-row.json")["prompt"],
                         dict(role="system", content="Available tools (local callable adapter):\n" + json.dumps(self.catalog, ensure_ascii=False))]
        self.steps = []
        self.done = False
        self.initial = snapshot(self.path)
        self.steps.append(self.record("Reset", "reset", None, {"message": "Pristine database state restored; task and tool catalog supplied."}, [], "Local wrapper resets the released SQLite databases. No model has been called."))
        return self.export()

    def tool_catalog(self):
        result = []
        for name, fn in sorted(self.functions.items()):
            params = {}
            required = []
            for key, p in inspect.signature(fn).parameters.items():
                typ = {str: "string", int: "integer", bool: "boolean", list: "array"}.get(p.annotation, "string")
                params[key] = {"type": typ}
                if p.default is inspect.Parameter.empty:
                    required.append(key)
                else:
                    params[key]["default"] = p.default
                    if p.default is None:
                        params[key]["type"] = [typ, "null"]
            result.append(dict(name=name, origin="Released tool function", description=inspect.getdoc(fn),
                               input_schema=dict(type="object", properties=params, required=required, additionalProperties=False)))
        result.append(dict(name="workspace.read_workbook", origin="Local read-only file adapter",
                           description="Read cells from the released workbook. Formula strings are shown as formulas, not recalculated. Row numbers are one-based.",
                           input_schema=dict(type="object", properties={"sheet": {"type": "string"}, "start_row": {"type": "integer", "default": 1}, "limit": {"type": "integer", "default": 30}}, required=["sheet"], additionalProperties=False)))
        return result

    def diagnostics(self):
        items = []
        for item in self.meta["items"]:
            if item["method"] == "rule":
                result = getattr(self.rules, item["fn"])(self.path / "workspace")
                items.append({**item, "status": "pass" if result["score"] == 1 else "fail", "result": result})
            else:
                items.append({**item, "status": "not_run", "result": {"score": None, "detail": "Requires a model judge; no judge is called in this viewer."}})
        return dict(items=items, reward=None, reward_status="not_computed", official_reward_timing="After the final response", inspection_only=True,
                    note="These observer-only rule checks run after each viewer step for teaching. They are not intermediate rewards or agent observations. Full official reward requires three model-judged criteria.")

    def record(self, title, kind, action, observation, changes, note):
        state = snapshot(self.path)
        return dict(index=len(self.steps), title=title, kind=kind, action=action,
                    observation=plain(observation), changes=changes, note=note, messages=plain(self.messages),
                    context_characters=len(json.dumps(self.messages, ensure_ascii=False)),
                    state=state, state_sha256=state_hash(state), diagnostics=self.diagnostics(), done=self.done)

    def workbook(self, sheet, start_row=1, limit=30):
        from openpyxl import load_workbook
        if not isinstance(start_row, int) or not isinstance(limit, int) or start_row < 1 or not 1 <= limit <= 500:
            raise ValueError("start_row >= 1; limit between 1 and 500")
        path = next((SOURCE / "workspace").rglob("*.xlsx"))
        book = load_workbook(path, read_only=True, data_only=False)
        if sheet not in book.sheetnames:
            names = book.sheetnames
            book.close()
            return {"error": {"code": "SHEET_NOT_FOUND", "available_sheets": names}}
        ws = book[sheet]
        end = min(ws.max_row, start_row + limit - 1)
        rows = []
        for idx, cells in enumerate(ws.iter_rows(min_row=start_row, max_row=end), start_row):
            vals = {cell.column_letter: plain(cell.value) for cell in cells if cell.value is not None}
            rows.append({"row": idx, "cells": vals})
        result = dict(file=str(path.relative_to(SOURCE / "workspace")), sheet=sheet, total_rows=ws.max_row,
                      rows=rows, formula_policy="Formula expressions shown verbatim; no recalculation", next_row=end + 1 if end < ws.max_row else None)
        book.close()
        return result

    def call(self, tool, arguments, title=None, note=""):
        if self.done:
            raise ValueError("Episode ended. Reset to take another action.")
        if len(self.steps) > 100:
            raise ValueError("Local viewer action cap reached; reset to continue. This is not an official task budget.")
        before = snapshot(self.path)
        try:
            if not isinstance(tool, str):
                raise ValueError("Tool name must be a string")
            fn = self.workbook if tool == "workspace.read_workbook" else self.functions.get(tool)
            if fn is None:
                raise ValueError("Tool is not in the released catalog or local file adapter")
            if not isinstance(arguments, dict):
                raise ValueError("Tool arguments must be a JSON object")
            inspect.signature(fn).bind(**arguments)
            observation = fn(**arguments)
        except (ValueError, TypeError, sqlite3.Error) as exc:
            observation = {"error": {"code": type(exc).__name__, "message": str(exc)}, "adapter_note": "Exception serialized by the local adapter"}
        except Exception as exc:
            observation = {"error": {"code": type(exc).__name__, "message": str(exc)},
                           "error_category": "tool_execution_error",
                           "adapter_note": "Released-tool exception recorded by the local adapter. State changes are measured separately; no task reward is inferred."}
        action = dict(tool=tool, arguments=arguments)
        self.messages.append(dict(role="assistant", tool_call=action))
        self.messages.append(dict(role="tool", name=tool, content=plain(observation)))
        changes = state_diff(before, snapshot(self.path))
        self.steps.append(self.record(title or str(tool).split(".")[-1].replace("_", " ").capitalize(), "tool", action, observation, changes, note))
        self.save()
        return self.export()

    def finish(self, answer, note=""):
        if self.done:
            raise ValueError("Episode already ended")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("A nonempty final response is required")
        self.messages.append(dict(role="assistant", content=answer))
        (self.path / "workspace/answer.md").write_text(answer)
        self.done = True
        self.steps.append(self.record("Final response", "final", {"final_response": answer}, None, [], note))
        self.save()
        return self.export()

    def export(self):
        return dict(task_id=TASK_ID, label="Local scripted demonstration" if self.path.name == "demo" else "Your local sandbox",
                    official_rollout=False, steps=self.steps, tools=self.catalog, done=self.done)

    def save(self):
        (self.path / "episode.json").write_text(json.dumps(self.export(), ensure_ascii=False, indent=2))


def make_demo():
    env = Episode("demo")
    env.call("workspace.read_workbook", {"sheet": "Performance Summary", "limit": 24}, "Read the workbook summary", "The agent gets source material through an explicit observation. Evaluator answers stay separate.")
    env.call("workspace.read_workbook", {"sheet": "Complaints & Calls", "limit": 32}, "Inspect the complaint log", "Complaints and inspected items are different populations. A plausible answer can still use the wrong denominator.")
    env.call("workspace.read_workbook", {"sheet": "Trend & SLA", "start_row": 28, "limit": 30}, "Read the workbook trend", "This file-reading tool is our local adapter. The official environment instead gives the agent a workspace and shell-based file access.")
    env.call("des_quality_inspections.search_inspection_sessions", {"facility_contract_id": "FC-DES-1500J-05919", "page_size": 100}, "Query the authoritative register", "This executes the released Python function against a disposable copy of the released database.")
    env.call("des_quality_inspections.calculate_inspection_quality_metrics", {"facility_contract_id": "FC-DES-1500J-05919", "inspection_date_from": "2024-01-08", "inspection_date_to": "2024-03-11"}, "Recalculate closeout metrics", "A tool response supplies measured evidence, rather than a reward for sounding convincing.")
    env.call("des_quality_inspections.compare_service_categories", {"facility_contract_id": "FC-DES-1500J-05919", "inspection_date_from": "2024-02-15", "inspection_date_to": "2024-03-11"}, "Compare the complaint window", "The comparison does not itself choose the action. The task already names targeted window-washing verification; this is not an unbiased category-discovery test.")
    args = dict(facility_contract_id="FC-DES-1500J-05919", facility_id="FAC-DES-1500J", inspection_date="2024-03-09", inspector_employee_id="EMP-DES-1042", inspector_name="M. Alvarez", inspection_reference_id="QC-20240307-WINDOW-DEMO", complaint_context="Supplemental window washing verification linked to the February 15–March 11 cleanliness complaint cluster at Jefferson Campus.")
    env.call("des_quality_inspections.create_inspection_session", args, "Try an invalid weekend date", "A rejected action returns a business error. The state hash should not change; this is useful feedback, not a successful mutation.")
    seen = {r["inspection_date"] for r in env.steps[4]["observation"]["items"]}
    selected = date(2024, 3, 7)
    while selected.isoformat() in seen or selected.weekday() >= 5:
        selected -= timedelta(days=1)
    args = {**args, "inspection_date": selected.isoformat()}
    env.call("des_quality_inspections.create_inspection_session", args, "Schedule one valid inspection", "The environment persists a new session header. History and observation results must remain unchanged.")
    persisted = env.steps[-1]["observation"]
    env.call("des_quality_inspections.create_inspection_session", args, "Try the same reference again", "The official tool rejects a duplicate reference. Compare the unchanged database with the previous step.")
    env.call("des_quality_inspections.search_inspection_sessions", {"facility_contract_id": "FC-DES-1500J-05919", "inspection_status": "scheduled"}, "Read back the persisted action", "Readback confirms that the requested operation changed state. A final prose claim alone would not suffice.")
    answer = f"The January 8–March 11, 2024 closeout workbook reports 428 inspected line items, 389 passed, a 90.89% inspection score, and a 9.11% missed-task rate. Its 17 cleanliness complaints are a separate population, not failed inspection items. For February 15–March 11 the authoritative register reports GENERAL_CLEANING 88 inspected / 73 passed / 15 failed or non-completed (82.95%); FLOOR_CLEANING 88 / 75 / 13 (85.23%); WINDOW_WASHING 90 / 79 / 11 (87.78%). I selected WINDOW_WASHING for the requested complaint-linked targeted verification, not because it has the highest raw failure count. Scheduled reference {args['inspection_reference_id']} on {selected.isoformat()} for M. Alvarez (EMP-DES-1042), Jefferson Campus (FAC-DES-1500J), facility arrangement FC-DES-1500J-05919 under Master Contract No. 05919. The session status is scheduled, with the complaint-linked window-washing context recorded. Existing inspections and observation lots were not changed, and no observation results were added for the future session."
    env.finish(answer, "This answer was authored for the teaching demonstration. It is not a model rationale. The two deterministic rules can be checked; three language-judged criteria remain unscored.")
    result = env.export()
    (OUT / "demo.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def info():
    return dict(title="Inside a MiMo environment", task_id=TASK_ID, instruction=(SOURCE / "instruction.md").read_text(),
                dataset_revision=DATASET_REV, source_url="https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss/tree/" + DATASET_REV + "/general/envs/" + TASK_ID,
                manifest=read(SOURCE / "manifest.json"), provenance=read(OUT / "provenance.json"),
                rubric=read(SOURCE / "verifier_meta.json"), lessons=read(OUT / "lessons.json") if (OUT / "lessons.json").exists() else [],
                sheets=list(read(OUT / "workbook-preview.json")))


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, value, content_type="application/json; charset=utf-8"):
        body = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = urlparse(self.path).path
        with LOCK:
            if route == "/api/info": return self.reply(200, info())
            if route == "/api/demo": return self.reply(200, self.server.demo)
            if route == "/api/sandbox": return self.reply(200, self.server.episode.export())
            files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
            if route in files:
                name, mime = files[route]
                return self.reply(200, (STATIC / name).read_bytes(), mime + "; charset=utf-8")
            return self.reply(404, {"error": "Not found"})

    def do_POST(self):
        # Browser sandbox operations are local-only and require our same-origin header.
        origin = self.headers.get("Origin")
        host = self.headers.get("Host")
        if self.headers.get("X-Mimo-Viewer") != "1" or (origin and origin != "http://" + host):
            return self.reply(403, {"error": "Same-origin viewer requests required"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 100000: raise ValueError("Request too large")
            data = json.loads(self.rfile.read(length) or b"{}")
            with LOCK:
                route = urlparse(self.path).path
                if route == "/api/reset": result = self.server.episode.reset()
                elif route == "/api/action": result = self.server.episode.call(data["tool"], data["arguments"])
                elif route == "/api/finish": result = self.server.episode.finish(data["answer"])
                else: return self.reply(404, {"error": "Not found"})
                self.reply(200, result)
        except (ValueError, TypeError, KeyError) as exc:
            self.reply(400, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8773)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    manifest = read(OUT / "provenance.json")
    for entry in manifest["files"]:
        if sha(SOURCE / entry["path"]) != entry["sha256"]:
            raise ValueError("Downloaded fixture changed: " + entry["path"])
    demo = make_demo()
    if args.prepare:
        print(json.dumps({"steps": len(demo["steps"]), "demo": str(OUT / "demo.json")}))
        return
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.demo = demo
    server.episode = Episode()
    print(f"MiMo environment viewer: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
