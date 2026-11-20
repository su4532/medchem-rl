"""Local human client for the exact JSON-lines model controller.

The web bridge never loads a molecular pool. It forwards actions to run.py and
renders only structures that appeared in that controller's public observations.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import selectors
import subprocess
import sys
import tempfile
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent


class StaleObservation(ValueError):
    pass


class ControllerBridge:
    def __init__(self, manifest, environment, run_dir, *, budget=20, menu_size=8,
                 seed=0, no_feedback=False, resume=False):
        self.lock = threading.RLock()
        self.history = []
        self.visible_structures = {}
        self.svg_cache = {}
        self.observation = None
        self.latest = None
        self.stopped = False
        self.episode_token = uuid.uuid4().hex
        self.base_run_dir = Path(run_dir).resolve()
        self.run_dir = self.base_run_dir
        pointer = self.base_run_dir / "human-active.private.json"
        if resume and pointer.exists():
            active = Path(json.loads(pointer.read_text())["active_run_directory"]).resolve()
            if active.parent != self.base_run_dir.parent or not active.name.startswith(self.base_run_dir.name + "-reset-"):
                raise ValueError("Invalid active human episode pointer")
            self.run_dir = active
        if resume:
            for line in (self.run_dir / "messages.jsonl").read_text().splitlines():
                record = json.loads(line)
                if record.get("direction") == "to_policy":
                    self._remember(record["message"])
        self.stderr = tempfile.TemporaryFile(mode="w+t")
        command = [sys.executable, "-B", str(HERE / "run.py"),
                   "--manifest", str(Path(manifest).resolve()), "--environment", environment,
                   "--run-dir", str(self.run_dir), "--budget", str(budget),
                   "--menu-size", str(menu_size), "--seed", str(seed)]
        if no_feedback:
            command.append("--no-feedback")
        if resume:
            command.append("--resume")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.stderr, text=True, bufsize=1,
                                        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                                             "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
        try:
            self._remember(self._read())
        except Exception:
            self.close()
            raise
        receipt = {"client": "human_browser", "transport": "Unmodified run.py stdin/stdout",
                   "controller_command": command,
                   "presentation": "2D molecular depictions derived only from public SMILES; exact controller JSON also available.",
                   "client_files_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                           for p in [Path(__file__), HERE / "human.html"]}}
        (self.run_dir / "human-client.private.json").write_text(json.dumps(receipt, indent=2) + "\n")

    def _read(self):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(timeout=30):
                raise RuntimeError("Controller response timed out")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Controller closed; check its private run state")
        return json.loads(line)

    def _remember(self, message):
        self.latest = message
        self.history.append(message)
        if "observation" in message:
            self.observation = message["observation"]
            for molecule in self.observation["observed"] + self.observation["candidates"]:
                self.visible_structures[molecule["id"]] = molecule["smiles"]
        if message.get("stopped"):
            self.stopped = True

    def current(self):
        with self.lock:
            return copy.deepcopy(self.latest)

    def messages(self):
        with self.lock:
            return copy.deepcopy(self.history)

    def reset(self):
        """New trial with the same settings; retain every prior run on disk."""
        with self.lock:
            settings = json.loads((self.run_dir / "state.private.json").read_text())["episode"]
            config = json.loads((self.run_dir / "run.json").read_text())
            next_dir = self.base_run_dir.with_name(self.base_run_dir.name + "-reset-" + uuid.uuid4().hex[:12])
            replacement = ControllerBridge(config["manifest"], config["environment"], next_dir,
                                           budget=settings["budget"], menu_size=settings["menu_size"],
                                           seed=settings["seed"], no_feedback=not settings["feedback"])
            old_dir = self.run_dir
            self.close()
            for field in ("history", "visible_structures", "svg_cache", "observation", "latest",
                          "stopped", "run_dir", "process", "stderr", "episode_token"):
                setattr(self, field, getattr(replacement, field))
            receipt = {"previous_run_directory": str(old_dir), "active_run_directory": str(next_dir),
                       "same_seed_and_episode_settings": True}
            (old_dir / "human-reset.private.json").write_text(json.dumps(receipt, indent=2) + "\n")
            pointer = self.base_run_dir / "human-active.private.json"
            temp = pointer.with_suffix(".tmp")
            temp.write_text(json.dumps(receipt, indent=2) + "\n")
            temp.replace(pointer)
            return copy.deepcopy(self.latest)

    def step(self, request, expected_query_count):
        with self.lock:
            if expected_query_count != self.observation["query_count"]:
                raise StaleObservation("This menu has changed. The current observation has been restored.")
            if self.stopped or self.observation["terminated"]:
                raise StaleObservation("This episode has ended.")
            if self.process.poll() is not None:
                raise RuntimeError("Controller is no longer running")
            self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.process.stdin.flush()
            message = self._read()
            self._remember(message)
            return copy.deepcopy(message)

    def structure_svg(self, compound_id):
        with self.lock:
            # No lookup in hidden graph/data: only public structures already sent.
            if compound_id not in self.visible_structures:
                raise KeyError(compound_id)
            if compound_id not in self.svg_cache:
                from rdkit import Chem
                from rdkit.Chem.Draw import rdMolDraw2D
                molecule = Chem.MolFromSmiles(self.visible_structures[compound_id])
                if molecule is None:
                    raise ValueError("Cannot depict this public structure")
                drawer = rdMolDraw2D.MolDraw2DSVG(360, 220)
                drawer.drawOptions().clearBackground = False
                rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
                drawer.FinishDrawing()
                self.svg_cache[compound_id] = drawer.GetDrawingText().encode()
            return self.svg_cache[compound_id]

    def close(self):
        with self.lock:
            if hasattr(self, "process"):
                if not self.process.stdin.closed:
                    self.process.stdin.close()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.terminate()
                    self.process.wait(timeout=5)
                self.process.stdout.close()
            self.stderr.close()


def make_server(bridge, port=0):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, status, body, mime="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Human-Episode", bridge.episode_token)
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def local_request(self):
            allowed = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return host in allowed and (origin is None or origin == "http://" + host)

        def do_GET(self):
            if not self.local_request():
                return self.respond(403, {"error": "Local requests only"})
            path = urlsplit(self.path).path
            if path == "/":
                return self.respond(200, (HERE / "human.html").read_bytes(), "text/html; charset=utf-8")
            if path == "/api/observation":
                with bridge.lock:
                    return self.respond(200, bridge.current())
            if path == "/api/history":
                with bridge.lock:
                    return self.respond(200, {"messages": bridge.messages()})
            if path.startswith("/api/structure/") and path.endswith(".svg"):
                compound_id = path[len("/api/structure/"):-4]
                try:
                    return self.respond(200, bridge.structure_svg(compound_id), "image/svg+xml")
                except (KeyError, ValueError):
                    return self.respond(404, {"error": "Structure unavailable"})
            return self.respond(404, {"error": "Unknown endpoint"})

        def do_POST(self):
            if not self.local_request():
                return self.respond(403, {"error": "Local requests only"})
            if self.path not in ("/api/action", "/api/reset"):
                return self.respond(404, {"error": "Unknown endpoint"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 10000 or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                    return self.respond(400, {"error": "Expected a JSON action"})
                expected = int(self.headers.get("X-Observation-Query", "-1"))
                request = json.loads(self.rfile.read(size))
                with bridge.lock:
                    if self.headers.get("X-Human-Episode") != bridge.episode_token:
                        raise StaleObservation("The episode changed. Refresh to use the current episode.")
                    if self.path == "/api/reset":
                        if request != {}:
                            return self.respond(400, {"error": "Reset does not accept episode settings"})
                        message = bridge.reset()
                    else:
                        message = bridge.step(request, expected)
                    return self.respond(200, message)
            except StaleObservation as exc:
                return self.respond(409, {"error": str(exc), "current": bridge.current()})
            except (ValueError, TypeError):
                return self.respond(400, {"error": "Expected a JSON action"})
            except (RuntimeError, OSError):
                return self.respond(503, {"error": "Controller unavailable. Your episode is saved; restart the server with --resume."})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "panel-v3.private.json")
    parser.add_argument("--environment", default="pim1")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--menu-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-feedback", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    bridge = ControllerBridge(args.manifest, args.environment, args.run_dir,
                              budget=args.budget, menu_size=args.menu_size, seed=args.seed,
                              no_feedback=args.no_feedback, resume=args.resume)
    try:
        server = make_server(bridge, args.port)
        print(json.dumps({"url": f"http://127.0.0.1:{server.server_port}/", "run_directory": str(args.run_dir.resolve())}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
