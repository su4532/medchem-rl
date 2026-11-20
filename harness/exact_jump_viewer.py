"""Read-only local viewer for exact-jump raw inputs, SDK traces, and transitions."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
STATIC = HERE / "exact_jump_viewer"
ALLOWED = ("input.txt", "input.json", "request.json", "response.json", "rollout.jsonl",
           "events.jsonl", "tools.json", "transition.private.json", "protocol-failure.json",
           "upstream-wire-request.json", "sdk-wire-request.json")


def index(root):
    summary = json.loads((root / "summary.json").read_text()) if (root / "summary.json").exists() else None
    episodes = []
    for directory in sorted((root / "episodes").glob("*/*")):
        if not directory.is_dir():
            continue
        cycles = []
        for cycle in sorted(directory.glob("cycle-*")):
            stages = {}
            for stage in ("branch", "selection"):
                path = cycle / stage
                if path.is_dir():
                    stages[stage] = [name for name in ALLOWED if (path / name).is_file()]
            cycles.append(dict(name=cycle.name, stages=stages))
        evaluation = None
        if (directory / "evaluation.private.json").exists():
            evaluation = json.loads((directory / "evaluation.private.json").read_text())
        episodes.append(dict(model=directory.parent.name, environment=directory.name,
                             cycles=cycles, evaluation=evaluation))
    return dict(root=str(root), summary=summary, episodes=episodes)


def safe_trace(root, query):
    values = {key: query.get(key, [""])[0] for key in ("model", "environment", "cycle", "stage", "file")}
    if values["file"] not in ALLOWED or values["stage"] not in ("branch", "selection"):
        raise ValueError("Unsupported trace request")
    target = (root / "episodes" / values["model"] / values["environment"] /
              values["cycle"] / values["stage"] / values["file"]).resolve()
    episodes = (root / "episodes").resolve()
    if not target.is_relative_to(episodes) or not target.is_file():
        raise FileNotFoundError(target)
    return target.read_text(errors="replace")


def handler(root):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            print(format % args, flush=True)

        def send_bytes(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path == "/api/index":
                    data = json.dumps(index(root), ensure_ascii=False).encode()
                    return self.send_bytes(200, "application/json; charset=utf-8", data)
                if parsed.path == "/api/trace":
                    data = safe_trace(root, parse_qs(parsed.query)).encode()
                    return self.send_bytes(200, "text/plain; charset=utf-8", data)
                name = "index.html" if parsed.path in ("", "/") else parsed.path.lstrip("/")
                if name not in ("index.html", "app.js", "styles.css"):
                    raise FileNotFoundError(name)
                target = STATIC / name
                content_type = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                                ".css": "text/css; charset=utf-8"}[target.suffix]
                return self.send_bytes(200, content_type, target.read_bytes())
            except FileNotFoundError:
                return self.send_bytes(404, "text/plain", b"Not found")
            except Exception as exc:
                return self.send_bytes(400, "text/plain", str(exc).encode())
    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8778)
    args = parser.parse_args()
    root = args.root.resolve()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(root))
    print(f"Exact-jump trace viewer: http://127.0.0.1:{args.port}", flush=True)
    server.serve_forever()
