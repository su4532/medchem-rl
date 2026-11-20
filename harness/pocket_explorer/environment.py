"""Persistent action environment. Agent code runs only inside an OS sandbox."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import selectors
import signal
import subprocess
import sys
import time

from .prepare import save, digest


def strict_json(text):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out: raise ValueError("Duplicate JSON key")
            out[k] = v
        return out
    def constant(s): raise ValueError("Nonfinite JSON value")
    return json.loads(text, object_pairs_hook=pairs, parse_constant=constant)


def validate_submission(value):
    # Unknown identities are left for the frozen scorer to count as false positives.
    # No private masks or native labels influence public format validation.
    if not isinstance(value, dict) or set(value) != {"interactions"}:
        raise ValueError("Expected only an interactions object")
    if not isinstance(value["interactions"], list): raise ValueError("Expected a list")
    seen = set()
    for c in value["interactions"]:
        if not isinstance(c, dict) or set(c) != {"atom", "residue_group", "distance"}:
            raise ValueError("Each contact needs atom, residue_group, distance")
        if not isinstance(c["atom"], str) or not isinstance(c["residue_group"], str):
            raise ValueError("Contact identifiers must be strings")
        d = c["distance"]
        if isinstance(d, bool) or not isinstance(d, (float, int)) or not math.isfinite(d) or not 0 < d <= 5:
            raise ValueError("Distance must be finite and in (0, 5]")
        pair = (c["atom"], c["residue_group"])
        if pair in seen: raise ValueError("Duplicate atom/group pair")
        seen.add(pair)
    return value


class Sandbox:
    """macOS Seatbelt sandbox; denies all reads except inputs and installed runtime.

    Unlike cwd or SDK read-only mode, this is an actual read boundary. Do not add
    an unsandboxed fallback. Shell subprocesses inherit the same restrictions.
    """
    def __init__(self, root):
        self.root = Path(root).resolve()

    def execute(self, command, seconds):
        if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
            raise RuntimeError("This backend requires macOS sandbox-exec; no unsafe fallback")
        inp, work = self.root / "input", self.root / "work"
        tmp = work / "tmp"; tmp.mkdir(exist_ok=True)
        # Exact interpreter/runtime paths, never the parent repository or user home.
        runtime = {str(Path(sys.prefix).resolve()), str(Path(sys.base_prefix).resolve()),
                   "/System", "/usr", "/bin", "/sbin", "/Library/Apple"}
        rules = ["(version 1)", "(deny default)", "(allow process-exec process-fork)",
                 '(allow signal (target self))', "(allow sysctl-read)",
                 '(allow file-read-metadata)',
                 '(allow file-read* (literal "/"))',
                 '(allow file-read* (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random"))',
                 '(allow file-write* (literal "/dev/null"))']
        for p in sorted(runtime | {str(inp), str(work)}):
            rules.append(f"(allow file-read* (subpath {json.dumps(p)}))")
        rules.append(f"(allow file-write* (subpath {json.dumps(str(work))}))")
        profile = self.root / "sandbox.sb"; profile.write_text("\n".join(rules))
        env = {"PATH": str(Path(sys.executable).parent) + ":/usr/bin:/bin:/usr/sbin:/sbin",
               "HOME": str(work), "TMPDIR": str(tmp), "POCKET_INPUT": str(inp),
               "POCKET_WORK": str(work), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "LC_ALL": "C"}
        out = bytearray(); limit = 65536; began = time.monotonic()
        def limits():
            resource.setrlimit(resource.RLIMIT_CPU, (seconds + 1, seconds + 1))
            resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
        proc = subprocess.Popen(["/usr/bin/sandbox-exec", "-f", str(profile), "/bin/sh", "-c", command],
            cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
            preexec_fn=limits)
        sel = selectors.DefaultSelector(); sel.register(proc.stdout, selectors.EVENT_READ)
        timed_out = truncated = False
        try:
            while sel.get_map():
                if time.monotonic() - began >= seconds: timed_out = True; break
                for key, _ in sel.select(.05):
                    chunk = os.read(key.fileobj.fileno(), 4096)
                    if not chunk: sel.unregister(key.fileobj); continue
                    remaining = limit - len(out); out.extend(chunk[:remaining])
                    if len(chunk) > remaining: truncated = True; break
                if truncated: break
        finally:
            # Also removes lingering descendants when the main shell has exited.
            proc.poll()
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            except PermissionError:
                if proc.returncode is None: raise
            proc.wait(); sel.close(); proc.stdout.close()
        return {"exit_code": proc.returncode, "output": out.decode("utf-8", errors="replace"),
                "timeout": timed_out, "output_limit_exceeded": truncated}


class Episode:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.sandbox = Sandbox(self.root)

    def state(self): return json.loads((self.root / "state.json").read_text())

    def observation(self):
        state = self.state()
        return {"status": state["status"], "actions_used": state["actions_used"],
                "actions_remaining": max(0, state["max_actions"] - state["actions_used"]),
                "command_seconds": state["command_seconds"],
                "input_directory": str(self.root / "input"), "work_directory": str(self.root / "work"),
                "termination_reason": state.get("termination_reason")}

    def verify_inputs(self):
        manifest = json.loads((self.root / "evaluator/provenance.json").read_text())
        for name, expected in manifest["public_hashes"].items():
            if digest(self.root / "input" / name) != expected: raise RuntimeError("Public inputs changed")

    def action(self, action_id, action):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", action_id): raise ValueError("Invalid action ID")
        with (self.root / "episode.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self._action(action_id, action)

    def _action(self, action_id, action):
        journal = self.root / "actions" / (action_id + ".json")
        fingerprint = hashlib.sha256(json.dumps(action, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if journal.exists():
            entry = json.loads(journal.read_text())
            if entry["fingerprint"] != fingerprint: raise ValueError("Action ID reused with different input")
            if entry["status"] != "committed": raise RuntimeError("Interrupted action: review evidence before continuing")
            return entry["result"]
        # A crashed mutation is not safe to replay under a fresh ID either.
        for path in (self.root / "actions").glob("*.json"):
            if json.loads(path.read_text())["status"] != "committed":
                raise RuntimeError("An earlier action is unresolved; no automatic retry")
        state = self.state()
        if state["status"] != "active": raise ValueError("Episode is terminal")
        self.verify_inputs()
        entry = {"action_id": action_id, "fingerprint": fingerprint, "request": action,
                 "status": "started", "started_unix": time.time(), "before": state}
        save(journal, entry)
        state["actions_used"] += 1
        try:
            if not isinstance(action, dict): raise ValueError("Action must be an object")
            kind = action.get("type")
            if kind == "shell" and set(action) == {"type", "command"}:
                if not isinstance(action["command"], str) or not 0 < len(action["command"]) <= 100000:
                    raise ValueError("Expected a nonempty shell command up to 100000 characters")
                try: result = self.sandbox.execute(action["command"], state["command_seconds"])
                except OSError as e: raise RuntimeError("Sandbox infrastructure failure") from e
            elif kind == "submit" and set(action) == {"type", "path"}:
                rel = Path(action["path"])
                if rel.is_absolute() or ".." in rel.parts: raise ValueError("Use a relative work file")
                # Walk descriptors without following symlinks, including intermediate directories.
                fd = os.open(self.root / "work", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                try:
                    for part in rel.parts[:-1]:
                        child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                        os.close(fd); fd = child
                    file_fd = os.open(rel.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
                    import stat
                    with os.fdopen(file_fd, "rb") as stream:
                        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode): raise ValueError("Submission must be a regular file")
                        data = stream.read(8_000_001)
                    if len(data) > 8_000_000: raise ValueError("Oversized submission")
                finally: os.close(fd)
                value = validate_submission(strict_json(data.decode("utf-8")))
                save(self.root / "submission.json", value)
                state.update(status="terminated", termination_reason="submitted")
                result = {"accepted": True, "contacts": len(value["interactions"])}
            elif kind == "stop" and set(action) == {"type"}:
                state.update(status="terminated", termination_reason="stopped")
                result = {"accepted": True, "retained_initial": True}
            else: raise ValueError("Use shell(command), submit(path), or stop")
        except (ValueError, TypeError, OSError) as e:
            result = {"accepted": False, "error": str(e)}
        except BaseException:
            # Leave started receipt unresolved. Infrastructure failure is not reward zero.
            raise
        if state["actions_used"] >= state["max_actions"] and state["status"] == "active":
            state.update(status="terminated", termination_reason="action_budget")
        if state["status"] == "terminated" and state["termination_reason"] != "submitted":
            save(self.root / "submission.json", json.loads((self.root / "input/initial_contacts.json").read_text()))
        save(self.root / "state.json", state)
        result["episode"] = self.observation()
        entry.update(status="committed", result=result, finished_unix=time.time())
        save(journal, entry)
        return result


def evaluate(root):
    """Evaluator-only terminal reward; never returned as an exploration tool result."""
    import pose_contacts_protocol as protocol
    root = Path(root).resolve(); episode = Episode(root); episode.verify_inputs()
    state = episode.state()
    if state["status"] != "terminated": raise ValueError("Cannot evaluate an active/interrupted episode")
    if any(json.loads(p.read_text())["status"] != "committed" for p in (root / "actions").glob("*.json")):
        raise ValueError("Cannot score while an action receipt is unresolved")
    manifest = json.loads((root / "evaluator/provenance.json").read_text())
    if digest(protocol.__file__) != manifest["scorer_sha256"]: raise ValueError("Scorer changed")
    task_path = root / "evaluator/task.json"
    task = json.loads(task_path.read_text())
    source_task = Path(manifest["source"]) / "private/tasks" / (manifest["task_id"] + ".json")
    if digest(source_task) != manifest["source_task_sha256"] or task != json.loads(source_task.read_text()):
        raise ValueError("Evaluator task changed")
    initial = json.loads((root / "input/initial_contacts.json").read_text())
    final = validate_submission(strict_json((root / "submission.json").read_text()))
    before, after = protocol.score(initial, task), protocol.score(final, task)
    delta = {k: after[k] - before[k] for k in ("contact_f1", "distance_tolerant_f1")}
    result = {"baseline": before, "final": after, "delta": delta,
              "reward": sum(delta.values()) / 2, "termination_reason": state["termination_reason"],
              "submission_sha256": digest(root / "submission.json")}
    save(root / "evaluator/score.json", result)
    return result
