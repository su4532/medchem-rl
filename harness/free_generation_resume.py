"""Reviewed transport-only amendment: accept completed 429 reconnect notices.

This does not change prompts, model settings, scientific retry limits, or stored
answers. It preserves strict rejection of tool events and incomplete responses.
"""
import argparse
import json
from pathlib import Path
import re
import threading

from benchmark import digest, save
import free_generation as experiment

NOTICE = re.compile(r"^Reconnecting\.\.\. \d+/\d+ \(exceeded retry limit, last status: 429 Too Many Requests\)$")


def install():
    experiment.configure_transport()
    original_parser = experiment.transport.parse_completed_events
    def parse(events, returncode):
        return original_parser([e for e in events if not (e.get("type") == "error" and NOTICE.fullmatch(e.get("message", "")))], returncode)
    experiment.transport.parse_completed_events = parse
    original_call = experiment.transport.call
    gates = {"gpt-6-luna": threading.Semaphore(4), "gpt-6-astra": threading.Semaphore(8)}
    def call(runtime, request, prefix):
        with gates[request["model"]]:
            return original_call(runtime, request, prefix)
    experiment.transport.call = call


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(); root = args.root.resolve()
    amendment = dict(version="completed-429-notice-v1", code_sha256=digest(__file__),
        accepted_notice=NOTICE.pattern, concurrency={"luna": 4, "astra": 8},
        reason="Observed client 429 reconnect notices accompanying a completed tool-free answer. Retain and parse existing answer; do not resample.",
        scientific_settings_changed=False)
    path = root / "transport-amendment.json"
    experiment.immutable(path, amendment)
    install(); experiment.run(root, 16)
