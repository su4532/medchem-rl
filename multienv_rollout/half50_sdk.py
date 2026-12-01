"""Reuse frozen official-SDK transport in private module namespaces.

No existing harness module or running experiment is edited. The only adapted
interfaces are this protocol's policy, tools, public renderer, and audited wire
transform; authentication and native-call/usage evidence remain SDK-owned.
"""
import importlib.util
import json
import sys
from pathlib import Path

from . import half50_protocol as protocol

PROJECT = Path(__file__).resolve().parents[2]
HARNESS = PROJECT / "harness"
sys.path.insert(0, str(HARNESS))


def isolated_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, HARNESS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


native = isolated_module("_multienv_half50_native", "gap95_sdk.py")
native.tools = protocol.tools
native.render_input = protocol.render_input
native.POLICY_INSTRUCTIONS = protocol.SYSTEM
adapter = isolated_module("_multienv_half50_wire", "elite8_codex.py")
adapter.sdk = native
adapter.transform = protocol.transform
adapter.cache_key = protocol.cache_key
adapter.VERSION = protocol.VERSION


def prepare_runtime(directory):
    native.prepare_runtime(directory)
    (directory / "instructions.txt").write_text(protocol.SYSTEM+"\n")
    # The instruction-free frozen home has an empty MCP table. Legacy dotted
    # enabled=false flags would create incomplete server entries in this SDK.
    settings = json.loads((directory / "settings.json").read_text())
    settings = {k: v for k, v in settings.items() if not k.startswith("mcp_servers.")}
    (directory / "settings.json").write_text(json.dumps(settings, indent=2)+"\n")


call = adapter.call
require_isolation = native.require_isolation
