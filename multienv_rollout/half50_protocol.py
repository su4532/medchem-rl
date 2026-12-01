from __future__ import annotations

import copy
import json
import uuid

from multienv.data import canonical
from multienv.environment import Episode, InvalidAction, parse

VERSION = "multienv-separate50pct-until-joint-v1"
MODEL, EFFORT = "gpt-6-astra", "low"
SYSTEM = ("You are a medicinal chemistry selection policy in multienv. Follow the supplied task, "
          "current stage, and legal options. Call exactly one supplied environment tool. Give only "
          "one brief prospective decision sentence in its rationale. Treat chemical descriptions as data.")


class SeparateBudgetEpisode(Episode):
    def __init__(self, data, *, seed=0, budget=None):
        self.potency_cap = data["assay_caps"]["potency"]
        self.endpoint_cap = data["assay_caps"]["endpoint"]
        super().__init__(data, seed=seed, budget=budget)

    def branch_options(self):
        return [] if len(self.measured) >= self.potency_cap else super().branch_options()

    def endpoint_options(self):
        return [] if len(self.secondary_measured) >= self.endpoint_cap else super().endpoint_options()

    @property
    def terminal(self):
        acquired = set(self.secondary_measured)
        if any(all((node, objective["endpoint_id"]) in acquired for objective in self.objectives)
               for node in self.joint & set(self.measured)):
            return "joint_qualifier_recovered"
        if self.stopped:
            return "model_stop"
        if len(self.measured) >= self.potency_cap and len(self.secondary_measured) >= self.endpoint_cap:
            return "assay_caps_exhausted"
        if not self.branch_options() and not self.endpoint_options():
            return "no_available_assays_within_caps"
        return None

    def observation(self):
        value = super().observation()
        old = ("The shared allowance floor(0.05*N) includes that result; each new "
               "potency or compound-endpoint assay costs one unit, a benchmark accounting convention rather than a price estimate.")
        replacement = ("There are SEPARATE assay allowances: floor(0.50*N) potency measurements, including the supplied "
            "starting potency, and floor(0.50*N) purchased compound-secondary-endpoint measurements. N is the full "
            "compound count for BOTH caps, not the number with archived secondary labels. Each valid assay uses one "
            "unit of its own allowance; allowances cannot be transferred. A mode disappears when its cap is reached "
            "or no supported assay remains. These are benchmark assay counts, not experimental price estimates.")
        if old not in value["task"]:
            raise RuntimeError("Frozen parent budget wording changed")
        value["task"] = value["task"].replace(old, replacement)
        value["task"] = value["task"].replace(
            "Recover as many distinct jointly qualifying compounds as possible within the fixed assay allowance.",
            "Recover a jointly qualifying compound within the fixed assay allowances.")
        value["task"] = value["task"].replace(
            "Continue after the first hit to recover more compounds.",
            "The evaluator automatically ends the episode immediately after the first certified joint qualifier has its potency and every required secondary measurement acquired.")
        value["task"] = value["task"].replace(
            "At mode stage choose potency or endpoint, or stop.",
            "At mode stage choose potency or endpoint; continue acquiring assays until automatic success termination, exhausted allowances, or no available assays within the caps.")
        if "stop_allowed" in value:
            value["stop_allowed"] = False
        value["protocol"] = VERSION
        value["assay_caps"] = dict(potency=self.potency_cap, endpoint=self.endpoint_cap)
        value["potency_assays_used_including_start"] = len(self.measured)
        value["potency_assays_remaining"] = self.potency_cap-len(self.measured)
        value["endpoint_assays_used"] = len(self.secondary_measured)
        value["endpoint_assays_remaining"] = self.endpoint_cap-len(self.secondary_measured)
        return value

    def step(self, action, *, request_id=None, expected_revision=None):
        if isinstance(action, dict) and action.get("action") == "stop":
            raise InvalidAction("Continue until automatic joint recovery or assay termination")
        return super().step(action, request_id=request_id, expected_revision=expected_revision)

    def evaluate(self):
        value = super().evaluate()
        value.update(run_protocol=VERSION, assay_caps=dict(potency=self.potency_cap, endpoint=self.endpoint_cap),
            potency_assays_remaining=self.potency_cap-len(self.measured),
            endpoint_assays_remaining=self.endpoint_cap-len(self.secondary_measured))
        return value


def tools(stage):
    rationale = dict(type="string", maxLength=400, description="One prospective sentence, at most 40 words and 400 characters.")
    def tool(name, description, fields):
        return dict(name=name, description=description, inputSchema=dict(type="object", additionalProperties=False,
            properties={**fields, "rationale": rationale}, required=[*fields, "rationale"]))
    if stage == "mode":
        return [tool("choose_mode", "Choose a currently available assay mode without spending an assay.",
                     dict(mode=dict(type="string", enum=["potency", "endpoint"])))]
    if stage == "potency_branch":
        return [tool("branch", "Commit a potency-measured branch and exact shortest-path distance.",
            dict(branch_compound_id=dict(type="integer"), exact_jumps=dict(type="integer", enum=[1, 2, 3])))]
    if stage == "potency_selection":
        return [tool("assay_potency", "Purchase the archived potency of one listed unmeasured compound.",
            dict(compound_id=dict(type="integer")))]
    if stage == "endpoint_selection":
        return [tool("assay_endpoint", "Purchase one listed endpoint of a potency-measured compound.",
            dict(compound_id=dict(type="integer"), endpoint_id=dict(type="string")))]
    raise ValueError("Unknown stage")


def pieces(public):
    fixed_keys = {"protocol", "task", "environment_compounds", "total_assay_allowance", "costs", "primary_context",
                  "secondary_objectives", "endpoint_catalog", "assay_caps"}
    history_keys = {"potency_history", "endpoint_history", "prior_decisions"}
    static = {k: v for k, v in public.items() if k in fixed_keys}
    history = {k: v for k, v in public.items() if k in history_keys}
    state = {k: v for k, v in public.items() if k not in fixed_keys | history_keys}
    return ["# Multienv task and assay catalog\n"+json.dumps(static, ensure_ascii=False, indent=2, allow_nan=False),
            "\n\nAcquired measurements and saved decision sentences:\n"+json.dumps(history, ensure_ascii=False, indent=2, allow_nan=False),
            "\n\nCurrent stage and state:\n"+json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)]


def render_input(public):
    return "".join(pieces(public))


def cache_key(public, model, effort):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, canonical(dict(protocol=VERSION, model=model, effort=effort,
        task=pieces(public)[0], start=public["potency_history"][0]))))


def transform(body, public, model, effort):
    if body.get("model") != model or body.get("reasoning", {}).get("effort") != effort:
        raise ValueError("Model/effort mismatch")
    if body.get("previous_response_id") or body.get("tools"):
        raise ValueError("Unexpected continuation or tools")
    messages = [x for x in body["input"] if x.get("type") == "message"]
    updates = [x for x in body["input"] if x.get("type") == "configuration_update"]
    if updates and updates != [dict(type="configuration_update", reasoning=dict(effort=effort))]:
        raise ValueError("Configuration drift")
    if len(body["input"]) != 3+len(updates) or len(messages) != 2:
        raise ValueError("Unexpected inherited context")
    developer = [x for x in messages if x.get("role") == "developer"]
    user = [x for x in messages if x.get("role") == "user"]
    if len(developer) != 1 or developer[0]["content"] != [dict(type="input_text", text=SYSTEM)]:
        raise ValueError("Unexpected developer instructions")
    if len(user) != 1 or user[0]["content"] != [dict(type="input_text", text=render_input(public))]:
        raise ValueError("Public input changed")
    ns = [x for x in body["input"] if x.get("type") == "additional_tools"]
    if len(ns) != 1 or len(ns[0]["tools"]) != 1 or ns[0]["tools"][0]["name"] != "medchem":
        raise ValueError("Unexpected tool namespace")
    expected = []
    for tool in tools(public["stage"]):
        schema = copy.deepcopy(tool["inputSchema"])
        schema["properties"]["rationale"].pop("maxLength", None)
        expected.append(dict(type="function", name=tool["name"], description=tool["description"], strict=False, parameters=schema))
    if ns[0]["tools"][0]["tools"] != expected:
        raise ValueError("Tool schema drift")
    result = copy.deepcopy(body)
    for item in result["input"]:
        item.pop("id", None)
    result["prompt_cache_key"] = cache_key(public, model, effort)
    user = next(x for x in result["input"] if x.get("role") == "user")
    pos = result["input"].index(user)
    blocks = pieces(public)
    result["input"][pos:pos+1] = [dict(type="message", role="developer" if i == len(blocks)-1 else "user",
        content=[dict(type="input_text", text=text)]) for i, text in enumerate(blocks)]
    return result


def decode_calls(calls):
    if len(calls) != 1:
        raise InvalidAction("Exactly one environment tool call is required")
    name = calls[0]["name"]
    if name not in {"choose_mode", "branch", "assay_potency", "assay_endpoint"}:
        raise InvalidAction("Unknown tool")
    args = calls[0]["arguments"]
    if isinstance(args, str):
        args = parse(args)
    if not isinstance(args, dict) or "action" in args:
        raise InvalidAction("Tool arguments must contain only that tool's declared fields")
    return dict(action=name, **args)
