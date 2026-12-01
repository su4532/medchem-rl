"""Evaluator-owned two-mode runtime. Only observation()/step() go to a policy."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections import deque

from .data import PRIMARY_FIELDS, VERSION, fingerprint, primary_intervals, primary_values, ranked_decile, resolve_interval

INSTRUCTIONS = (
    "Recover as many distinct jointly qualifying compounds as possible within the fixed assay allowance. "
    "A joint qualifier is in the top 10% for primary potency AND in the top 10% for every named secondary objective. "
    "Each top decile uses ceil(0.10*n) ranks with all ties included: primary ranks all graph compounds; a secondary "
    "ranks compounds with a recorded, nonconflicting numeric measurement or bound for that exact assay and condition. "
    "The declared lower/higher direction defines better secondary values; higher primary pActivity is better. "
    "Bounds remain intervals; only membership established for every value consistent with the bounds qualifies. "
    "Missing secondary values are unknown, not negative outcomes. Only measurements actually purchased in this episode "
    "establish recovery; a qualifier needs primary and all required secondary measurements. Numerical thresholds, "
    "unmeasured outcomes, and success status stay hidden. Continue after the first hit to recover more compounds. "
    "There is one free starting potency result. The shared allowance floor(0.05*N) includes that result; each new "
    "potency or compound-endpoint assay costs one unit, a benchmark accounting convention rather than a price estimate. "
    "At mode stage choose potency or endpoint, or stop. Potency mode chooses an already potency-measured branch and "
    "an exact shortest-path distance of 1, 2, or 3, then assays one of ALL unmeasured choices in that shell. "
    "Intermediate and merely displayed structures are not measured and do not unlock branches. "
    "Endpoint mode assays one listed secondary endpoint of a previously potency-measured compound; only that endpoint "
    "is revealed. Lists express recorded-data support, not a recommendation. Unsupported, duplicate, and malformed "
    "requests do not spend assays. An unfavorable valid result does spend an assay. "
    "Return exactly one stage-appropriate action with a brief prospective rationale, one sentence of at most 40 words "
    "and 400 characters. Each decision may use a fresh call with this full observed ledger and saved decision sentences; "
    "prior hidden reasoning is not part of the observation. Numeric IDs carry no assay information."
)


class InvalidAction(ValueError):
    pass


def parse(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise InvalidAction("Duplicate JSON key")
            result[key] = value
        return result
    try:
        result = json.loads(text, object_pairs_hook=pairs,
            parse_constant=lambda _: (_ for _ in ()).throw(InvalidAction("Nonfinite JSON")))
    except (ValueError, TypeError) as exc:
        raise InvalidAction("Return exactly one valid JSON object") from exc
    if not isinstance(result, dict):
        raise InvalidAction("Expected one action object")
    return result


class Episode:
    def __init__(self, data, *, seed=0, budget=None):
        self.data = copy.deepcopy(data)
        data = self.data
        if data.get("protocol") != VERSION:
            raise ValueError("Unsupported multienv protocol")
        self.fingerprint = fingerprint(data)
        self.seed = seed
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.nodes = {n["id"]: n for n in data["nodes"]}
        if not self.nodes or len(self.nodes) != len(data["nodes"]):
            raise ValueError("Empty or duplicated compound table")
        for node in self.nodes.values():
            if not isinstance(node.get("smiles"), str) or not node["smiles"]:
                raise ValueError("A compound lacks a structure")
            m = node["measurement"]
            for field in ("p_activity", "p_activity_lower", "p_activity_upper"):
                v = m.get(field)
                if v is not None and (type(v) not in (float, int) or not math.isfinite(v)):
                    raise ValueError("Primary measurements must be finite")
            if m.get("p_activity") is not None and m.get("relation", "=") != "=":
                raise ValueError("A censored primary cannot also be exact")
            if all(m.get(k) is None for k in ("p_activity", "p_activity_lower", "p_activity_upper")):
                raise ValueError("A primary measurement is missing")
            lo, hi, v = m.get("p_activity_lower"), m.get("p_activity_upper"), m.get("p_activity")
            if lo is not None and hi is not None and lo > hi:
                raise ValueError("Reversed primary bounds")
            if v is not None and ((lo is not None and (v < lo or v == lo and m.get("p_activity_lower_strict")))
                                  or (hi is not None and (v > hi or v == hi and m.get("p_activity_upper_strict")))):
                raise ValueError("Exact primary conflicts with its bounds")
        self.adj = {node: set() for node in self.nodes}
        for edge in data["edges"]:
            a, b = edge["source"], edge["target"]
            if a not in self.adj or b not in self.adj or a == b:
                raise ValueError("Invalid structural edge")
            self.adj[a].add(b)
            self.adj[b].add(a)
        self.start_id = data["start_id"]
        if self.start_id not in self.nodes:
            raise ValueError("Starting compound missing")
        self.budget = data["total_budget"] if budget is None else budget
        if type(self.budget) is not int or not 1 <= self.budget <= data["total_budget"]:
            raise ValueError("Invalid assay allowance")
        material = f"multienv:{seed}:{data['environment_id']}:"
        ordered = sorted(self.nodes, key=lambda n: hashlib.sha256((material + self.nodes[n]["smiles"]).encode()).digest())
        self.to_id = {node: i + 1 for i, node in enumerate(ordered)}
        self.to_node = {i: node for node, i in self.to_id.items()}
        self.endpoints = data["endpoints"]
        for endpoint in self.endpoints.values():
            if set(endpoint["measurements"]) - self.nodes.keys():
                raise ValueError("Endpoint references compounds outside the environment")
            # Recompute from source records instead of trusting a saved rank/cache.
            endpoint["intervals"] = {}
            for node, records in endpoint["measurements"].items():
                interval, _ = resolve_interval(records)
                if interval is not None:
                    endpoint["intervals"][node] = interval
        self.objectives = copy.deepcopy(data["secondary_objectives"])
        if not self.objectives:
            raise ValueError("At least one secondary objective is required")
        self.primary_rank = ranked_decile(primary_intervals(data), "higher")
        self.joint = set(self.primary_rank["guaranteed"])
        self.joint_possible = set(self.primary_rank["possible"])
        self.secondary_ranks = {}
        for objective in self.objectives:
            key = objective["endpoint_id"]
            if key not in self.endpoints:
                raise ValueError("Secondary objective not in endpoint catalog")
            rank = ranked_decile(self.endpoints[key]["intervals"], objective["direction"])
            if not rank["population"]:
                raise ValueError("Secondary objective has no rankable measurements")
            self.secondary_ranks[key] = rank
            self.joint &= set(rank["guaranteed"])
            self.joint_possible &= set(rank["possible"])
        self.measured = [self.start_id]
        self.secondary_measured = []
        self.stage, self.branch, self.stopped = "mode", None, False
        self.history, self.events, self.requests, self.cache = [], [], {}, {}

    @property
    def assays_used(self):
        return len(self.measured) + len(self.secondary_measured)

    @property
    def revision(self):
        return len(self.events)

    def distances(self, source):
        if source not in self.cache:
            distances, queue = {source: 0}, deque([source])
            while queue:
                node = queue.popleft()
                for nxt in sorted(self.adj[node]):
                    if nxt not in distances:
                        distances[nxt] = distances[node] + 1
                        queue.append(nxt)
            self.cache[source] = distances
        return self.cache[source]

    def shell(self, source, distance):
        measured = set(self.measured)
        return sorted((n for n, d in self.distances(source).items() if d == distance and n not in measured), key=self.to_id.get)

    def branch_options(self):
        result = []
        for node in self.measured:
            jumps = [k for k in (1, 2, 3) if self.shell(node, k)]
            if jumps:
                result.append(dict(compound_id=self.to_id[node], available_exact_jumps=jumps))
        return result

    def endpoint_options(self):
        already = set(self.secondary_measured)
        return [dict(compound_id=self.to_id[node], available_endpoints=keys)
                for node in self.measured if (keys := [key for key, ep in sorted(self.endpoints.items())
                    if node in ep["measurements"] and (node, key) not in already])]

    @property
    def terminal(self):
        if self.stopped:
            return "model_stop"
        if self.assays_used >= self.budget:
            return "budget_exhausted"
        if not self.branch_options() and not self.endpoint_options():
            return "no_legal_assays"
        return None

    def _secondary_result(self, node, key):
        # Explicit allowlist: never forward source rows, aliases, or evaluator ranks.
        return [dict(raw_value=r["raw_value"], reported_unit=r["unit"], relation=r["relation"],
                     value_kind=r["value_kind"], numeric=copy.deepcopy(r.get("canonical_numeric")),
                     category_definitions=r.get("category_definitions", ""))
                for r in self.endpoints[key]["measurements"][node]]

    def observation(self):
        ledger = [dict(compound_id=self.to_id[n], smiles=self.nodes[n]["smiles"],
            potency={k: self.nodes[n]["measurement"].get(k) for k in PRIMARY_FIELDS}) for n in self.measured]
        secondary = [dict(compound_id=self.to_id[n], endpoint_id=key, measurements=self._secondary_result(n, key))
                     for n, key in self.secondary_measured]
        value = dict(protocol=VERSION, task=INSTRUCTIONS, stage=self.stage, revision=self.revision,
            environment_compounds=len(self.nodes), total_assay_allowance=self.budget,
            assays_used_including_free_start=self.assays_used, assays_remaining=self.budget-self.assays_used,
            costs=dict(potency=1, endpoint=1, choose_mode=0, branch=0),
            primary_context=copy.deepcopy(self.data["public_context"]),
            secondary_objectives=copy.deepcopy(self.objectives),
            endpoint_catalog=[dict(endpoint_id=key, **{k: ep[k] for k in ("name", "target", "unit", "conditions")})
                              for key, ep in sorted(self.endpoints.items())],
            potency_history=ledger, endpoint_history=secondary, prior_decisions=copy.deepcopy(self.history),
            terminated=self.terminal is not None, termination_reason=self.terminal)
        if value["terminated"]:
            return value
        if self.stage == "mode":
            value["available_modes"] = (["potency"] if self.branch_options() else []) + (["endpoint"] if self.endpoint_options() else [])
            value["stop_allowed"] = True
        elif self.stage == "potency_branch":
            value["branch_options"] = self.branch_options()
        elif self.stage == "potency_selection":
            value["selected_branch"] = copy.deepcopy(self.branch)
            node = self.to_node[self.branch["branch_compound_id"]]
            value["available_choices"] = [dict(compound_id=self.to_id[n], smiles=self.nodes[n]["smiles"])
                for n in self.shell(node, self.branch["exact_jumps"])]
        elif self.stage == "endpoint_selection":
            value["available_choices"] = self.endpoint_options()
        return value

    def step(self, action, *, request_id=None, expected_revision=None):
        action = copy.deepcopy(action)
        if not isinstance(action, dict):
            raise InvalidAction("Expected an action object")
        if request_id is not None:
            if not isinstance(request_id, str) or not request_id or len(request_id) > 128:
                raise InvalidAction("Invalid request ID")
            if request_id in self.requests:
                saved = self.requests[request_id]
                if saved["action"] != action:
                    raise InvalidAction("Request ID already committed with another action")
                return copy.deepcopy(saved["response"])
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision != self.revision):
            raise InvalidAction("Stale observation revision")
        if self.terminal:
            raise InvalidAction("Episode already ended")
        rationale = action.get("rationale")
        if (not isinstance(rationale, str) or not rationale.strip() or len(rationale) > 400
                or len(rationale.split()) > 40 or "\n" in rationale or "\r" in rationale
                or len(re.findall(r"(?<!\d)[.!?]|[.!?](?!\d)", rationale)) > 1
                or re.search(r"[.!?]\s+\S", rationale)):
            raise InvalidAction("Provide one short prospective rationale sentence")
        kind, keys = action.get("action"), set(action)
        result = None
        if self.stage == "mode" and kind == "stop" and keys == {"action", "rationale"}:
            self.stopped = True
        elif self.stage == "mode" and kind == "choose_mode" and keys == {"action", "mode", "rationale"}:
            mode = action["mode"]
            if mode not in self.observation()["available_modes"]:
                raise InvalidAction("Choose a listed assay mode")
            self.stage = "potency_branch" if mode == "potency" else "endpoint_selection"
        elif self.stage == "potency_branch" and kind == "branch" and keys == {"action", "branch_compound_id", "exact_jumps", "rationale"}:
            b, k = action["branch_compound_id"], action["exact_jumps"]
            node = self.to_node.get(b) if type(b) is int else None
            if node not in self.measured or type(k) is not int or k not in (1, 2, 3) or not self.shell(node, k):
                raise InvalidAction("Choose a listed measured branch and exact distance")
            self.branch = dict(branch_compound_id=b, exact_jumps=k)
            self.stage = "potency_selection"
        elif self.stage == "potency_selection" and kind == "assay_potency" and keys == {"action", "compound_id", "rationale"}:
            cid = action["compound_id"]
            node = self.to_node.get(cid) if type(cid) is int else None
            branch = self.to_node[self.branch["branch_compound_id"]]
            if node not in self.shell(branch, self.branch["exact_jumps"]):
                raise InvalidAction("Choose a listed unmeasured potency candidate")
            self.measured.append(node)
            self.branch, self.stage = None, "mode"
            result = dict(mode="potency", compound_id=cid,
                measurement={k: self.nodes[node]["measurement"].get(k) for k in PRIMARY_FIELDS})
        elif self.stage == "endpoint_selection" and kind == "assay_endpoint" and keys == {"action", "compound_id", "endpoint_id", "rationale"}:
            cid, key = action["compound_id"], action["endpoint_id"]
            node = self.to_node.get(cid) if type(cid) is int else None
            if (node not in self.measured or not isinstance(key, str) or key not in self.endpoints
                    or node not in self.endpoints[key]["measurements"] or (node, key) in self.secondary_measured):
                raise InvalidAction("Choose a listed unmeasured compound-endpoint pair")
            self.secondary_measured.append((node, key))
            self.stage = "mode"
            result = dict(mode="endpoint", compound_id=cid, endpoint_id=key,
                measurements=self._secondary_result(node, key))
        else:
            raise InvalidAction("Action or fields do not match the current stage")
        self.history.append(action)
        self.events.append(dict(action=action, request_id=request_id))
        response = dict(assay_cost=1 if result else 0, result=result, observation=self.observation())
        if request_id is not None:
            self.requests[request_id] = dict(action=action, response=copy.deepcopy(response))
        return response

    def state(self):
        return dict(protocol=VERSION, environment_fingerprint=self.fingerprint, seed=self.seed,
                    budget=self.budget, events=copy.deepcopy(self.events))

    @classmethod
    def restore(cls, data, state):
        if state["protocol"] != VERSION or state["environment_fingerprint"] != fingerprint(data):
            raise ValueError("Resume requires the identical protocol and private environment")
        episode = cls(data, seed=state["seed"], budget=state["budget"])
        for event in state["events"]:
            episode.step(event["action"], request_id=event["request_id"])
        if episode.state() != state:
            raise ValueError("State replay mismatch")
        return episode

    def evaluate(self):
        """Private evaluator output; never append to a continuing policy's input."""
        acquired = set(self.secondary_measured)
        fully_profiled = {n for n in self.measured if all((n, o["endpoint_id"]) in acquired for o in self.objectives)}
        recovered = self.joint & fully_profiled
        exact = primary_values(self.data)
        elite = {n for n, v in exact.items() if v >= max(exact.values()) - math.log10(3) - 1e-10} if exact else set()
        status = "nonempty_certified" if self.joint else "censoring_unresolved" if self.joint_possible else "empty_certified"
        return dict(protocol=VERSION, objective="top-decile-intersection-with-interval-certification",
            joint_objective_status=status, certified_joint_compounds=len(self.joint), possible_joint_compounds=len(self.joint_possible),
            recovered_joint_compounds=len(recovered), joint_success=bool(recovered),
            joint_recall_percent=100*len(recovered)/len(self.joint) if self.joint else None,
            reward=len(recovered)/len(self.joint) if self.joint else None,
            recall_scope="Certified joint set among recorded-data endpoint populations; missing labels are unknown; not full-population joint recall.",
            potency_elite_count=len(elite), recovered_potency_elites=len(elite & set(self.measured)),
            potency_elite_recall_percent=100*len(elite & set(self.measured))/len(elite) if elite else None,
            primary_top_decile_count=len(self.primary_rank["guaranteed"]),
            primary_top_decile_recovered=len(set(self.primary_rank["guaranteed"]) & set(self.measured)),
            fully_profiled_compounds=len(fully_profiled), potency_measurements_including_start=len(self.measured),
            endpoint_measurements=len(self.secondary_measured), assays_used_including_start=self.assays_used,
            assay_budget_including_start=self.budget, remaining_budget=self.budget-self.assays_used,
            termination_reason=self.terminal, primary_rank=copy.deepcopy(self.primary_rank),
            secondary_ranks=copy.deepcopy(self.secondary_ranks),
            certified_joint_node_ids=sorted(self.joint), recovered_joint_node_ids=sorted(recovered))
