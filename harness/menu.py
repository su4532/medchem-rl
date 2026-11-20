"""Private controller for measured-compound, fixed-menu selection.

Only observation()/step() return policy-safe objects. The controller, its pool,
state(), and evaluation() must stay outside the model worker's filesystem.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import random
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pilot"))
from medchem_env.runtime import Episode, InvalidAction, MeasuredPool

VERSION = "balanced-menu-v1"
ACTION_ERROR = "Choose one ID from the current menu."
METADATA_KEYS = ("target", "organism", "variant", "endpoint", "unit")
CONTEXT_KEYS = ("program_goal", "assay_description", "assay_conditions",
                "measured_objective", "scope")
CONTEXT_SCHEMA = "assay-context-v1"
MEASUREMENT_KEYS = (
    "p_activity", "p_activity_lower", "p_activity_upper",
    "p_activity_lower_strict", "p_activity_upper_strict",
)


class MenuEpisode:
    def __init__(self, pool: MeasuredPool, *, budget=20, menu_size=8, seed=0,
                 start_id=None, feedback=True, id_key=None, task_context=None):
        if type(menu_size) is not int or menu_size < 1:
            raise ValueError("menu_size must be a positive integer")
        if type(seed) is not int or type(feedback) is not bool:
            raise ValueError("seed must be an integer; feedback must be boolean")
        self.pool, self.menu_size, self.seed = pool, menu_size, seed
        self.feedback = feedback
        self.task_context = copy.deepcopy(task_context)
        if task_context is not None:
            if (not isinstance(task_context, dict) or set(task_context) != set(CONTEXT_KEYS)
                    or any(not isinstance(v, str) or not v.strip() for v in task_context.values())):
                raise ValueError("Task context requires the reviewed public fields only")
        self.id_key = id_key if id_key is not None else secrets.token_hex(32)
        if not isinstance(self.id_key, str) or not self.id_key:
            raise ValueError("A nonempty private ID key is required")
        exact_starts = sorted(
            (s for s in pool.starts if pool.nodes[s]["measurement"].get("p_activity") is not None),
            key=self._structure,
        )
        if not exact_starts:
            raise ValueError("At least one declared exact start is required")
        start_id = random.Random(seed).choice(exact_starts) if start_id is None else start_id
        if start_id not in exact_starts:
            raise ValueError("Start must be a declared compound with an exact result")
        self.episode = Episode(pool, budget=budget, seed=seed, start_id=start_id)
        self._ids = {s: "C_" + hmac.new(self.id_key.encode(), self._structure(s).encode(),
                                       hashlib.sha256).hexdigest()[:20] for s in pool.nodes}
        if len(set(self._ids.values())) != len(self._ids):
            raise ValueError("Compound identities are not unique")
        self._menu = []
        self._menu_history = []  # Private: includes sampled witnesses and short-menu flags.
        self._make_menu()

    def _structure(self, node_id):
        return self.pool.nodes[node_id]["smiles"]

    def _edit(self, parent, candidate):
        """One deterministic structural witness per pair; never inspect labels.

        The site bucket is the pre-existing fixed-scaffold R position. Edit-class
        buckets are coarse, explicitly defined conventions, not reaction types.
        """
        choices = []
        for edge in self.pool.edges[tuple(sorted((parent, candidate)))]:
            edit, series = edge.get("edit", {}), edge.get("series_edit", {})
            kind = edit.get("kind")
            if kind == "single_tetrahedral_stereocenter_flip":
                site = "stereo:" + json.dumps(series.get("changed_R_labels", []), sort_keys=True)
                choices.append((site, "stereo", {"kind": "stereochemical_change"}))
            elif kind == "single_substituent_replacement":
                site = series.get("changed_R_label")
                if not isinstance(site, str) or not site:
                    raise ValueError("Substitution lacks a fixed-scaffold site")
                witnesses = edit.get("witnesses", [])
                if not witnesses:
                    raise ValueError("Substitution lacks a structural witness")
                witness = min(witnesses, key=lambda w: (
                    -w["core_heavy_atoms"], w["shared_core"],
                    tuple(sorted((w["source_variable"], w["target_variable"]))),
                ))
                left, right = ("source", "target") if edge["source"] == parent else ("target", "source")
                n_from = witness[left + "_variable_heavy_atoms"]
                n_to = witness[right + "_variable_heavy_atoms"]
                category = ("add_from_H" if n_from == 0 else "remove_to_H" if n_to == 0
                            else "grow" if n_to > n_from else "shrink" if n_to < n_from
                            else "same_size_replace")
                choices.append((site, category, {
                    "kind": "substitution",
                    "from_fragment": witness[left + "_variable"],
                    "to_fragment": witness[right + "_variable"],
                }))
            else:
                raise ValueError("Unsupported structural edit kind")
        return min(choices, key=lambda x: (x[0], x[1], json.dumps(x[2], sort_keys=True)))

    def _make_menu(self):
        self._menu = []
        if self.episode.termination_reason is not None:
            return
        observed = set(self.episode.selected_ids)
        # Hierarchy: observed parent -> R site -> coarse edit class -> molecule.
        # An analogue-rich bucket gets no extra weight because it contains more nodes.
        buckets = {}
        witnesses = {}
        for parent in sorted(observed, key=self._structure):
            for candidate in sorted(self.pool.adjacency[parent] - observed, key=self._structure):
                site, category, witness = self._edit(parent, candidate)
                buckets.setdefault(parent, {}).setdefault(site, {}).setdefault(category, set()).add(candidate)
                witnesses[parent, candidate] = witness
        available_count = len(set().union(*(self.pool.adjacency[p] for p in observed)) - observed)
        # Separate per-round RNG: repeat observations and invalid actions cannot reroll.
        material = json.dumps([VERSION, self.seed, [self._structure(s) for s in self.episode.selected_ids]])
        rng = random.Random(int(hashlib.sha256(material.encode()).hexdigest(), 16))
        selected = set()
        while len(selected) < min(self.menu_size, available_count):
            active = {}
            for parent, sites in buckets.items():
                for site, categories in sites.items():
                    for category, candidates in categories.items():
                        remaining = candidates - selected
                        if remaining:
                            active.setdefault(parent, {}).setdefault(site, {})[category] = remaining
            parent = rng.choice(sorted(active, key=self._structure))
            site = rng.choice(sorted(active[parent]))
            category = rng.choice(sorted(active[parent][site]))
            candidate = rng.choice(sorted(active[parent][site][category], key=self._structure))
            selected.add(candidate)
            self._menu.append({"candidate": candidate, "parent": parent,
                               "site": site, "category": category,
                               "edit": witnesses[parent, candidate]})
        rng.shuffle(self._menu)
        self._menu_history.append({"query_count": self.episode.query_count,
                                   "short_menu": len(self._menu) < self.menu_size,
                                   "entries": copy.deepcopy(self._menu)})

    def observation(self):
        observed = []
        for i, node_id in enumerate(self.episode.selected_ids):
            node = {"id": self._ids[node_id], "smiles": self._structure(node_id)}
            if i == 0 or self.feedback:
                measurement = self.pool.nodes[node_id]["measurement"]
                node["measurement"] = {k: copy.deepcopy(measurement[k]) for k in MEASUREMENT_KEYS if k in measurement}
                node["measurement"]["kind"] = "exact" if measurement.get("p_activity") is not None else "censored"
            else:
                node["measurement"] = None
            observed.append(node)
        result = {
            "protocol": VERSION,
            "task": {k: copy.deepcopy(self.pool.data.get("metadata", {})[k])
                     for k in METADATA_KEYS if k in self.pool.data.get("metadata", {})},
            "objective": "Select compounds to maximize measured pActivity (higher is better). Bounds are not exact values.",
            "feedback": "after_each_selection" if self.feedback else "initial_result_only",
            "query_count": self.episode.query_count,
            "remaining_budget": self.episode.budget - self.episode.query_count,
            "observed": observed,
            "candidates": [{"id": self._ids[e["candidate"]], "smiles": self._structure(e["candidate"]),
                            "parent_id": self._ids[e["parent"]], "edit": copy.deepcopy(e["edit"])} for e in self._menu],
            "terminated": self.episode.termination_reason is not None,
            "termination_reason": self.episode.termination_reason,
        }
        if self.feedback:
            result["best_p_activity"] = self.episode.best_p_activity
        if self.task_context is not None:
            result["context_schema"] = CONTEXT_SCHEMA
            result["task"]["context"] = copy.deepcopy(self.task_context)
        return result

    def step(self, request):
        if not isinstance(request, dict) or set(request) != {"action"} or not isinstance(request["action"], str):
            raise InvalidAction(ACTION_ERROR)
        match = next((e for e in self._menu if self._ids[e["candidate"]] == request["action"]), None)
        if match is None or self.episode.termination_reason is not None:
            raise InvalidAction(ACTION_ERROR)
        transition = self.episode.step(match["candidate"])
        self._make_menu()
        result = {"action": request["action"], "observation": self.observation()}
        if self.feedback:
            result["reward"] = transition["reward"]
        return result

    def state(self):
        result = {"protocol": VERSION, "environment_sha256": self.pool.fingerprint,
                "budget": self.episode.budget, "menu_size": self.menu_size,
                "seed": self.seed, "id_key": self.id_key, "feedback": self.feedback,
                "selected_ids": list(self.episode.selected_ids)}
        if self.task_context is not None:
            result["task_context"] = copy.deepcopy(self.task_context)
        return result

    @classmethod
    def restore(cls, pool, state):
        if state.get("protocol") != VERSION or state.get("environment_sha256") != pool.fingerprint:
            raise ValueError("Saved episode does not match the environment/protocol")
        selected = state["selected_ids"]
        episode = cls(pool, budget=state["budget"], menu_size=state["menu_size"], seed=state["seed"],
                      start_id=selected[0], feedback=state["feedback"], id_key=state["id_key"],
                      task_context=state.get("task_context"))
        for candidate in selected[1:]:
            if candidate not in episode._ids:
                raise ValueError("Invalid saved action")
            episode.step({"action": episode._ids[candidate]})
        return episode

    def evaluation(self):
        """Private diagnostic metrics, never a model response."""
        result = self.episode.evaluation()
        result.update({"protocol": VERSION, "menu_size": self.menu_size, "feedback": self.feedback,
                       "short_menu_rounds": sum(x["short_menu"] for x in self._menu_history),
                       "menus_presented": len(self._menu_history),
                       "ceiling_qualification": "Pool/graph optima are reference ceilings, not proven attainable under sampled menus.",
                       "selection_bias_qualification": "Balanced menus reduce visible branch-size signals; historical candidate availability and shortage remain informative."})
        return result
