"""Public-observation adapter around the existing balanced-menu controller."""
import copy
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "harness"))
from menu import MenuEpisode, MeasuredPool

LETTERS = "ABCDEFGH"


def split_model_reply(text, thinking=False):
    """Only the final answer can be an action; JSON inside reasoning is inert."""
    if not thinking:
        return None, text.strip()
    if text.count("</think>") != 1:
        raise ValueError("Expected one completed reasoning block")
    reasoning, answer = text.split("</think>", 1)
    reasoning = reasoning.strip().removeprefix("<think>").strip()
    if "<think>" in reasoning or "<think>" in answer:
        raise ValueError("Unexpected reasoning delimiter")
    return reasoning, answer.strip()


def contact_vector(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("Wrong contact vector")
    if any(type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1 for p in values):
        raise ValueError("Invalid probability")
    return values


def parse_object(text):
    text = text.strip()
    if text.startswith("```"):
        if "\n" not in text or not text.endswith("```"):
            raise ValueError("Incomplete JSON fence")
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected an object")
    return value


class Campaign:
    def __init__(self, data_dir, name, seed, horizon=3, contacts=False, *, allow_stop=False, thinking=False, prompt_version="legacy", prompt_json_encoding="unicode"):
        if prompt_version not in {"legacy", "explicit-v3"}:
            raise ValueError("Unknown prompt version")
        self.prompt_version = prompt_version
        if prompt_json_encoding not in {"ascii", "unicode"}:
            raise ValueError("Unknown prompt JSON encoding")
        self.prompt_json_encoding = prompt_json_encoding
        data_dir = Path(data_dir)
        self.manifest = json.loads((data_dir / "manifest.json").read_text())
        entry = self.manifest["environments"][name]
        raw = (data_dir / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Environment hash changed")
        data = json.loads(raw)
        self.contacts = json.loads((data_dir / "contacts.private.json").read_text()) if contacts else None
        start = None
        if self.contacts:
            if name != "pim1":
                raise ValueError("Contact evidence is matched only to PIM1")
            start = self.contacts["start_node"]
            if start not in data["starts"]:
                data["starts"].append(start)
        self.controller = MenuEpisode(MeasuredPool(data), seed=seed, start_id=start,
            budget=horizon, menu_size=8, task_context=entry["task_context"],
            id_key=hashlib.sha256(f"rl-smoke:{name}:{seed}:{contacts}".encode()).hexdigest())
        self.initial = self.controller.observation()["best_p_activity"]
        self.transitions = []
        self.invalid = False
        self.allow_stop, self.thinking = allow_stop, thinking
        self.stopped = False
        self.stop_probabilities = None
        self.generation_failure = None

    def adapter_state(self):
        return {"stopped": self.stopped, "stop_probabilities": self.stop_probabilities,
                "invalid": self.invalid, "generation_failure": self.generation_failure}

    def observation(self):
        obs = copy.deepcopy(self.controller.observation())
        # Letters are merely aliases for the eight supplied IDs, independent of labels.
        for i, candidate in enumerate(obs["candidates"]):
            candidate["choice"] = LETTERS[i]
        if self.allow_stop:
            obs["available_actions"] = {"measure": [c["choice"] for c in obs["candidates"]], "stop": "STOP"}
            if obs["terminated"]:
                obs["available_actions"] = {"measure": [], "stop": None}
            if self.stopped or self.invalid or self.generation_failure:
                obs.update(terminated=True, termination_reason="model_stop" if self.stopped else
                           self.generation_failure or "invalid_action", candidates=[],
                           available_actions={"measure": [], "stop": None})
        return obs

    def prompt_json(self, value, *, compact=True):
        """Serialize model-visible data; ASCII mode reproduces historical inputs."""
        return json.dumps(value, ensure_ascii=self.prompt_json_encoding == "ascii",
                          separators=(",", ":") if compact else None)

    def observation_prompt(self):
        return self.prompt_json(self.observation())

    def initial_prompt(self):
        if self.prompt_version == "explicit-v3":
            context = ('Public contact task and reference geometry:\n' +
                       self.prompt_json(self.contacts["public"]) + '\n') if self.contacts else ''
            return context + self.observation_prompt()
        instructions = ('You are selecting measured chemical analogs in a medicinal chemistry campaign. '
            'Use only the current menu and revealed assay observations. Higher pActivity is better. '
            'For each assay request, return only JSON {"action":"A"}, replacing A with one current '
            'candidate choice letter. Letters refer to the current menu only. No other actions or tools exist. '
            'Optimize the best exact potency within the query budget; bounds are not point values.\n')
        if self.thinking:
            instructions = instructions.replace('return only JSON', 'reason about the revealed SAR and alternatives, then put only JSON in your final answer')
        if self.allow_stop:
            instructions = instructions.replace('No other actions or tools exist.', 'No external tools are available.')
            instructions += ('You may end the rollout now or after any result with {"action":"STOP"}. '
                'STOP is not an assay and reveals no new measurements. Your reward is the best potency gain '
                'already achieved; unused assay budget has no bonus or penalty. No further turns follow STOP.\n')
        if self.contacts:
            instructions += ('You will also revise contact probabilities for an evaluation ligand after the assays. '
                             'The reference geometry below is for a different ligand; use it as a starting hypothesis.\n'
                             + self.prompt_json(self.contacts["public"]) + '\n')
            if self.allow_stop:
                instructions += ('In contact mode, STOP may include "probabilities": [one number per residue in the given order]. '
                    'If omitted, retain the provided initial contact probabilities. These final probabilities are scored when you stop.\n')
        return instructions + self.observation_prompt()

    def system_prompt(self):
        if self.prompt_version == "legacy":
            return None
        prompt = (Path(__file__).parent / "prompts/explicit-v3.txt").read_text().strip()
        if not self.allow_stop:
            raise ValueError("explicit-v3 is specified for the existing STOP-enabled task")
        if self.contacts:
            prompt += ('\n\nThis episode also scores a contact-probability prediction for the evaluation ligand. '
                'Its SMILES and the reference ligand SMILES are public in the initial contact task. '
                'The reference geometry belongs to the reference ligand; the true evaluation contacts are hidden. '
                'After the assay budget, return {"probabilities":[...]} in the given residue order. '
                'You may revise the public initial probabilities or retain them if you have no supported revision. '
                'Contact reward is improvement in Brier score relative to that initial hypothesis. '
                'If you end earlier with STOP, you may include "probabilities" in that same action object; '
                'omitting them retains the public initial probabilities and yields zero contact improvement. '
                'STOP ends the entire episode, so there is no extra prediction turn after it.')
        return prompt

    def initial_messages(self, user_content=None):
        content = self.initial_prompt() if user_content is None else user_content
        messages = [{"role":"user", "content":content}]
        system = self.system_prompt()
        return ([{"role":"system", "content":system}] + messages) if system else messages

    def act(self, text):
        if self.stopped or self.generation_failure or (self.allow_stop and self.observation()["terminated"]):
            return False
        before = self.observation()
        try:
            obj = parse_object(text)
            if self.allow_stop and obj.get("action") == "STOP":
                allowed = ({"action"}, {"action", "probabilities"}) if self.contacts else ({"action"},)
                if set(obj) not in allowed:
                    raise ValueError("Invalid STOP fields")
                if "probabilities" in obj:
                    self.stop_probabilities = contact_vector(obj["probabilities"], len(self.contacts["labels"]))
                self.stopped = True
                self.transitions.append({"before": before, "completion": text, "action": "STOP",
                    "feedback": {"action": "STOP", "reward": 0.0, "observation": self.observation()}})
                return True
            if set(obj) != {"action"} or obj["action"] not in list(LETTERS[:len(before["candidates"])]):
                raise ValueError("Invalid menu choice")
            choice = before["candidates"][LETTERS.index(obj["action"])]
            reply = self.controller.step({"action": choice["id"]})
            self.transitions.append({"before": before, "completion": text, "action": choice["id"], "feedback": reply})
            return True
        except (ValueError, TypeError, KeyError):
            self.invalid = True
            self.transitions.append({"before": before, "completion": text, "error": "Invalid menu choice"})
            return False

    def terminal_prompt(self):
        assert self.contacts
        order = [r["id"] for r in self.contacts["public"]["residues"]]
        return ('The assay budget is finished. ' + ('Reason about the contact hypothesis, then put only JSON in your final answer: ' if self.thinking else 'Return only JSON ')
                + '{"probabilities":[...]}, with '
                + str(len(order)) + ' numbers in [0,1], in this residue order: ' + self.prompt_json(order, compact=False)
                + '. Each number is the probability of the defined contact for the evaluation ligand. '
                  'Use the reference site and the measured SAR; true evaluation contacts remain hidden.\n'
                + self.observation_prompt())

    def score(self, contact_text=None):
        obs = self.observation()
        gain = obs["best_p_activity"] - self.initial
        result = {"potency_gain": gain, "invalid": self.invalid, "queries": obs["query_count"],
                  "contact_gain": 0.0, "contact_valid": None, "final_brier": None}
        if self.contacts:
            try:
                if self.stopped:
                    values = self.stop_probabilities if self.stop_probabilities is not None else [r["initial_probability"] for r in self.contacts["public"]["residues"]]
                    obj = {"probabilities": values}
                else:
                    obj = parse_object(contact_text or "")
                values = obj["probabilities"]
                if set(obj) != {"probabilities"}:
                    raise ValueError("Wrong contact vector")
                contact_vector(values, len(self.contacts["labels"]))
                brier = sum((p - z) ** 2 for p, z in zip(values, self.contacts["labels"])) / len(values)
                if self.stopped and self.stop_probabilities is None:
                    brier = self.contacts["initial_brier"]
                result.update(contact_valid=True, final_brier=brier, initial_brier=self.contacts["initial_brier"],
                              contact_gain=self.contacts["initial_brier"] - brier, probabilities=values)
            except (ValueError, TypeError, KeyError):
                result["contact_valid"] = False
        penalty = -1.0 if result["invalid"] or result["contact_valid"] is False else 0.0
        result.update(format_penalty=penalty, reward=gain + result["contact_gain"] + penalty)
        if self.allow_stop:
            result.update(stopped_by_model=self.stopped, termination_reason=self.observation().get("termination_reason"),
                contact_prediction_source=("stop_vector" if self.stop_probabilities is not None else "initial_hypothesis") if self.contacts and self.stopped else "final_response" if self.contacts else None)
        return result
