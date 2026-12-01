import copy
import json
import math
import unittest
from pathlib import Path

from environment import Episode, InvalidAction, graph, distances, parse


def fixture():
    nodes = [dict(id=str(i), smiles="C"*(i+1), measurement=dict(p_activity=(9.0 if i == 5 else 5.0+i*.1), relation="=")) for i in range(6)]
    data = dict(nodes=nodes, edges=[dict(source=str(i), target=str(i+1)) for i in range(5)])
    row = dict(start_id="0", id_key="test", total_budget=3, public_context={})
    return row, data


class Contracts(unittest.TestCase):
    def setUp(self):
        self.row, self.data = fixture()
        self.ep = Episode(self.row, self.data)

    def branch(self, n, k):
        return dict(action="branch", branch_compound_id=self.ep.to_id[n], exact_jumps=k, rationale="Test branch.")

    def assay(self, n):
        return dict(action="assay", compound_id=self.ep.to_id[n], rationale="Test assay.")

    def test_multi_turn_terminal_credit(self):
        self.ep.step(self.branch("0", 3)); self.ep.step(self.assay("3"))
        self.assertEqual(self.ep.score()["reward"], 0)
        self.ep.step(self.branch("3", 2)); self.ep.step(self.assay("5"))
        self.assertEqual(self.ep.score()["reward"], 1)
        self.assertEqual(self.ep.terminal, "budget_exhausted")
        self.assertEqual(self.ep.measured, ["0", "3", "5"])
        self.assertEqual(len(self.ep.history), 4)

    def test_display_does_not_unlock(self):
        self.ep.step(self.branch("0", 2)); self.ep.observation()
        self.assertEqual(self.ep.measured, ["0"])
        with self.assertRaises(InvalidAction): self.ep.step(self.branch("2", 1))

    def test_exact_shell_not_up_to_distance(self):
        self.ep.step(self.branch("0", 3))
        self.assertEqual([x["compound_id"] for x in self.ep.observation()["available_choices"]], [self.ep.to_id["3"]])
        with self.assertRaises(InvalidAction): self.ep.step(self.assay("2"))
        self.assertEqual(len(self.ep.measured), 1)

    def test_repeat_and_unmeasured_branch(self):
        with self.assertRaises(InvalidAction): self.ep.step(self.branch("3", 1))
        self.ep.step(self.branch("0", 1)); self.ep.step(self.assay("1"))
        self.ep.step(self.branch("1", 1))
        with self.assertRaises(InvalidAction): self.ep.step(self.assay("0"))
        self.assertEqual(len(self.ep.measured), 2)

    def test_stop_and_budget(self):
        before=self.ep.observation()
        with self.assertRaises(InvalidAction):self.ep.step(dict(action="stop", rationale="Stop now."))
        self.assertEqual(self.ep.score()["reward"], 0)
        self.assertEqual(len(self.ep.measured), 1)
        self.assertEqual(before,self.ep.observation())
        self.ep.step(self.branch("0", 1))

    def test_explicit_stage_fields_and_no_assay_loss(self):
        for stage in ('branch','selection'):
            obs=self.ep.observation();text=json.dumps(obs).lower()
            self.assertEqual(obs['stage'],stage)
            for bad in ('cost','penalty','assay_loss','selected_branch.compound_id'):
                self.assertNotIn(bad,text)
            if stage=='branch':
                self.assertIn('branch_options',obs['stage_instructions'])
                self.ep.step(self.branch('0',2))
            else:
                self.assertIn('prior decision',obs['stage_instructions'])
                self.assertIn('branch_compound_id',obs['stage_instructions'])
                self.assertIn('exactly 2 graph edges',obs['stage_instructions'])
                self.assertEqual(obs['selected_branch']['branch_compound_id'],self.ep.to_id['0'])

    def test_boolean_ids_rejected(self):
        a = self.branch("0", 1); a["exact_jumps"] = True
        with self.assertRaises(InvalidAction): self.ep.step(a)

    def test_boundary_and_censored(self):
        self.ep.nodes["3"]["measurement"]["p_activity"] = 9-math.log10(3)
        self.ep.step(self.branch("0", 3)); self.ep.step(self.assay("3"))
        self.assertEqual(self.ep.score()["reward"], 1)
        self.ep.nodes["3"]["measurement"].update(p_activity=None, p_activity_lower=9)
        self.assertEqual(self.ep.score()["reward"], 0)

    def test_public_invariance_to_private_outcomes(self):
        other = copy.deepcopy(self.data)
        for n in other["nodes"][1:]: n["measurement"]["p_activity"] = 11.123456
        self.assertEqual(self.ep.observation(), Episode(self.row, other).observation())
        self.ep.nodes["0"]["measurement"]["source_url"] = "PRIVATE_CANARY"
        self.assertNotIn("PRIVATE_CANARY", json.dumps(self.ep.observation()))

    def test_parser_only_final_answer_and_one_sentence(self):
        a = self.branch("0", 1)
        self.assertEqual(parse('Hidden reasoning.</think>'+json.dumps(a)), a)
        with self.assertRaises(InvalidAction): parse('<think>'+json.dumps(a))
        with self.assertRaises(InvalidAction): parse('{"action":"stop","action":"branch","rationale":"Done."}')
        with self.assertRaises(InvalidAction): parse('{"action":"stop","rationale":"One sentence. Another sentence."}')
        self.assertEqual(parse('{"action":"stop","rationale":"The gain is 0.5 units."}')["action"], "stop")

    def test_frozen_panel_independent_oracle(self):
        panel = Path(__file__).parent/"panel"
        if not panel.exists(): self.skipTest("Prepare panel first")
        manifest = json.loads((panel/"manifest.json").read_text())
        self.assertEqual(len({r["target"] for r in manifest["environments"]}), 5)
        for row in manifest["environments"]:
            data = json.loads((panel/row["file"]).read_text())
            nodes = {n["id"]: n for n in data["nodes"]}
            best = max(n["measurement"]["p_activity"] for n in data["nodes"] if n["measurement"].get("p_activity") is not None)
            elite = {n for n,x in nodes.items() if x["measurement"].get("p_activity") is not None and x["measurement"]["p_activity"] >= best-math.log10(3)-1e-10}
            adj = graph(data); start = row["start_id"]
            # Independent BFS predecessor path, then execute every third vertex.
            parent = {start: None}; queue = [start]
            for n in queue:
                for b in sorted(adj[n]):
                    if b not in parent: parent[b]=n; queue.append(b)
            endpoint = next(n for n in queue if n in elite)
            path = []; n = endpoint
            while n is not None: path.append(n); n=parent[n]
            path.reverse(); ep=Episode(row,data)
            for index in range(3, len(path)+2, 3):
                n=path[min(index,len(path)-1)]; source=ep.measured[-1]
                k=distances(adj,source)[n]
                ep.step(dict(action="branch",branch_compound_id=ep.to_id[source],exact_jumps=k,rationale="Oracle branch."))
                ep.step(dict(action="assay",compound_id=ep.to_id[n],rationale="Oracle endpoint."))
            self.assertEqual(ep.score()["reward"], 1)
            self.assertLessEqual(len(ep.measured),len(nodes)//20)
            self.assertNotIn(start,elite)


if __name__ == "__main__": unittest.main(verbosity=2)
