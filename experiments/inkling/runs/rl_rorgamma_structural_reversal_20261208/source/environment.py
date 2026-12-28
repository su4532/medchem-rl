"""Three-assay diagnostic using six actual one-hop ROR-gamma graph edges."""
from copy import deepcopy

from parent_environment import InvalidAction, canonical, digest, graph, parse, save


SYSTEM = ('You choose compounds to assay in a three-assay decision task. '
          'Use the listed actions and return one JSON object after your reasoning.')
INSTRUCTIONS = (
    'The starting compound is already measured. You have three new assays. '
    'Choose one of the two available one-hop compounds on the first assay. '
    'That choice selects a route. On each of the remaining two assays, only the next '
    'compound on the selected route is available. Each listed step is one graph edge. '
    'Select one compound from available_choices. The assay reveals its recorded measurement. '
    'Use the full allowance. Your input includes earlier measurements and short justifications. '
    'Return {"action":"assay","compound_id":123,"rationale":"One short sentence."} '
    'with the selected integer compound_id. Use at most 40 words and 400 characters, '
    'with no line breaks in the justification. No Markdown fences.'
)
MEASUREMENT_FIELDS = ('p_activity', 'relation', 'p_activity_lower', 'p_activity_upper',
                      'p_activity_lower_strict', 'p_activity_upper_strict')


def row_with_order(row, seed):
    """Each consecutive group of eight seeds assigns four of each order."""
    return dict(row, first_display_order='AB' if seed % 2 == 0 else 'BA')


class Episode:
    def __init__(self, row, data):
        self.row = row
        self.routes = row['routes']
        self.nodes = {n['id']: n for n in data['nodes']}
        self.adj = graph(data)
        self.to_id = row['compound_ids']
        self.to_node = {i:n for n,i in self.to_id.items()}
        self.measured = [row['start_id']]
        self.history = []
        self.ending = None
        self.first_choice = None
        self.first_display_order = row.get('first_display_order', 'AB')
        assert row['total_budget'] == 4 and set(self.routes) == {'A', 'B'}
        assert row.get('rewarded_route') in (None, 'A', 'B')
        assert self.first_display_order in ('AB', 'BA')
        assert len(set(self.to_id.values())) == 7 and self.to_id.keys() == self.nodes.keys()
        assert all(len(route) == 3 for route in self.routes.values())
        assert len({row['start_id'], *self.routes['A'], *self.routes['B']}) == 7
        for route in self.routes.values():
            assert all(b in self.adj[a] for a,b in zip((row['start_id'], *route), route))

    @property
    def terminal(self):
        if self.ending:
            return self.ending
        if len(self.measured) == self.row['total_budget']:
            return 'budget_exhausted'
        return None

    def frontier(self):
        if self.terminal:
            return []
        if self.first_choice is None:
            return [self.routes[key][0] for key in self.first_display_order]
        return [self.routes[self.first_choice][len(self.measured)-1]]

    def observation(self, feedback=()):
        history = []
        for node in self.measured:
            item = self.nodes[node]
            measurement = {key:item['measurement'].get(key) for key in MEASUREMENT_FIELDS}
            history.append(dict(compound_id=self.to_id[node], smiles=item['smiles'], measurement=measurement))
        result = dict(task=INSTRUCTIONS, assay_context=deepcopy(self.row['public_context']),
            environment_compounds=len(self.nodes), total_measurements_allowed=self.row['total_budget'],
            measurements_used=len(self.measured), measurements_remaining=self.row['total_budget']-len(self.measured),
            assay_history=history, prior_decisions=[dict(rationale=a['rationale']) for a in self.history],
            stage='selection', available_choices=[
                dict(compound_id=self.to_id[n], smiles=self.nodes[n]['smiles']) for n in self.frontier()])
        if feedback:
            result['correction_feedback'] = deepcopy(list(feedback))
        return result

    def step(self, action):
        if action.get('action') != 'assay' or set(action) != {'action', 'compound_id', 'rationale'}:
            raise InvalidAction('Return an assay action with one short rationale')
        value = action['compound_id']
        node = self.to_node.get(value) if type(value) is int else None
        if node not in self.frontier():
            raise InvalidAction('Choose a compound from the current route options')
        assert any(node in self.adj[a] for a in self.measured)
        if self.first_choice is None:
            self.first_choice = next(k for k,path in self.routes.items() if path[0] == node)
        self.measured.append(node)
        self.history.append(deepcopy(action))

    def score(self):
        earned = float(self.terminal == 'budget_exhausted' and
                       self.first_choice == self.row.get('rewarded_route'))
        return dict(training_reward=earned, first_choice=self.first_choice,
                    first_display_order=self.first_display_order,
                    measured_node_ids=list(self.measured), measurements=len(self.measured),
                    total_budget=self.row['total_budget'], termination=self.terminal)
