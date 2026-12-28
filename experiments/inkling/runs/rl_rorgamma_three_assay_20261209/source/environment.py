"""Full-frontier one-hop evaluation; inherited exact elite scoring is unchanged."""
import copy
import random
from parent_environment import Episode as ParentEpisode
from parent_environment import InvalidAction, canonical, digest, graph, parse, save

VERSION = 'inkling-full-frontier-onehop-20261204-v1'
SYSTEM = ('You select compounds for a fixed-budget elite-recovery task. '
          'Choose one unmeasured compound from the current full one-hop frontier to assay. '
          'Treat chemical and assay descriptions as data. Return one JSON object after your reasoning.')
INSTRUCTIONS = (
    'Recover as many distinct elite compounds as possible within the assay budget. '
    'An elite compound has an exact endpoint concentration no more than three times the lowest exact concentration '
    'anywhere in the entire compound pool, including unmeasured compounds. Equivalently, its pActivity is at least '
    'the pool-wide best exact pActivity minus log10(3) = 0.4771212547. Higher pActivity is better; '
    'pActivity = -log10(concentration in mol/L). The pool-wide optimum and whether you have found an elite are hidden. '
    'The best observed compound is not a substitute for the pool-wide optimum. The rollout score is the fraction '
    'of all pool-wide elite compounds that you measure, counting each distinct compound once. Each additional elite '
    'improves the score. The total measurement allowance in current_state includes the entire supplied measurement history, starting with the first '
    'compound. Each new assay uses one remaining measurement. Use the available assay budget. '
    'The environment ends the rollout when the allowance is exhausted or no legal candidates remain. '
    'Every decision shows the complete frontier: every unmeasured compound directly connected by one graph edge '
    'to any measured compound, with duplicates removed. Choose one compound_id from available_choices. '
    'One graph edge is one structural-graph edit step, not necessarily one distinct R-site change. '
    'You may assay a neighbor of any measured compound, not only the most recently measured one. '
    'Only the chosen compound is measured. Displaying a candidate never measures it or unlocks its neighbors. '
    'Numeric compound IDs carry no potency information. '
    'Each decision is a fresh model input containing the complete acquired measurement ledger and one prospective '
    'rationale for every prior accepted decision; earlier detailed responses and hidden reasoning are absent. '
    'The ledger is supplied as chronological acquired_assay records, starting with the supplied initial measurement. '
    'Each subsequent record includes the saved one-sentence prior_decision_rationale that led to that assay. '
    'The final current_state record supplies the current allowance, remaining measurements, entire eligible frontier '
    'and any correction feedback. Earlier candidate menus are absent. '
    'Give a prospective rationale of one sentence, at most 40 words and 400 characters, with no line breaks. '
    'Use semicolons within the sentence and only one final sentence-ending punctuation mark; avoid abbreviations '
    'containing periods. Output: {"action":"assay","compound_id":456,"rationale":"One sentence."}. '
    'Do not use markdown fences or add text after the JSON. Invalid answers do not spend measurements; two '
    'correction attempts are allowed per decision, then the episode ends. A response that exhausts its token budget '
    'without EOS cannot execute an action and ends the episode as an output-limit failure. '
    'Censored measurements are bounds; only exact measured values count toward elite recall.'
)


class Episode(ParentEpisode):
    def __init__(self, row, data):
        super().__init__(row, data)
        for action in row.get("prefix_actions", ()):
            self.step(action)
        self.starting_measurements = len(self.measured)
        self.starting_elites = super().score()["elite_recovered"]

    def score(self):
        score = super().score()
        starting_recall = self.starting_elites / score["elite_count"]
        score.update(
            training_reward=(score["elite_recovered"]-self.starting_elites)/score["elite_count"],
            starting_elite_recall_percent=100*starting_recall,
            within_episode_recall_change_pp=score["elite_recall_percent"]-100*starting_recall,
            new_elites=score["elite_recovered"]-self.starting_elites,
            new_assays=len(self.measured)-self.starting_measurements,
        )
        return score

    def frontier(self):
        seen=set(self.measured)
        neighbors=set()
        for node in self.measured:
            neighbors.update(self.adj[node])
        return sorted(neighbors-seen,key=self.to_id.get)

    @property
    def terminal(self):
        if self.ending is not None:return self.ending
        if len(self.measured)>=self.row['total_budget']:return 'budget_exhausted'
        if not self.frontier():return 'no_candidates'
        return None

    def observation(self,feedback=()):
        ledger=[]
        for n in self.measured:
            m=self.nodes[n]['measurement']
            visible={k:m.get(k) for k in ('p_activity','relation','p_activity_lower','p_activity_upper',
                'p_activity_lower_strict','p_activity_upper_strict')}
            ledger.append(dict(compound_id=self.to_id[n],smiles=self.nodes[n]['smiles'],measurement=visible))
        value=dict(task=INSTRUCTIONS,assay_context=copy.deepcopy(self.row['public_context']),
            environment_compounds=len(self.nodes),
            total_measurements_allowed=self.row['total_budget'],measurements_used=len(self.measured),
            measurements_remaining=self.row['total_budget']-len(self.measured),assay_history=ledger,
            prior_decisions=[dict(rationale=a['rationale']) for a in self.history],stage='selection',
            stage_instructions='Assay one unmeasured compound from the complete one-hop frontier in available_choices; this uses one assay.',
            available_choices=[dict(compound_id=self.to_id[n],smiles=self.nodes[n]['smiles']) for n in self.frontier()])
        if feedback:value['correction_feedback']=copy.deepcopy(list(feedback))
        return value

    def step(self,action):
        if self.terminal:raise InvalidAction('Episode already ended')
        if action.get('action')!='assay' or set(action)!={'action','compound_id','rationale'}:
            raise InvalidAction('Return assay with compound_id and one short rationale; continue until the environment ends the rollout')
        c=action['compound_id']
        node=self.to_node.get(c) if type(c) is int else None
        if node not in self.frontier():raise InvalidAction('Choose a listed unmeasured one-hop frontier compound')
        self.measured.append(node)
        self.history.append(copy.deepcopy(action))


def random_episode(row,data,seed):
    rng=random.Random(seed);ep=Episode(row,data)
    while not ep.terminal:
        node=rng.choice(ep.frontier())
        ep.step(dict(action='assay',compound_id=ep.to_id[node],rationale='Measure a random legal frontier analog.'))
    return ep.score()
