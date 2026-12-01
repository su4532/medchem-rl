"""Separate prospective threefold-recovery experiment, exact graph jumps 1–3."""
from __future__ import annotations
import copy
import json
import math
from compact_tool_protocol import compact_activity
from exact_jump_protocol import (ExactJumpEpisode, InvalidToolCall, POLICY_INSTRUCTIONS,
    BRANCH_RULES, SELECTION_RULES, branch_decision, selection_decision, tools,
    canonical, fingerprint)

VERSION = 'gap95-threefold-fraction05-exact-jump-v1'
EPS = math.log10(3)


class GapEpisode(ExactJumpEpisode):
    def __init__(self, row, *, unrestricted=False):
        super().__init__(row)
        self.engine.budget = len(self.pool.nodes)-1 if unrestricted else row['additional_budget']
        self.unrestricted = unrestricted

    def observation(self):
        # The parent transition requests an observation. Avoid the historical
        # target-overlay/reward renderer; this protocol owns all public state.
        return dict(terminated=self.termination_reason is not None,
                    termination_reason=self.termination_reason,
                    remaining_budget=self.engine.budget-self.engine.query_count)

    def assay(self, branch_id, exact_jumps, compound_id):
        # Preserve the validated graph transition, discard legacy improvement reward.
        result = super().assay(branch_id, exact_jumps, compound_id)
        return dict(action=compound_id, branch_compound_id=branch_id, exact_jumps=exact_jumps,
                    measurement=result['measurement'], cost=1/len(self.pool.nodes))

    def metrics(self):
        values = [self.pool.nodes[n]['measurement'].get('p_activity') for n in self.measured]
        best = max(v for v in values if v is not None)
        threshold = self.row['best_exact_pactivity']-EPS
        first = next((i for i,v in enumerate(values) if v is not None and v >= threshold-1e-10), None)
        spent = self.engine.query_count
        success = first is not None
        return dict(success=success, first_hit_additional_assays=first,
            starting_success=first==0, additional_assays=spent, nodes=len(self.pool.nodes),
            additional_budget=self.row['additional_budget'],
            pass_at_5pct=first is not None and first<=self.row['additional_budget'],
            first_hit_fraction=None if first is None else (first+1)/len(self.pool.nodes),
            best_pactivity=best, starting_pactivity=values[0],
            simple_regret=self.row['best_exact_pactivity']-best,
            reward=float(success)-spent/len(self.pool.nodes),
            post_hit_assays=None if first is None else spent-first,
            termination_reason=self.termination_reason,
            optimum_resolved=self.row['optimum_resolved'])


def public(ep, history, branch=None, feedback=None):
    row = ep.row
    n = len(ep.pool.nodes)
    task = dict(
        instructions=(
            'Find at least one measured compound whose exact potency is within threefold of the best '
            'exact-valued compound in this finite environment. Higher pActivity is better: '
            'pActivity = -log10(endpoint concentration in mol/L); threefold corresponds to '
            'log10(3) = 0.4771212547 pActivity units. Your final reward is 1 for success, 0 otherwise, '
            'minus additional assays divided by the total number of environment compounds. '
            'Once near-optimal quality is reached, further potency gains earn no additional success reward. '
            'The best unmeasured potency and whether success has been reached are hidden. '
            'Use observed evidence to balance further exploration against cost, and STOP when appropriate. '
            'A free starting compound is already measured. Each newly assayed endpoint costs one assay '
            'regardless of how many graph-edit steps lead to it. Only exact point values establish success; '
            'censored measurements remain bounds and are never imputed as exact values. '
            + BRANCH_RULES + ' ' + SELECTION_RULES + ' '
            'Graph distance counts structural edit steps, not necessarily the net number of changed R sites. '
            'Never infer a candidate measurement from its numeric ID. Use only the supplied assay context, '
            'measured structures/results, and currently legal choices. Every stage uses a fresh call with '
            'all measured history and brief prospective rationales; no hidden reasoning is replayed. '
            'Call exactly one stage-appropriate tool. Each rationale must be nonempty, at most 60 words '
            'and 600 characters. An invalid tool call leaves state and budget unchanged; at most two '
            'corrections are allowed before the episode ends as a protocol failure.'),
        environment_compounds=n,
        total_measurements_allowed=row['total_budget'],
        free_starting_measurements=1,
        additional_assays_allowed=row['additional_budget'],
        budget_rule='floor(0.05*N) total measured compounds including the free start',
        assay_context=row['public_context'])
    ledger=[]
    for i,node in enumerate(ep.measured):
        entry=dict(decision=i, id=ep.node_to_id[node], smiles=ep.pool.nodes[node]['smiles'],
                   p_activity=compact_activity(ep.pool.nodes[node]['measurement']))
        if i:
            h=history[i-1]
            entry.update(branch_compound_id=h['branch_compound_id'], exact_jumps=h['exact_jumps'],
                         branch_rationale=h['branch_rationale'], selection_rationale=h['selection_rationale'])
        ledger.append(entry)
    assert len(history)==len(ledger)-1
    state=dict(stage='branch' if branch is None else 'selection',
        additional_assays_used=ep.engine.query_count,
        additional_assays_remaining=ep.engine.budget-ep.engine.query_count,
        best_observed_pactivity=ep.engine.best_p_activity,
        assay_cost_paid=ep.engine.query_count/n)
    if branch is None:
        state['branch_options']=ep.branch_options()
    else:
        state['selected_branch']=copy.deepcopy(branch)
        state['available_choices']=[dict(id=ep.node_to_id[x],smiles=ep.pool.nodes[x]['smiles'])
                                   for x in ep.candidates(branch['branch_compound_id'],branch['exact_jumps'])]
    if feedback:
        state['correction_feedback']=copy.deepcopy(feedback)
    return dict(original_prompt=task,assay_history=ledger,**state)


def pieces(value):
    opening='# Medicinal chemistry optimization\n\n'+json.dumps(value['original_prompt'],ensure_ascii=False,indent=2)+'\n\nMeasured history:\n'
    history=[json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in value['assay_history']]
    state={k:v for k,v in value.items() if k not in ('original_prompt','assay_history')}
    return [opening,*history,'\nCurrent stage and state:\n'+json.dumps(state,ensure_ascii=False,indent=2,allow_nan=False)]


def render_input(value):
    return ''.join(pieces(value))
