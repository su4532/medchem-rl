"""Budget-only wrapper around the frozen graph, labels, action space and reward."""
import copy
from common import SHAPED_INSTRUCTIONS, observation as original_observation
from gepa_strategy_20261127.controller import render as original_render


def task_rules(percent):
    if percent not in (5,10):raise ValueError('Only predeclared assay budgets are supported')
    assert SHAPED_INSTRUCTIONS.count('floor(0.05*N)')==1
    return SHAPED_INSTRUCTIONS.replace('floor(0.05*N)',f'floor({percent/100:.2f}*N)')


def budget_row(row,percent):
    task_rules(percent)
    result=copy.deepcopy(row)
    result['total_budget']=row['nodes']*percent//100
    result['additional_budget']=result['total_budget']-1
    return result


def render(strategy,percent=5):
    return original_render(strategy).replace(SHAPED_INSTRUCTIONS,task_rules(percent))


def observation(ep,feedback,percent):
    result=original_observation(ep,feedback,'shaped')
    result['task']=task_rules(percent)
    assert result['total_measurements_allowed']==result['environment_compounds']*percent//100
    return result
