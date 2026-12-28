"""Chronological normalized elite return-to-go; no model dependencies.

Based on Douglas's 48847f2 per-assay implementation. Each campaign's immediate
elite count is divided by its full-pool exact elite count to align with macro
recall. Branch, selection and correction calls share the index of their assay.
The supplied start earns no action reward. No future label enters observations.
"""
import math
import statistics


def reward_to_go(rewards, gamma=1.):
    if not math.isfinite(gamma) or not 0 <= gamma <= 1: raise ValueError('Invalid gamma')
    values, total = [], 0.
    for reward in reversed(rewards):
        if not math.isfinite(reward) or reward < 0: raise ValueError('Invalid reward')
        total = reward + gamma*total; values.append(total)
    return list(reversed(values))


def turn_advantages(results, episodes, gamma=1., assignment="reward_to_go", normalization="none"):
    if assignment not in ("reward_to_go", "terminal"): raise ValueError("Unknown credit assignment")
    if normalization not in ("none", "std"): raise ValueError("Unknown normalization")
    if len(results) != len(episodes) or len(results) < 2: raise ValueError('Need multiple independent attempts')
    if len({r['environment_id'] for r in results}) != 1: raise ValueError('Mixed campaign group')
    returns = [reward_to_go(r['immediate_rewards'], gamma) for r in results]
    def at(i, t):
        if assignment == 'terminal': return sum(results[i]['immediate_rewards'])
        return returns[i][t] if t < len(returns[i]) else 0.
    advantages, audits = [], []
    for i, records in enumerate(episodes):
        lane, audit = [], []
        for record in records:
            t = record['assay_index']
            if type(t) is not int or not 0 <= t <= len(returns[i]): raise ValueError('Invalid assay index')
            baseline = statistics.mean(at(j, t) for j in range(len(results)) if j != i)
            scale = statistics.pstdev(at(j,t) for j in range(len(results))) if normalization == "std" else 1.
            advantage = (at(i, t)-baseline)/scale if scale > 1e-8 else 0.
            lane.append(advantage)
            audit.append(dict(turn=record['turn'], assay_index=t, return_to_go=at(i,t),
                              leave_one_out_baseline=baseline, scale=scale, advantage=advantage))
        advantages.append(lane); audits.append(audit)
    return advantages, dict(assignment=assignment, normalization=normalization, gamma=gamma, assay_returns=returns, turns=audits,
        baseline='leave-one-out mean at same assay index; zero after termination')
