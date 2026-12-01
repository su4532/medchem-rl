"""Offline integration check of upstream optimization, serialization, and resume."""
import tempfile
from pathlib import Path
from controller import Adapter, gepa


class FakeGPU:
    def rollouts(self,items,adapter,contract,strategy):
        assert adapter=='off' and contract=='shaped'
        score=2. if strategy.startswith('improved') else .25
        return [dict(result=dict(training_reward=score,pactivity_gain=score,success=False,
                measurements=4,termination='budget'),trace=[dict(observation={'public':True},response='decision')])
                for _ in items]


calls=[]
def reflect(prompt):
    calls.append(prompt)
    return '```\nimproved policy '+str(len(calls))+'\n```'


with tempfile.TemporaryDirectory(prefix='gepa-offline-') as directory:
    kwargs=dict(seed_candidate={'strategy':'seed'},trainset=list(range(8)),valset=list(range(3)),
        adapter=Adapter(FakeGPU()),reflection_lm=reflect,reflection_minibatch_size=3,
        candidate_selection_strategy='pareto',module_selector='round_robin',skip_perfect_score=False,
        use_merge=False,max_metric_calls=20,run_dir=directory,cache_evaluation=True,seed=20261126,
        raise_on_exception=True,track_best_outputs=True,display_progress_bar=False)
    result=gepa.optimize(**kwargs)
    assert result.best_candidate['strategy'].startswith('improved')
    assert result.val_aggregate_scores[result.best_idx]==2.
    assert result.total_metric_calls>=20 and calls
    assert list(Path(directory).iterdir())
    resumed=gepa.optimize(**kwargs)
    assert resumed.best_candidate==result.best_candidate
    assert resumed.total_metric_calls==result.total_metric_calls
    print('PASS: upstream GEPA mutation, selection, result extraction, cache, and disk resume.')
