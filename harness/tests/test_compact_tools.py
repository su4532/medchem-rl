import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_state_tools import make, choose
import compact_tool_benchmark as runner
from compact_tool_protocol import compact_activity, compact_input, public_input, qwen_request
import state_tool_protocol as previous


class CompactActivityTests(unittest.TestCase):
    def test_comparison_operators_keep_endpoint_membership(self):
        for side, strict, relation, at_boundary in [
                ('lower',False,'>=',True),('lower',True,'>',False),
                ('upper',False,'<=',True),('upper',True,'<',False)]:
            with self.subTest(side=side,strict=strict):
                value=compact_activity({'p_activity':None,'p_activity_'+side:6.,
                                       'p_activity_'+side+'_strict':strict})
                self.assertEqual(value,dict(relation=relation,value=6.))
                compare={'>':lambda x:x>6.,'>=':lambda x:x>=6.,'<':lambda x:x<6.,'<=':lambda x:x<=6.}
                self.assertEqual(compare[value['relation']](6.),at_boundary)

    def test_exact_precision_and_supplemental_bounds(self):
        value=5.175874166083451
        self.assertEqual(compact_activity({'p_activity':value}),dict(relation='=',value=value))
        self.assertEqual(compact_activity({'p_activity':value,'p_activity_upper':7.,'p_activity_upper_strict':True}),
                         dict(relation='=',value=value,upper=dict(relation='<',value=7.)))

    def test_two_sided_interval_stays_censored(self):
        result=compact_activity(dict(p_activity=None,p_activity_lower=6.,p_activity_upper=7.,
            p_activity_lower_strict=True,p_activity_upper_strict=False))
        self.assertEqual(result,dict(lower=dict(relation='>',value=6.),upper=dict(relation='<=',value=7.)))
        equal=compact_activity(dict(p_activity_lower=6.,p_activity_upper=6.))
        self.assertNotIn('value',equal)
        self.assertNotIn('relation',equal)

    def test_invalid_or_unknown_values_are_not_imputed(self):
        for measurement in [{},{'p_activity':float('nan')},{'p_activity':True},
                {'p_activity_upper':6.,'p_activity_upper_strict':'true'}]:
            with self.subTest(measurement=measurement),self.assertRaises(ValueError):compact_activity(measurement)

    def test_conversion_is_allowlisted_and_does_not_mutate(self):
        ep=make();obs=ep.observation();chosen=choose(obs)
        action=chosen['arguments']['compound_id'];rationale=chosen['arguments']['rationale']
        ep.step({'action':action})
        history=[dict(decision=1,action=action,rationale=rationale)]
        old=previous.public_input(ep.observation(),prior_rationales=history)
        before=copy.deepcopy(old);new=compact_input(old)
        self.assertEqual(old,before)
        self.assertNotIn('measured_chemicals',new);self.assertNotIn('prior_rationales',new)
        self.assertEqual(set(new['assay_history'][0]),{'decision','id','smiles','p_activity'})
        self.assertEqual(new['assay_history'][0]['decision'],0)
        row=new['assay_history'][1]
        self.assertEqual(row['id'],action);self.assertEqual(row['rationale'],rationale)
        self.assertEqual(row['smiles'],old['measured_chemicals'][1]['smiles'])
        self.assertEqual(json.dumps(new).count(rationale),1)
        for key in ['available_choices','best_activity','assay_cost','remaining_assay_budget']:
            self.assertEqual(new[key],old[key])

    def test_misaligned_rationale_cannot_be_joined_to_wrong_molecule(self):
        old=previous.public_input(make().observation())
        old['prior_rationales']=[dict(decision=1,action='bad',rationale='Bad alignment.')]
        with self.assertRaises(ValueError):compact_input(old)

    def test_qwen_has_new_layout_and_fresh_reasoning(self):
        request=qwen_request(make().observation(),[],'local')
        value=json.loads(request['messages'][-1]['content'])
        self.assertIn('assay_history',value)
        self.assertNotIn('measured_chemicals',value)
        self.assertTrue(request['chat_template_kwargs']['enable_thinking'])
        self.assertEqual([t['function']['name'] for t in request['tools']],['assay','stop'])


class CompactRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_modes_preserve_reward_and_cached_resume(self):
        for mode in ('continuous','rationale_only'):
            seen=[]
            async def policy(public,step):
                seen.append(public)
                args=dict(rationale='Check the next substitution.')
                name='assay' if len(seen)<3 else 'stop'
                if name=='assay':args['compound_id']=public['available_choices'][0]['id']
                return dict(calls=[dict(name=name,arguments=args)])
            with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'CleanContextEpisode',side_effect=lambda _:make()):
                root=Path(tmp);row=dict(environment_id='test',all_references=[]);config=dict(provider='codex',references='none')
                result=await runner.episode(root,row,'model',1,config,mode=mode,policy=policy)
                self.assertEqual(result['metrics']['assay_cost_paid'],.02)
                self.assertEqual([len(v['assay_history']) for v in seen],[1,2,3])
                self.assertEqual([sum('rationale' in r for r in v['assay_history']) for v in seen],[0,1,2])
                self.assertEqual(await runner.episode(root,row,'model',1,config,mode=mode,policy=policy),result)
                self.assertEqual(len(seen),3)


if __name__=='__main__':unittest.main()
