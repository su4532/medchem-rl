import copy,json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import memory_benchmark as b

class MemoryBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.row=copy.deepcopy(next(iter(json.loads((b.BASE/'manifest.private.json').read_text())['environments'].values())))
        self.row['target_overlay']=json.loads((b.RECALL/'target-overlay.json').read_text())['environments'][0]
    def test_target_correction_leaves_menu_feedback_reward_unchanged(self):
        old=b.original_episode(self.row);new=b.ContextEpisode(self.row)
        self.assertEqual(new.observation()['task']['target'],'MAP3K8 / Cot / TPL2')
        self.assertNotIn('EGFR',json.dumps(new.observation()['task']))
        for _ in range(5):
            a=old.observation();c=new.observation()
            for key in ['candidates','observed','reward_state','available_actions','remaining_budget']:
                self.assertEqual(a[key],c[key])
            action={'action':a['candidates'][0]['id']}
            x=old.step(action);y=new.step(action);self.assertEqual(x['reward'],y['reward'])
        self.assertEqual(old.evaluation(),new.evaluation())
    def test_reference_is_background_not_assayed_or_actionable(self):
        control=b.ContextEpisode(self.row);ligand_row=copy.deepcopy(self.row)
        ligand_row['memory_reference']={'name':'Test reference','isomeric_smiles':'CCO'}
        ligand=b.ContextEpisode(ligand_row);x=control.observation();y=ligand.observation()
        self.assertNotIn('reference_ligand',x);self.assertEqual(y.pop('reference_ligand'),ligand_row['memory_reference']);self.assertEqual(x,y)
        a=b.step_request(x,'gpt-6-astra','high');c=b.step_request(ligand.observation(),'gpt-6-astra','high')
        self.assertEqual(a['instructions'],c['instructions']);self.assertEqual(a['text'],c['text'])
        self.assertEqual(c['tools'],[]);self.assertEqual(c['tool_choice'],'none')
        ligand.step({'action':'STOP'});control.step({'action':'STOP'})
        self.assertEqual(control.evaluation(),ligand.evaluation())

if __name__=='__main__':unittest.main()
