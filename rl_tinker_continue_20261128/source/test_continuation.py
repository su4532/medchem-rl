import copy
import unittest
from pathlib import Path
from common import read

from continuation import check_inherited, retention_candidates
from run import CONFIG, ROOT, Runner


class Retention(unittest.TestCase):
    def test_keep_milestones_and_latest_two(self):
        rows=[dict(path=f'tinker://new/weights/continue-group-{n:03d}-update-{n:03d}',updates=n,
                   training_run_id='new',deleted=False) for n in [6,7,20,21,49,50,51,52]]
        progress=dict(owned_checkpoints=rows,training_run_ids=['new'],checkpoint=rows[-1]['path'],
                      initial_checkpoint='tinker://parent/weights/initial')
        candidates=retention_candidates(progress)
        self.assertEqual([x['updates'] for x in candidates],[6,7,21,49])
        before=copy.deepcopy(progress)
        retention_candidates(progress)
        self.assertEqual(progress,before)

    def test_refuse_unowned_checkpoint_deletion(self):
        rows=[dict(path=f'tinker://new/weights/continue-group-{n}',updates=n,
                   training_run_id='new',deleted=False) for n in [6,7,8]]
        rows[0]['path']='tinker://parent/weights/important'
        p=dict(owned_checkpoints=rows,training_run_ids=['new'],checkpoint=rows[-1]['path'],initial_checkpoint='initial')
        with self.assertRaises(RuntimeError):retention_candidates(p)
        rows[0]['deleted']=True
        self.assertEqual(retention_candidates(p),[])

    def test_parent_evidence_and_learning_settings_preserved(self):
        check_inherited()
        parent=read(Path(CONFIG['parent_run'])/'configuration.json')
        changed={'target_updates','max_groups','eval_repeats','wall_hours','evaluation','optimizer_lineage'}
        for key,value in parent.items():
            if key not in changed:self.assertEqual(CONFIG[key],value,key)
        self.assertEqual(CONFIG['target_updates'],100)
        self.assertEqual(CONFIG['eval_repeats'],64)
        self.assertEqual(CONFIG['milestones'],[20,50,100])


class Replay(unittest.IsolatedAsyncioTestCase):
    async def test_completed_parent_rollouts_resume_without_sampling(self):
        class NoCalls:
            def sample(self,**kwargs):raise AssertionError('A complete episode must not be resampled')
        runner=Runner()
        for phase,version in [('baseline',0),('updates-005',5)]:
            result,records=await runner.episode(NoCalls(),ROOT/'results'/phase/'sample-00',CONFIG['seed']+2000000,version)
            self.assertEqual(result['measurements'],4)
            self.assertEqual(len(records),6)


if __name__=='__main__':unittest.main(verbosity=2)
