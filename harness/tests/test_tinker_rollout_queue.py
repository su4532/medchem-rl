import asyncio
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tinker_rollout_queue import Request,collect


class QueueTests(unittest.TestCase):
    def test_stragglers_do_not_change_group_order_or_drop_results(self):
        finished=[]
        async def sample(value):
            await asyncio.sleep(.01 if value==0 else 0);finished.append(value);return value
        values=asyncio.run(collect([Request(i,'p',i) for i in range(8)],sample,'p',3))
        self.assertEqual(values,list(range(8)));self.assertNotEqual(finished,values)

    def test_stale_or_mixed_versions_are_refused_before_sampling(self):
        async def sample(value):raise AssertionError('No sampling expected')
        with self.assertRaisesRegex(ValueError,'stale'):
            asyncio.run(collect([Request(0,'old',1)],sample,'new',2))

    def test_infrastructure_error_cancels_group_instead_of_scoring_it_zero(self):
        async def sample(value):
            if value==1:raise ConnectionError('Probe infrastructure failure')
            await asyncio.sleep(.01);return value
        with self.assertRaises(ConnectionError):
            asyncio.run(collect([Request(i,'p',i) for i in range(4)],sample,'p',2))


if __name__=='__main__':unittest.main()
