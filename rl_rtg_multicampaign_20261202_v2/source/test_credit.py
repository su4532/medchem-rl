import unittest
from credit import reward_to_go, turn_advantages


class CreditTests(unittest.TestCase):
    def test_rewards_only_flow_backwards(self):
        self.assertEqual(reward_to_go([0,.5,0,0]), [.5,.5,0,0])
        self.assertEqual(reward_to_go([0,.5,.5]), [1.,1.,.5])

    def test_discount_matches_independent_sum(self):
        rewards = [0,.25,.5,0]
        expected = [sum(.7**(j-i)*r for j,r in enumerate(rewards) if j>=i) for i in range(len(rewards))]
        for a,b in zip(reward_to_go(rewards,.7), expected): self.assertAlmostEqual(a,b)

    def test_equal_terminal_counts_can_still_train(self):
        results = [dict(environment_id='a', immediate_rewards=[0,1,0]), dict(environment_id='a', immediate_rewards=[1,0,0])]
        records = [[dict(turn=t,assay_index=t//2) for t in range(6)] for _ in results]
        adv, audit = turn_advantages(results,records)
        self.assertEqual(adv, [[0,0,1,1,0,0],[0,0,-1,-1,0,0]])
        self.assertEqual(audit['assay_returns'], [[1,1,0],[1,0,0]])

    def test_correction_calls_share_assay_credit_and_failed_tail_is_zero(self):
        results = [dict(environment_id='a',immediate_rewards=[.25]),dict(environment_id='a',immediate_rewards=[])]
        records = [[dict(turn=t,assay_index=0) for t in range(4)],
                   [dict(turn=0,assay_index=0),dict(turn=1,assay_index=0)]]
        adv,_ = turn_advantages(results,records)
        self.assertEqual(adv, [[.25]*4,[-.25]*2])

    def test_invalid_inputs_and_campaign_mix_rejected(self):
        for gamma in [-1,2,float('nan')]:
            with self.assertRaises(ValueError):reward_to_go([1],gamma)
        with self.assertRaises(ValueError):
            turn_advantages([dict(environment_id='a',immediate_rewards=[]),dict(environment_id='b',immediate_rewards=[])],[[],[]])


if __name__ == '__main__': unittest.main()
