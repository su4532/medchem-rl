"""Check reward envelopes against exhaustive policies, including voluntary STOP."""
import sys
import unittest
from pathlib import Path

import networkx as nx

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from frontier_panel import graph_bounds


class RewardBoundTests(unittest.TestCase):
    def test_bounds_equal_exhaustive_full_frontier_policies(self):
        for edges in [[(0,1),(1,2),(2,3),(3,4)],[(0,1),(0,2),(0,3),(3,4)],
                      [(0,1),(1,2),(2,3),(3,4),(4,0),(0,2)]]:
            graph=nx.Graph(edges)
            values={0:2.,1:1.,2:None,3:4.,4:3.}
            for budget in [1,2,3,4]:
                costs=[0,.01,.4,2]
                bounds,_,_=graph_bounds(graph,values,0,budget,costs)
                def visit(seen,best):
                    count=len(seen)-1
                    outcomes=[(best-values[0],count)]  # STOP at every reachable state
                    if count<budget:
                        frontier=set().union(*(set(graph[node]) for node in seen))-seen
                        for node in frontier:
                            outcomes.extend(visit(seen|{node},max(best,values[node] if values[node] is not None else best)))
                    return outcomes
                paths=visit({0},values[0])
                for cost,bound in zip(costs,bounds):
                    rewards=[gain-cost*n for gain,n in paths]
                    self.assertAlmostEqual(min(rewards),bound['worst_reward_lower_bound'])
                    self.assertAlmostEqual(max(rewards),bound['best_reward_upper_bound'])


if __name__=='__main__':
    unittest.main()
