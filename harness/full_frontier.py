"""Complete measured-neighbor action set, separate from frozen sampled menus."""
from __future__ import annotations

import copy

from menu import MenuEpisode
from frontier_protocol import StopEpisode

VERSION = 'all-measured-neighbors-v1'


class FullFrontierMenu(MenuEpisode):
    def __init__(self, pool, **kwargs):
        # This positive placeholder satisfies the inherited constructor only;
        # _make_menu below enumerates the entire frontier without sampling.
        kwargs.pop('menu_size', None)
        super().__init__(pool, menu_size=max(1, len(pool.nodes)), **kwargs)

    def _make_menu(self):
        self._menu = []
        if self.episode.termination_reason is not None:
            return
        measured = set(self.episode.selected_ids)
        for candidate in sorted(self.episode.frontier, key=self._structure):
            parent = min(self.pool.adjacency[candidate] & measured, key=self._structure)
            site, category, witness = self._edit(parent, candidate)
            self._menu.append(dict(candidate=candidate, parent=parent,
                                   site=site, category=category, edit=witness))
        self._menu_history.append(dict(query_count=self.episode.query_count,
            short_menu=False, entries=copy.deepcopy(self._menu)))

    def observation(self):
        obs = super().observation()
        obs['protocol'] = VERSION
        obs['candidate_rule'] = ('Every unmeasured compound connected by a permitted structural edit '
            'to the starting compound or any previously assayed compound is selectable. '
            'Unchosen candidates remain available. Displaying a candidate does not unlock its neighbors.')
        return obs

    def state(self):
        state = super().state()
        state.update(protocol=VERSION, menu_size=None)
        return state

    @classmethod
    def restore(cls, pool, state):
        if state.get('protocol') != VERSION or state.get('environment_sha256') != pool.fingerprint:
            raise ValueError('Saved full-frontier state does not match environment')
        selected = state['selected_ids']
        result = cls(pool, budget=state['budget'], seed=state['seed'], start_id=selected[0],
            feedback=state['feedback'], id_key=state['id_key'], task_context=state.get('task_context'))
        for node in selected[1:]:
            result.step({'action':result._ids[node]})
        return result

    def evaluation(self):
        result = super().evaluation()
        result.update(protocol=VERSION, menu_size=None,
            ceiling_qualification='Optima are graph reference ceilings; a finite assay budget and STOP still constrain attainment.',
            selection_bias_qualification='The full structural frontier is exposed, including its size and connectivity; assay labels remain hidden until selection.')
        return result


class FullFrontierStopEpisode(StopEpisode):
    @classmethod
    def restore(cls, pool, state):
        from frontier_protocol import VERSION as STOP_VERSION, ASSAY_COST
        if state.get('frontier_protocol') != STOP_VERSION or state.get('assay_cost') != ASSAY_COST:
            raise ValueError('Unknown reward/STOP protocol')
        result = cls(FullFrontierMenu.restore(pool, state['menu']))
        if type(state['stopped']) is not bool:
            raise ValueError('Invalid STOP state')
        if state['stopped'] and result.menu.observation()['terminated']:
            raise ValueError('STOP cannot follow automatic termination')
        result.stopped = state['stopped']
        return result
