"""Evaluator-only recall scoring and public observations for the new pilot.

Full pool labels and elite membership never enter public observations. The
trainer uses terminal newly discovered recall; final recall includes the supplied
start. Their difference is constant for a fixed episode start, so either induces
the same group-relative advantages. No per-step reward feedback is shown.
"""
import hashlib
import json
from pathlib import Path

from environment import Episode, canonical, digest, save

PANEL = Path(__file__).resolve().parents[2] / 'rl_tinker_fixed20pct_20261129/source/panel'


def read(path):
    return json.loads(Path(path).read_text())


def seed_for(seed, turn):
    return int(hashlib.sha256(f'matched-v1:{seed}:{turn}'.encode()).hexdigest()[:15], 16)


def recall_score(ep):
    return ep.score()


def observation(ep, feedback, contract):
    if contract != 'elite_recall':
        raise ValueError('This runner supports only the elite_recall contract')
    obs = ep.observation(feedback)
    if ep.row['total_budget'] != len(ep.nodes)//20:
        original = 'The total measurement allowance is floor(0.05*N), including one already measured starting compound.'
        assert obs['task'].count(original) == 1
        obs['task'] = obs['task'].replace(original,
            f"The total measurement allowance is {ep.row['total_budget']}, including one already measured starting compound; {ep.row['total_budget']-1} new assays are available at the start.")
    obs['response_token_limit'] = 4096
    return obs


def load_panel():
    """Read shared frozen inputs without modifying or duplicating their data."""
    rows = read(PANEL/'manifest.json')['environments']
    data = {}
    for row in rows:
        path = PANEL/row['file']
        if digest(path) != row['sha256']:
            raise ValueError('Frozen input hash mismatch')
        data[row['environment_id']] = read(path)
    return {r['environment_id']: r for r in rows}, data
