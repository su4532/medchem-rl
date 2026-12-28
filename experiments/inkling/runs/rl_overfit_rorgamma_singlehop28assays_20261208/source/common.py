"""Public observations and deterministic sampling seeds for the ROR-gamma run."""
import hashlib
import json
from pathlib import Path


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
    obs['response_token_limit'] = 4096
    return obs
