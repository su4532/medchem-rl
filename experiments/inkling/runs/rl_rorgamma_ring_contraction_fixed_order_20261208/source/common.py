"""Public observations and deterministic sampling seeds for the ROR-gamma curriculum."""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


RESPONSE_TOKEN_LIMIT = read(Path(__file__).resolve().parents[1] / 'configuration.json')['max_new_tokens']


def seed_for(seed, turn):
    return int(hashlib.sha256(f'matched-v1:{seed}:{turn}'.encode()).hexdigest()[:15], 16)


def recall_score(ep):
    return ep.score()


def observation(ep, feedback, contract):
    if contract != 'fixed_order_choice':
        raise ValueError('This runner supports only the fixed-order choice contract')
    obs = ep.observation(feedback)
    obs['response_token_limit'] = RESPONSE_TOKEN_LIMIT
    return obs
