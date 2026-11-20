"""Narrow pre-inference SDK account-envelope adapter; frozen runner stays intact."""
import argparse
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import luna_target_recall as recall

original_account = recall.sdk.AsyncCodex.account


async def account_unwrapped(self, *, refresh_token=False):
    response = await original_account(self, refresh_token=refresh_token)
    return SimpleNamespace(account=response.account.root if response.account is not None else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    amendment = recall.ROOT / 'operations/account-envelope-fix.json'
    expected = dict(adapter_sha256=recall.sha(__file__),
        frozen_runner_sha256=recall.sha(recall.__file__),
        reason='SDK 0.168.0 GetAccountResponse.account is a RootModel; unwrap .root before checking ChatGPT authentication.',
        scientific_or_request_changes=False, inference_calls_before_fix=0)
    if amendment.exists():
        assert json.loads(amendment.read_text()) == expected
    else:
        assert not list((recall.ROOT / 'recall/calls').glob('T*/rep-*/thread.json'))
        recall.save(amendment, expected)
    recall.sdk.AsyncCodex.account = account_unwrapped
    asyncio.run(recall.run(args.workers, args.limit))
