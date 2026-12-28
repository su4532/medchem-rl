"""User-authorized transport change; the frozen experiment remains intact."""
import time

import native
from environment import save
from provider import json_value

PIPELINE_DEPTH = 4


async def update(self, episodes, advantages, folder):
    self.meter.check()
    c = self.config
    if c['clip'] != .2:
        raise ValueError('This transport preserves only the original 0.8–1.2 clipping')
    chunks = native.split_records(episodes, advantages, c['backward_token_budget'], c['backward_max_records'])
    checkpoint = self.current_checkpoint
    started = time.time()
    audits, metrics = [], []
    optimizer_started = None

    def phase(**values):
        save(self.meter.path.parent/'operation.json', dict(transport='native_ppo', pipeline_depth=PIPELINE_DEPTH,
             checkpoint=checkpoint, updated_at=time.time(), **values))

    def received(index, result, chunk_audits):
        if index != len(metrics):
            raise RuntimeError('Gradient results must be handled in chunk order')
        audits.extend(chunk_audits)
        metrics.append(json_value(result.metrics))
        chunk = folder/'backward-chunks'/f'{index:03d}'
        save(chunk/'likelihood-audit.json', dict(records=chunk_audits, pass_guard=True,
             timing='after backward; before optimizer'))
        save(chunk/'metrics.json', dict(metrics=metrics[-1], records=len(chunks[index]), transport='native_ppo'))
        phase(phase='backward', chunks=len(chunks), completed=index+1, chunk=min(index+2,len(chunks)))

    backend = self

    class Client:
        def forward_backward(self, *args, **kwargs):
            return backend.training.forward_backward(*args, **kwargs)

        def optim_step(self, params):
            nonlocal optimizer_started
            if len(metrics) != len(chunks):
                raise RuntimeError('Optimizer requested before every chunk passed its likelihood check')
            save(folder/'likelihood-audit.json', dict(records=audits, pass_guard=True,
                 timing='after backward; before optimizer'))
            save(folder/'forward-backward.json', dict(chunks=len(chunks), active_records=sum(map(len,chunks)),
                 skipped_zero_advantage_records=sum(map(len,episodes))-sum(map(len,chunks)),
                 chunk_metrics=metrics, transport='native_ppo', pipeline_depth=PIPELINE_DEPTH,
                 normalization='unchanged fixed divisor 16384 in every chunk; sum gradients; one optimizer step',
                 loss_divisor=c['loss_divisor'], backward_wall_seconds=time.time()-started))
            optimizer_started = time.time()
            phase(phase='optimizer')
            return backend.training.optim_step(params)

    async def restore(committed):
        # Retire every dirty gradient before loading weights AND Adam state.
        phase(phase='discarding-gradients-after-likelihood-failure')
        await backend.close(False)
        backend.service = None
        info = await backend.connect(committed)
        save(backend.meter.path.parent/'provider-info.json', info)
        phase(phase='restored-after-likelihood-failure')

    phase(phase='backward', chunks=len(chunks), completed=0, chunk=1)
    try:
        summary, optim = await native.guarded_update(Client(), chunks, c, checkpoint, restore,
            pipeline_depth=PIPELINE_DEPTH, await_call=self.meter.wait, on_result=received)
    except native.LikelihoodMismatch as exc:
        save(folder/'native-likelihood-failure.json', dict(reason=str(exc), records=exc.audits,
             restored=exc.restored, optimizer_forbidden=True, updated_at=time.time()))
        raise
    save(folder/'optimizer.json', optim.model_dump(mode='json'))
    save(folder/'transport-timing.json', dict(transport='native_ppo', pipeline_depth=PIPELINE_DEPTH,
         checkpoint=checkpoint, backward_seconds=optimizer_started-started,
         optimizer_seconds=time.time()-optimizer_started, chunk_timings=summary['timings']))
