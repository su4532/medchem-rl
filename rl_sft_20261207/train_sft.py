"""Filtered self-imitation SFT of Inkling-2-Mini (LoRA r16) on Tinker.

Loss: token cross-entropy on assistant output tokens only (prompt masked),
mean over output tokens in each optimizer step. Inputs are exactly the
original rendered prompts the model saw; no evaluator labels enter them.
Saves training state + sampler weights after every epoch (final checkpoint is
the pre-declared evaluation target; no validation-based selection).
"""
import argparse, json, math, os, random, time
from pathlib import Path
import tinker

FREE_MODEL = 'thinkingmachines/Inkling-2-Mini:peft:65536:free'


def load(path):
    return [json.loads(l) for l in open(path)]


def datum(row, scale):
    p, c = row['input_ids'], row['output_ids']
    ids = p + c
    off = len(p) - 1
    return tinker.Datum(model_input=tinker.ModelInput.from_ints(ids[:-1]), loss_fn_inputs={
        'target_tokens': ids[1:], 'weights': [0.] * off + [scale] * len(c)})


def chunks(rows, token_budget):
    out, cur, n = [], [], 0
    for r in rows:
        t = len(r['input_ids']) + len(r['output_ids'])
        if cur and n + t > token_budget:
            out.append(cur); cur, n = [], 0
        cur.append(r); n += t
    if cur: out.append(cur)
    return out


def nll(tc, rows, budget):
    tot, n = 0., 0
    for ch in chunks(rows, budget):
        res = tc.forward([datum(r, 1.) for r in ch], 'cross_entropy').result()
        for r, o in zip(ch, res.loss_fn_outputs):
            lp = o['logprobs'].to_torch()[-len(r['output_ids']):]
            tot -= float(lp.sum()); n += len(r['output_ids'])
    return tot / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(Path.home() / 'cluster-results/local/medchem-rl/sft-20261207/data'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--rank', type=int, default=16)
    ap.add_argument('--token-budget', type=int, default=120000)
    ap.add_argument('--init-state', default=None, help='optional tinker state to start from')
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--nll-max', type=int, default=64, help='subsample held-out turns scored for NLL (cost control)')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('TINKER_API_KEY', (Path.home() / '.config/tinker/api-key').read_text().strip())
    train, held = load(Path(a.data) / 'train.jsonl'), load(Path(a.data) / 'heldout.jsonl')
    rng = random.Random(a.seed)
    if len(held) > a.nll_max:
        held = random.Random(99).sample(held, a.nll_max)  # fixed subset across runs
    log = open(out / 'log.jsonl', 'a')
    def emit(**kw):
        kw['t'] = time.time(); log.write(json.dumps(kw) + '\n'); log.flush(); print(kw, flush=True)

    usage = tinker.AdminClient().get_current_checkpoint_storage_usage().result().model_dump(mode='json')
    if usage['effective_rate_usd_per_gigabyte_month'] != 0:
        raise RuntimeError('Checkpoint storage is not free; stopping')
    svc = tinker.ServiceClient(display_name='Medchem elite-recall SFT')
    if a.init_state:
        tc = svc.create_training_client_from_state(a.init_state)
    else:
        tc = svc.create_lora_training_client(base_model=FREE_MODEL, rank=a.rank, seed=a.seed,
                                             train_mlp=True, train_attn=True, train_unembed=False)
    info = tc.get_info().model_dump(mode='json')
    assert info['model_data']['model_name'] == FREE_MODEL and info['is_lora']
    json.dump(dict(args=vars(a), n_train=len(train), n_held=len(held)), open(out / 'config.json', 'w'), indent=1)
    emit(event='start', heldout_nll=nll(tc, held, a.token_budget))
    steps_per_epoch = math.ceil(len(train) / a.batch)
    total, step = steps_per_epoch * a.epochs, 0
    for ep in range(a.epochs):
        rng.shuffle(train)
        for b in range(steps_per_epoch):
            batch = train[b * a.batch:(b + 1) * a.batch]
            ntok = sum(len(r['output_ids']) for r in batch)
            for ch in chunks(batch, a.token_budget):
                tc.forward_backward([datum(r, 1. / ntok) for r in ch], 'cross_entropy').result()
            lr = a.lr * (1 - step / total)
            res = tc.optim_step(tinker.AdamParams(learning_rate=lr, beta1=.9, beta2=.95, eps=1e-8,
                                                  weight_decay=0., grad_clip_norm=1.)).result()
            step += 1
            emit(event='step', epoch=ep, step=step, lr=lr, tokens=ntok,
                 grad=res.metrics.get('unclipped_grad_l2:mean'))
        state = tc.save_state(f'sft-epoch{ep+1}').result().path
        sampler = tc.save_weights_for_sampler(f'sft-epoch{ep+1}-sampler').result().path
        emit(event='epoch', epoch=ep + 1, state=state, sampler=sampler, heldout_nll=nll(tc, held, a.token_budget))
    emit(event='done')


if __name__ == '__main__':
    main()
