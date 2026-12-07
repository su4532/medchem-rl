"""Score fixed benchmark turns with Tinker so another backend can be checked against it.

For each turn: prompt+completion token ids and Tinker's per-token logprobs of the
completion, under both the base and the SFT sampler. A self-hosted backend must
reproduce these on the same token ids before its eval numbers are trusted.
"""
import argparse, json, os, random, statistics
from pathlib import Path
import tinker

SAMPLERS = {
    'base': 'tinker://3cfff649-4160-5db0-92ee-799caea7374c:train:0/sampler_weights/policy-4ff4678b721cbaf0',
    'sft_epoch1': 'tinker://0da2f171-f0e7-5c38-b9e9-7a4fb87fdc4a:train:0/sampler_weights/sft-epoch1-sampler',
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(Path.home() / 'cluster-results/local/medchem-rl/sft-20261207/oracle-data-full/heldout.jsonl'))
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.environ.setdefault('TINKER_API_KEY', (Path.home() / '.config/tinker/api-key').read_text().strip())
    rows = [json.loads(l) for l in open(a.data)]
    rows = random.Random(7).sample(rows, a.n)
    svc = tinker.ServiceClient()
    out = []
    for name, path in SAMPLERS.items():
        sc = svc.create_sampling_client(model_path=path)
        futs = [sc.compute_logprobs(tinker.ModelInput.from_ints(r['input_ids'] + r['output_ids']),
                                    prompt_logprobs_last_n=len(r['output_ids'])) for r in rows]
        for i, (r, f) in enumerate(zip(rows, futs)):
            lp = f.result()[-len(r['output_ids']):]
            if name == 'base':
                out.append(dict(i=i, input_ids=r['input_ids'], output_ids=r['output_ids'], tinker={}))
            out[i]['tinker'][name] = lp
        nll = statistics.mean(-sum(o['tinker'][name]) / len(o['output_ids']) for o in out)
        print(name, 'mean per-token NLL over', len(out), 'turns: %.4f' % nll, flush=True)
    json.dump(dict(samplers=SAMPLERS, turns=out), open(a.out, 'w'))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
