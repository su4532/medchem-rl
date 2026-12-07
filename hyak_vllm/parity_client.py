"""Re-score Tinker's parity turns on a vLLM server and compare per-token logprobs."""
import json, statistics, sys, time, urllib.request

ref_path, url, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
models = sys.argv[4].split(',')          # e.g. "base=/path/model,sft_epoch1=sft"
ref = json.load(open(ref_path))


def score(model, ids, n_out):
    body = json.dumps(dict(model=model, prompt=ids, max_tokens=1, temperature=0,
                           prompt_logprobs=0)).encode()
    req = urllib.request.Request(url + '/v1/completions', body, {'Content-Type': 'application/json'})
    r = json.load(urllib.request.urlopen(req, timeout=600))
    pl = r['choices'][0]['prompt_logprobs']
    lps = []
    for tok, d in zip(ids[-n_out:], pl[-n_out:]):
        lps.append(d[str(tok)]['logprob'])
    return lps


report = {}
for spec in models:
    name, served = spec.split('=')
    diffs, nll_v, nll_t, t0 = [], [], [], time.time()
    for t in ref['turns']:
        ids = t['input_ids'] + t['output_ids']; n = len(t['output_ids'])
        v = score(served, ids, n); tk = t['tinker'][name]
        diffs += [abs(a - b) for a, b in zip(v, tk)]
        nll_v.append(-sum(v) / n); nll_t.append(-sum(tk) / n)
    report[name] = dict(served=served, turns=len(nll_v), tinker_nll=statistics.mean(nll_t),
                        vllm_nll=statistics.mean(nll_v), mean_abs_token_logprob_diff=statistics.mean(diffs),
                        p99_abs_token_logprob_diff=sorted(diffs)[int(.99 * len(diffs))], seconds=time.time() - t0)
    print(name, json.dumps(report[name]), flush=True)
json.dump(report, open(out_path, 'w'), indent=1)
