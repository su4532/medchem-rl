"""Generate a compact offline report after importing verified summaries."""
import csv,hashlib,json,math
from pathlib import Path
root=Path(__file__).resolve().parent
read=lambda f:json.loads((root/f).read_text())
sha=lambda f:hashlib.sha256((root/f).read_bytes()).hexdigest()
s=read('sweep/verified.json')
assert s['report']==sha('sweep/report.json') and s['plan']==sha('sweep/plan.json')
assert s['requests']==512 and s['matched_inputs']==128
header=['# Sampling throughput at checkpoint 450','',
        'Two matched passes used 64 saved training decisions each. Each pass was replayed with the same prompts, seeds, temperature, 16,384-token response limit and effort 0.05 at four request limits. The second pass reversed the order. Rates include the wait for the last response. A valid action passes the format and legal frontier checks for its saved state. No action changes the next test input.','',
        '| Requested | Mean in flight | Tokens/s | Valid actions/h | Valid / 128 | Cutoffs | Median latency (s) | p95 (s) | HTTP 429 |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k in ('8','16','32','64'):
    x=s['table'][k]
    header.append(f"| {k} | {x['mean_active']:.1f} | {x['tps']:,.0f} | {x['valid_per_hour']:,.0f} | {x['valid']} | {x['cutoffs']} | {x['median_s']:.1f} | {x['p95_s']:.1f} | {x['sdk_events'].get('http_429',0)} |")
header+=['',f"The smallest request limit within 5% of peak valid throughput was **{s['selected']}**. The 16-request rate was {s['table']['16']['valid_per_hour']/s['table']['8']['valid_per_hour']:.2f}× the 8-request rate. The pilot uses up to {s['pilot_cap']} concurrent calls across two groups of eight, which limits policy lag to one learner update.",'',
         'The SDK log counters cover observed HTTP responses and warnings. Server-side queueing can occur without a visible rate-limit response. These brief tests include startup and tail latency, especially at 64 where each pass has one wave. Results may change with service load and longer queues. [Per-pass numbers and warnings](sweep/verified.json).']
if (root/'pilot/verified.json').exists() and (root/'pilot/report.json').exists():
    v=read('pilot/verified.json')
    assert v['hashes']['report.json']==sha('pilot/report.json')
    p=read('pilot/report.json')
    assert p['complete'] and v['rollouts']==p['rollouts']==64
    hist=list(csv.DictReader((root.parent/'rl_throughput_450_20261226/updates.csv').open()))
    g=p['groups'];assert len(g)==8 and [a['target'] for a in hist[-8:]]==[a['target'] for a in g]
    header+=['','## Asynchronous training','',f"One optimizer processed {p['steps']} updates from {len(g)} groups. {p['lagged_steps']} updates used rollouts from the previous snapshot. Peak concurrent requests reached {p['peak_requests']}. Sampling overlapped learner work for {p['overlap_seconds']:.1f} seconds. The largest fraction of active tokens outside the PPO clipping interval in any update was {p['max_clipped']:.3%}.",'',
             '| Workload | Updates/h | Rollouts/h | New assays/h | Generated tokens/s | Tokens/assay |','|---|---:|---:|---:|---:|---:|']
    for rows,name in [(hist,'Earlier 50 updates'),(hist[-8:],'Earlier 8 updates on the same targets')]:
        dt=sum(float(z['wall']) for z in rows)
        assays=sum(int(z['assays']) for z in rows);tok=sum(int(z['tokens']) for z in rows)
        header.append(f'| {name} | {3600*len(rows)/dt:.2f} | {28800*len(rows)/dt:.1f} | {3600*assays/dt:.0f} | {tok/dt:.0f} | {tok/assays:,.0f} |')
    header+=[f"| Async pilot | {p['updates_per_hour']:.2f} | {p['rollouts_per_hour']:.1f} | {p['assays_per_hour']:.0f} | {sum(x['total_tokens'] for x in g)/p['committed_session_seconds']:.0f} | {p['tokens_per_assay']:,.0f} |",'',
             f"Training elite recall averaged {p['macro_training_recall']:.2f}% across eight targets with a 20% assay budget including the supplied start. There were {p['cutoffs']} output limits and {p['invalid_including_cutoffs']-p['cutoffs']} other invalid actions. The comparison uses historical timings. Sampling load, seeds, checkpoint and trajectory lengths differed. Times include committed work from the first sampling request through the last checkpoint in each session. They exclude setup and any discarded work. This pilot measures throughput. It cannot establish a gain in held-out recall.",'',
             '[Pilot report](pilot/report.json) · [Replay checks](pilot/verified.json)']
elif (root/'pilot/STOPPED.md').exists():
    header+=['','## Async pilot outcome','','The [async pilot stopped](pilot/STOPPED.md) before the second optimizer step. The learner rejected the first group generated one update earlier. Checkpoint 450 remains the saved model.']
(root/'RESULTS.md').write_text('\n'.join(header)+'\n')
print('\n'.join(header))
