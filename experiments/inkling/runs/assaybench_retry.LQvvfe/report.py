"""Summarize the independent replay. Run verify.sh --final first."""
from pathlib import Path
import json,csv,gzip,yaml,collections
P=Path('../external_acquisition_check.WwIhiV')
def load(n):return json.loads(Path(n).read_text())
def rows(n):return list(csv.DictReader(open(n)))
def total(r,k):return sum(int(x[k]) for x in r)
def num(r,k,v):return sum(x[k]==v for x in r)
def info(r,kind):
 return load(Path(kind)/r['model']/r['feedback']/('%02d-summary.json'%int(r['turn'])))
def draws(rr,kind):
 return {a['key']:a for r in rr for a in info(r,kind)['attempts'] if a['origin']!='frozen'}
orig=rows('original-rounds.csv')
new=rows('retry-rounds.csv')
probes=rows('fixed-retries.csv')
comp=rows('comparison.csv')
assert len(orig)==len(new)==38 and len(probes)==7 and len(comp)==8
manifest=load(P/'minos-manifest.json')
assert len(manifest['families']['coldstart']['tasks'])==34 and len(load(P/'minos-scores.json'))==34
counts=collections.Counter(t['screen'] for t in manifest['families']['seeded']['tasks'])
assert len(counts)==29 and set(counts.values())=={5}
assert len({r['dataset_name'] for r in yaml.safe_load((P/'assayloop-test.yaml').read_text())['screens']})==20
main=draws(new,'branches')
extra=draws(probes,'fixed')
calls={**main,**extra}
assert set(calls)=={f.parent.name for f in Path('cache').glob('*/sample.json.gz')}=={f.parent.name for f in Path('cache').glob('*/request.json.gz')}
assert len(extra)==7
attempts=[r for r in new if int(r['retry'])]
nfirst=len(main)-len(attempts)
assert all(r['first_loop']==r['retry'] for r in new)
tokens=total(new,'all_tokens')
oldtok=total(orig,'all_tokens')
text=[]
add=text.append
add('# AssayBench-Loop with one retry')
add(f"**{total(new,'usable')}/38 distinct decisions produced measurable selections** under the retry rule, compared with {total(orig,'usable')}/38 originally. At the seven frozen histories where the original model responses looped, {total(probes,'usable')}/7 fresh draws produced measurable selections. These are two separate comparisons.")
add('## Are there enough completions?')
add("There is enough evidence to check retry behavior and score this one screen. We have one of 20 AssayBench-Loop screens with one 10-round trajectory per policy and feedback condition. MINOS has 145 seeded tasks across 29 screens and 34 cold starts, but no recorded completions from our models. Neither benchmark presently supports a cross-screen model comparison. The five MINOS starts within each screen share the same pool.")
add('## Scores at 1,000 proposed slots per trajectory')
table=['| Model | Feedback | Usable rounds before → after | Measured | Hits of 216 | Recovery | Enrichment |','|---|---|---:|---:|---:|---:|---:|']
for a in comp[:4]:
 b=next(x for x in comp[4:] if (a['model'],a['feedback'])==(x['model'],x['feedback']))
 assert a['rounds']==b['rounds']=='10'
 tag='Base' if a['model']=='base' else 'PPO 300'
 table.append(f"| {tag} | {a['feedback']} | {a['usable']} → {b['usable']} | {a['measured']} → {b['measured']} | {a['hits']} → {b['hits']} | {float(a['recall']):.2f}% → {float(b['recall']):.2f}% | {float(a['enrichment']):.2f}× → {float(b['enrichment']):.2f}× |")
add('\n'.join(table))
add("The policies share the seed schedule. Each model shares its first response across feedback conditions, yielding 38 distinct decisions. Rounds depend on earlier choices. A usable response has at least one valid, newly selected symbol measured in screen 1985. Partial responses count under the benchmark rules. Each empty round still uses its scheduled batch. Recovery counts distinct hits in this screen. The reference scorer verified acquisition masks, hit recovery and enrichment at every round.")
add(f"On the new paths, {num(new,'first_stop','stop')}/38 first draws stopped normally. Of {len(attempts)} eligible loops, {total(attempts,'usable')} were rescued. Only {num(new,'measured','100')}/38 decisions filled all 100 measurable slots, compared with {num(orig,'measured','100')}/38 originally. The table above includes all scheduled rounds.")
add('### A comparison at equal numbers of measurements')
equal=rows('matched-counts.csv')
for row in equal:
 label='With feedback' if row['feedback']=='real' else 'With feedback hidden'
 add(f"{label}, the first {row['first_n_valid_measurements']} valid measurements yielded {row['base_hits']} hits for the base policy and {row['rl300_hits']} for update 300.")
add('This [secondary check](matched-counts.csv) compares the earliest accepted measurements in model order up to the smaller count in each condition. It can cut through a batch and conditions on the observed number of measurements. The official scores above retain the entire fixed 1,000-slot budget.')
add('### Distinct decision counts by model')
for model in ('base','rl300'):
 prior=[r for r in orig if r['model']==model]
 now=[r for r in new if r['model']==model]
 fixed=[r for r in probes if r['model']==model]
 label='Base' if model=='base' else 'Update 300'
 add(f"{label} went from {total(prior,'usable')}/19 to {total(now,'usable')}/19 usable decisions. It rescued {total(fixed,'usable')}/{len(fixed)} of its original loop failures. Token count across that policy’s two trajectories went from {total(prior,'all_tokens'):,} to {total(now,'all_tokens'):,} including retries.")
add('## Retrying the original failures at their exact histories')
add('The following checks use the seven original states. Some states disappear when an earlier retry succeeds. Each response appears in a trajectory only if its request is identical. The probe results below are never added separately to trajectory scores.')
table=['| Model | Feedback | Round | Cycle period | Retry tokens | Stop | New measurements | New hits |','|---|---|---:|---:|---:|---|---:|---:|']
for r in probes:
 a,b=info(r,'fixed')['attempts']
 table.append(f"| {r['model']} | {r['feedback']} | {r['turn']} | {a['period']} | {b['tokens']:,} | {r['final_stop']} | {r['measured']} | {r['new_hits']} |")
add('\n'.join(table))
add('## Cost and protocol')
add(f"Reused {38-nfirst} first draws with identical requests and sampled {nfirst} new downstream first draws. The original protocol generated {oldtok:,} output tokens. The new protocol used {tokens:,}, including {tokens-total(new,'first_tokens'):,} for retries, a {100*(tokens/oldtok-1):+.1f}% change. Shared first decisions count once. Executing the follow-up required {len(calls)} new Tinker calls totaling {total(calls.values(),'tokens'):,} tokens including {len(calls)-len(main)} additional diagnostic draws. No early cancellation or compute matching.")
add('Inkling 2 Mini free tier, original model and fixed update-300 rank-8 adapter. Effort 0.05, temperature 1, top-p 0.95, top-k 20, output limit 32,768. A completed length stop qualifies only before the answer starts, with at least eight exact copies of a 1–64 token block spanning at least 256 tokens through the end. One retry adds 1,000,000 to the scheduled seed. Every other request field stays fixed. Neither answer quality nor hits affect eligibility. The replacement is scored once, even if empty. No training or new persistent checkpoints.')
add('## Reproduction and evidence')
add('[Original pilot](../external_acquisition_check.WwIhiV/README.md) · [MINOS data](../external_acquisition_check.WwIhiV/Minos.md) · [Scores](comparison.csv) · [Attempts](retry-rounds.csv) · [Original failures](fixed-retries.csv) · [Plan](plan.json) · [Code](retry.py)')
add('From this folder, replay the saved decisions and verify the scores offline with these commands.')
add('    ../.venv-tinker/bin/python -B retry.py --replay\n    sh verify.sh --final\n    python3 matched_counts.py\n    ../.venv-tinker/bin/python -B report.py')
add('The branches folder contains regenerated trajectories. The fixed folder holds the seven original-state checks. Cache entries use a hash of the full serialized request. Each summary links the attempts to their request hashes. Keep the raw traces private.')
Path('README.md').write_text('\n\n'.join(text)+'\n')
print('\n'.join(text[:10]))
