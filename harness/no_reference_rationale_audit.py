"""Offline name audit of no-reference Astra/Luna/Qwen public rationales."""
import collections
import hashlib
import json
from pathlib import Path
import re
import unicodedata

HERE=Path(__file__).resolve().parent
ROOT=HERE/'no-reference-rationale-audit-20261112'
MODELS=['astra-high','luna-high','qwen-thinking']

def ascii_text(s):
    return unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode().casefold()

def parts(s):return re.findall('[a-z]+|[0-9]+',ascii_text(s))

def main():
    ROOT.mkdir(exist_ok=True)
    catalog_path=HERE/'patent-target-probes-20261112/filtered-ligands.json'
    catalog=json.loads(catalog_path.read_text());aliases=collections.defaultdict(list)
    for l in catalog:
        for name in set([l['display_name'],l['name']]+l['names_recalled']):
            tokens=tuple(parts(name))
            if len(''.join(tokens))<3:continue
            rec=dict(cid=l['cid'],target_id=l['target_id'],display_name=l['display_name'],matched_alias=name)
            if rec not in aliases[tokens]:aliases[tokens].append(rec)
    keys=sorted(aliases,key=lambda k:len(''.join(k)),reverse=True)
    pattern=re.compile(r'(?<![a-z0-9])(?:'+ '|'.join('[^a-z0-9]*'.join(re.escape(t) for t in k) for k in keys) + r')(?![a-z0-9])')
    manifest=json.loads((HERE/'memory-benchmark-20261112/manifest.private.json').read_text())['environments']
    pilot=set(json.loads((HERE/'memory-history-pilot-20261112/manifest.private.json').read_text())['environments'])
    totals=collections.Counter();episodes=collections.defaultdict(set);matches=[];generic=[];sources=[]
    roots=[]
    for rep in [1,2,3]:
        for model in MODELS:
            roots.append(('corrected_control',rep,model,HERE/f'memory-benchmark-20261112/replicate-{rep}/runs/{model}--control'))
            if rep==1:
                old='frontier100-q75-state-20261109' if model=='luna-high' else 'frontier100-q75-extensions-20261109'
                path=HERE/old/'runs'/model
            else:path=HERE/f'frontier100-q75-triplicate-20261109/replicate-{rep}/runs/{model}'
            roots.append(('historical_baseline',rep,model,path))
    for suite,rep,model,path in roots:
        assert path.is_dir(),path
        for p in sorted(path.glob('*/step-*.transition.json')):
            raw=p.read_bytes();d=json.loads(raw);eid=p.parent.name;tid=manifest[eid]['target_overlay'].get('probe_target_id')
            text=d['rationale'];key=(suite,model);totals[key]+=1;episodes[key].add((rep,eid))
            matches_here=[]
            for hit in pattern.finditer(ascii_text(text)):
                names=aliases[tuple(parts(hit.group()))]
                matches_here.append(dict(text=hit.group(),catalog=names,
                    matches_current_corrected_target=any(n['target_id']==tid for n in names)))
            info=dict(suite=suite,model=model,replicate=rep,environment=eid,target_id=tid,
                pilot_environment=eid in pilot,step=d['decision_index']+1,rationale=text,
                path=str(p),sha256=hashlib.sha256(raw).hexdigest())
            if matches_here:
                obs=d['observation'];context=json.dumps(obs.get('task',{}),ensure_ascii=False)
                info.update(matches=matches_here,names_in_supplied_task_context=[m.group() for m in pattern.finditer(ascii_text(context))])
                matches.append(info)
                print(json.dumps({'MATCH':info},ensure_ascii=False),flush=True)
            if re.search(r'\b(?:known|literature|external|reference|recogniz\w*|familiar|approved|clinical|marketed|drug|pharmacophore)\b',text,re.I):
                generic.append(info)
            sources.append(dict(path=str(p),sha256=info['sha256']))
        print(json.dumps(dict(progress=suite,model=model,replicate=rep,total_so_far=totals[(suite,model)])),flush=True)
    summary=[dict(suite=suite,model=model,rationales=n,episodes_with_valid_decisions=len(episodes[(suite,model)]),
        name_match_candidates=sum(m['suite']==suite and m['model']==model for m in matches),
        pilot_name_match_candidates=sum(m['suite']==suite and m['model']==model and m['pilot_environment'] for m in matches))
        for (suite,model),n in sorted(totals.items())]
    result=dict(status='candidate_scan_complete_manual_review_required',scope='Astra/Luna/Qwen, corrected no-reference controls and original three-repeat baseline, all 100 environments. Qwen corrected controls include partial saved episodes. Only saved valid-decision rationales, never hidden reasoning.',
        method='Search all verified recall catalog names/aliases (including compounds from other targets), allowing punctuation and spacing variation. Short names of three or more alphanumeric characters included. Check matched terms against supplied task descriptions. Lexical candidates require manual context review; absence of a name does not show absence of internal knowledge.',
        catalog_sha256=hashlib.sha256(catalog_path.read_bytes()).hexdigest(),summary=summary,matches=matches,
        generic_candidates=generic,source_files=sources,new_model_calls=0)
    (ROOT/'candidate-scan.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(dict(summary=summary,match_candidates=len(matches),generic_candidates=len(generic)),indent=2),flush=True)

if __name__=='__main__':main()
