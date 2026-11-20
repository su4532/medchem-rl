"""Read-only audit/report of model-produced extraction artifacts."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import shutil
import patent_rich_five as base

ROOT=base.ROOT


def norm(s):return re.sub(r'\s+',' ',str(s)).strip()


def referenced(ref,src):
    if not isinstance(ref,str):return None
    m=re.fullmatch(r'table:(\d+)(?:,row:(\d+))?(?:,col:(\d+))?',ref)
    if m:
        t=src['tables'][int(m[1])]
        if m[2] is None:return json.dumps(t['rows'],ensure_ascii=False)
        row=t['rows'][int(m[2])]
        return row[int(m[3])] if m[3] is not None else ' '.join(row)
    m=re.fullmatch(r'line:(\d+)',ref)
    if m:return src['lines'][int(m[1])-1] if int(m[1])>0 else None
    m=re.fullmatch(r'block:(B\d+)',ref)
    if m:return next(b['text'] for b in src['blocks'] if b['block_id']==m[1])
    return None


def numeric(v):return isinstance(v,(int,float)) or (isinstance(v,str) and bool(re.fullmatch(r'[+-]?(?:\d*\.)?\d+(?:[eE][+-]?\d+)?',v.strip())))


def usage(directory,previous=None):
    prev=(previous or {}).copy();summed=Counter();cost=0;generations=0;large=0
    for line in (directory/'events.jsonl').read_text().splitlines():
        e=json.loads(line)
        if e['method']!='thread/tokenUsage/updated':continue
        u=e['params']['tokenUsage'];total=u['total']
        if total['totalTokens']<=prev.get('totalTokens',0):continue
        delta={k:v-prev.get(k,0) for k,v in total.items() if isinstance(v,(int,float))}
        assert all(v>=0 for v in delta.values()),delta
        assert delta['inputTokens']==u['last']['inputTokens'] and delta['outputTokens']==u['last']['outputTokens']
        generations+=1;summed.update(delta)
        inp=delta['inputTokens'];cached=delta.get('cachedInputTokens',0);write=delta.get('cacheWriteInputTokens',0);out=delta['outputTokens'];long=inp>272000;large+=long
        cost+=((inp-cached-write)*10+cached+write*12.5)*(2 if long else 1)/1e6+out*50*(1.5 if long else 1)/1e6
        prev=total.copy()
    final=json.loads((directory/'result.json').read_text())['token_usage']['total']
    assert dict(summed)=={k:v-(previous or {}).get(k,0) for k,v in final.items() if isinstance(v,(int,float))}
    return dict(**dict(summed),generations=generations,requests_over_272k=large,standard_api_equivalent_usd=cost)


def main():
    base.check();manifest=json.loads((ROOT/'manifest.json').read_text());report=[];phases={'initial':[],'followup':[]}
    exports=ROOT/'exports';exports.mkdir(exist_ok=True)
    for selection in manifest['selected']:
        patent=selection['patent'];initial=ROOT/'runs'/patent;revision=ROOT/'revisions'/patent
        active=revision if (revision/'result.json').exists() else initial
        if not (active/'result.json').exists():raise RuntimeError('Patent not complete: '+patent)
        src=json.loads((ROOT/'sources'/patent/'source.json').read_text());data={n:json.loads((active/'artifacts'/(n+'.json')).read_text()) for n in ['assays','compounds','measurements','nomenclature','coverage']}
        validation=base.validate(active,src);assert validation['valid']
        invalid=[];raw_mismatch=[];missing_cell_refs=[];table_source_measurements=0
        for kind in ['assays','compounds','measurements']:
            for i,r in enumerate(data[kind]):
                chunks=[]
                for ref in r['source_refs']:
                    try:v=referenced(ref,src)
                    except (IndexError,KeyError,StopIteration):v=None
                    if v is None:
                        # Some HTML rows omit the final empty TD entirely. A
                        # blank outcome can refer to that logical column without
                        # inventing a numeric source value; retain this separately.
                        m=re.fullmatch(r'table:(\d+),row:(\d+),col:(\d+)',ref) if isinstance(ref,str) else None
                        absent=False
                        if kind=='measurements' and m and r.get('raw_value')=='':
                            try:absent=int(m[3])>=len(src['tables'][int(m[1])]['rows'][int(m[2])])
                            except IndexError:pass
                        if absent:missing_cell_refs.append(dict(record=i,ref=ref,reason='Blank outcome references an absent trailing physical cell; row exists.'))
                        else:invalid.append(dict(kind=kind,record=i,ref=ref))
                    else:chunks.append(v)
                # Exact whole-cell or paired-cell fragment containment, not semantic adjudication.
                if kind=='measurements' and any(isinstance(x,str) and re.fullmatch(r'table:\d+,row:\d+,col:\d+',x) for x in r['source_refs']):
                    table_source_measurements+=1
                    raw=norm(r['raw_value'])
                    if raw and not any(raw in norm(c) for c in chunks):raw_mismatch.append(dict(measurement_id=r['measurement_id'],raw_value=r['raw_value'],source_refs=r['source_refs']))
        cmap={c['compound_record_id']:c for c in data['compounds']}
        linked={m['compound_record_id'] for m in data['measurements'] if m['compound_record_id'] is not None}
        counts=dict(validation['counts'],numeric_result_records=sum(numeric(m['value']) for m in data['measurements']),
                    linked_compound_records=len(linked),linked_compound_records_with_names=sum(bool(cmap[c]['chemical_name_as_printed']) for c in linked),
                    source_ref_issues=len(invalid),missing_cell_reference_warnings=len(missing_cell_refs),table_raw_value_checks=table_source_measurements,table_raw_value_mismatches=len(raw_mismatch))
        initial_result=json.loads((initial/'result.json').read_text());u=usage(initial);revision_u=None
        s=json.loads((initial/'started.json').read_text())['time'];phases['initial'].append((s,s+initial_result['elapsed_seconds']))
        if active==revision:
            revision_u=usage(revision,initial_result['token_usage']['total']);rr=json.loads((revision/'result.json').read_text());s=json.loads((revision/'started.json').read_text())['time'];phases['followup'].append((s,s+rr['elapsed_seconds']))
        total=Counter({k:v for k,v in u.items() if isinstance(v,(int,float))})
        if revision_u:total.update(revision_u)
        row=dict(patent=patent,selection_reason=selection['selection_reason'],description_tokens_proxy=selection['description_tokens_proxy'],
            initial_interpretation=json.loads((initial/'interpretation.json').read_text()),final_interpretation=json.loads((active/'interpretation.json').read_text()),
            active_artifact_directory=str(active/'artifacts'),counts=counts,usage=dict(total),initial_usage=u,followup_usage=revision_u,
            unresolved_items=data['coverage'].get('unresolved_items'),validation=validation,source_reference_issues=invalid,missing_cell_reference_warnings=missing_cell_refs,table_raw_value_mismatches=raw_mismatch)
        report.append(row)
        dst=exports/patent;dst.mkdir(exist_ok=True)
        for name in data:shutil.copy2(active/'artifacts'/(name+'.json'),dst/(name+'.json'))
        base.save(dst/'provenance.json',dict(patent=patent,model=base.MODEL,effort=base.EFFORT,initial_run=str(initial),final_run=str(active),files={n+'.json':base.sha(dst/(n+'.json')) for n in data},note='Exports are copies of final model-produced JSON. Validation checks structure, joins and source reference/raw-value integrity, not exhaustive scientific accuracy.'))
    windows={k:max(e for s,e in v)-min(s for s,e in v) for k,v in phases.items() if v}
    totals=Counter()
    for r in report:totals.update(r['usage'])
    summary=dict(model=base.MODEL,effort=base.EFFORT,independent_patents=5,followup_turns=sum(bool(r['followup_usage']) for r in report),phase_wall_seconds=windows,usage=dict(totals),
        pricing=dict(source='https://developers.openai.com/api/docs/models/gpt-6-astra.md',uncached_input_per_million=10,cached_input_per_million=1,cache_write_per_million=12.5,output_per_million=50,long_context_threshold=272000,long_context_input_cache_multiplier=2,long_context_output_multiplier=1.5,note='Standard API-equivalent estimate from SDK receipts, not an invoice or verified subscription charge. Desktop orchestration and offline mocks excluded.'),
        patents=report,limitations=['Image pixels were not model inputs; structures and figure-only results can remain unresolved.','Source reference and raw-cell checks do not establish complete assay identification, chemically correct names or correct biological interpretation.','Named compound totals include intermediates and repeated source occurrences; linked named compounds describe recorded assay links, not OPSIN success.','First drafts and follow-up transcripts/artifacts are retained separately.'])
    base.save(ROOT/'summary.json',summary)
    lines=['Five diverse patent extractions — Astra Low','',f"Five independent patent sessions; {summary['followup_turns']} source-only follow-up turns.",f"Wall time by phase (seconds): {windows}",f"Cumulative SDK usage: {totals['totalTokens']:,} tokens; Standard API equivalent: ${totals['standard_api_equivalent_usd']:.4f}.",'']
    for r in report:
        c=r['counts'];lines.extend([r['patent']+' — '+r['selection_reason'],f"Description: {r['description_tokens_proxy']:,} o200k_base proxy tokens. Final model status: {r['final_interpretation']['status']}.",f"Assay records: {c['assays']}; outcome records: {c['measurements']} ({c['numeric_result_records']} scalar numeric); compound occurrences: {c['compounds']} ({c['named_compounds']} named).",f"Linked assay-compound records with names: {c['linked_compound_records_with_names']}/{c['linked_compound_records']}. Unlinked outcome records: {c['unresolved_measurement_links']}.",f"Source reference issues: {c['source_ref_issues']}; table raw-value checks: {c['table_raw_value_checks']}; mismatches requiring review: {c['table_raw_value_mismatches']}.",'Model report: '+r['final_interpretation']['report'],'Unresolved: '+json.dumps(r['unresolved_items'],ensure_ascii=False),'Exports: '+str(exports/r['patent']),''])
    lines+=['Limits:']+summary['limitations']
    (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(phases=windows,usage=dict(totals),patents=[dict(patent=r['patent'],status=r['final_interpretation']['status'],**r['counts']) for r in report]),indent=2))


if __name__=='__main__':main()
