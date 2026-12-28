"""Turn-local surcharge on sampled reasoning only. No changes to outcomes or LOO."""
import math
import statistics

THRESHOLD, LIMIT, MAX_ELITES, CUTOFF_ELITES = 8192, 16384, .10, .50
MODEL, THINK, TEXT, END, EOS = 200001,200008,200004,200010,200006

def verify_tokenizer(tok):
    for i,w in [(MODEL,'message_model'),(THINK,'content_thinking'),(TEXT,'content_text'),
                (END,'end_message'),(EOS,'content_model_end_sampling')]:
        if tok.decode([i])!='<|'+w+'|>':raise ValueError('Unexpected renderer version')

def measure(record, check=None):
    ids=record['output_ids']
    reason=record['stop_reason']
    if reason not in ('stop','length') or not ids or len(ids)>LIMIT:
        raise ValueError('Unknown sampling outcome')
    cutoff=reason=='length'
    if record['ended_with_eos']==cutoff or (cutoff and len(ids)!=LIMIT):
        raise ValueError('Inconsistent stopping condition')
    if record['sampling_params']['max_tokens']!=LIMIT:
        raise ValueError('Unexpected response limit')
    channel=None
    think=visible=0
    for i,t in enumerate(ids):
        if t in (THINK,TEXT) and i and ids[i-1]==MODEL:channel=t
        elif t in (END,EOS,MODEL):channel=None
        elif channel==THINK:think+=1
        elif channel==TEXT:visible+=1
    if check and record.get('parsed_messages'):
        # Only compare text reconstructed from tokens, never re-tokenize text.
        parts=[]
        for i,t in enumerate(ids):
            if t==THINK and i and ids[i-1]==MODEL:
                j=ids.index(END,i+1) if END in ids[i+1:] else len(ids)
                parts.append(check.decode(ids[i+1:j]))
        assert ''.join(parts)==''.join(m.get('reasoning_content') or '' for m in record['parsed_messages'])
        assert think==sum((ids.index(END,i+1)-i-1) for i,t in enumerate(ids) if t==THINK and i and ids[i-1]==MODEL)
    fraction=1. if cutoff else min(1.,max(0.,(think-THRESHOLD)/(LIMIT-THRESHOLD)))
    return dict(reasoning=think,visible=visible,generated=len(ids),cutoff=cutoff,
                fraction=fraction,committed=record['assay_committed'],
                assay_index=record['assay_index'],turn=record['turn'],
                invalid=not record['assay_committed'] and not cutoff)

def adjust(scores, traces, original, enabled, check=None):
    E=scores[0]['elite_count']
    assert len(scores)==len(traces)==len(original)==8 and E>=1
    lanes=[]; audit=[]
    for score,records,values in zip(scores,traces,original,strict=True):
        assert score['elite_count']==E
        assert all(r==0 or math.isclose(r,1/E) for r in score['immediate_rewards'])
        a=[];changes=[]
        for r,v in zip(records,values,strict=True):
            meta=measure(r,check)
            # A length stop replaces the ramp, including a cutoff during visible text.
            elite_cost=CUTOFF_ELITES if meta['cutoff'] else MAX_ELITES*meta['fraction']
            cost=elite_cost/E if enabled else 0.
            new=v-cost if cost else v
            assert math.isfinite(new) and abs(v*7*E-round(v*7*E))<1e-8
            assert v<=1e-12 or new>0
            assert (new==v) if not cost else (new<v)
            if enabled and meta['cutoff']:assert v<=0 and new<0 and not meta['committed']
            a.append(new)
            changes.append(dict(**meta,original=v,local_cost=cost,applied=new))
        lanes.append(a); audit.append(changes)
    if not enabled:assert lanes==original
    return lanes,audit

def summarize(audit,E):
    rows=[r for lane in audit for r in lane]
    den=sum(abs(r['original'])*r['generated'] for r in rows)
    mass=sum(r['local_cost']*r['generated'] for r in rows)
    return dict(turns=len(rows), long_turns=sum(r['reasoning']>THRESHOLD for r in rows),
         charged=sum(r['local_cost']>0 for r in rows), cutoffs=sum(r['cutoff'] for r in rows),
         originally_neutral_cutoffs=sum(r['cutoff'] and r['original']==0 for r in rows),
         new_negative=sum(r['original']==0 and r['applied']<0 for r in rows),
         positive_reversed=sum(r['original']>1e-12 and r['applied']<=0 for r in rows),
         original_mass=den,extra_mass=mass,reasoning_tokens=sum(r['reasoning'] for r in rows),
         total_tokens=sum(r['generated'] for r in rows),charge_elites=sum(r['local_cost']*E for r in rows),
         cost_only=bool(mass and den==0))
