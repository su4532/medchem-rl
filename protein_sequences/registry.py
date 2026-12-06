"""Canonical, provenance-preserving environment/construct sequence registry.

Recorded BindingDB chains are candidates, not automatically verified assay
constructs. Only reviewed assignments may be exported to a new model prompt.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sqlite3

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
ACCEPTED = {'verified_reference_construct_reconstruction', 'resolved_by_user_with_source_conflict', 'resolved_by_user', 'verified_assay_construct', 'resolved_scenario_only'}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def sequence_id(sequence):
    return 'sha256:'+hashlib.sha256(sequence.encode()).hexdigest()


def prefix_metadata(path):
    """Read target/source metadata without reading graph nodes or outcomes."""
    decoder = json.JSONDecoder()
    text = ''
    with path.open() as handle:
        while len(text) < 16*1024*1024:
            chunk = handle.read(65536)
            if not chunk:
                raise ValueError('Missing or incomplete source metadata: '+str(path))
            text += chunk
            match = re.search(r'"source_metadata"\s*:', text)
            if not match:
                continue
            try:
                source, _ = decoder.raw_decode(text[match.end():].lstrip())
                result = {'source_metadata': source}
                for key in ('target', 'organism', 'source_pool_id'):
                    found = re.search(r'"'+key+r'"\s*:', text)
                    result[key] = decoder.raw_decode(text[found.end():].lstrip())[0] if found else None
                return result
            except json.JSONDecodeError:
                continue
    raise ValueError('Source metadata prefix exceeds limit: '+str(path))


def classify(metadata):
    candidates = []
    issues = []
    for index, raw in enumerate(metadata.get('target_sequences') or [], 1):
        sequence = ''.join(raw.split()).upper()
        if not sequence or re.search(r'[^ACDEFGHIKLMNPQRSTVWYUO]', sequence):
            issues.append('chain_'+str(index)+'_invalid_or_ambiguous_residues')
        candidates.append(dict(chain_index=index, sequence=sequence))
    if not candidates:
        issues.append('no_recorded_target_sequence')
    if len(candidates) > 1:
        issues.append('multiple_recorded_chains_require_assignment_and_stoichiometry_review')
    target = metadata.get('target') or ''
    bounds = re.search(r'\[(\d+)\s*[-–]\s*(\d+)', target)
    if bounds:
        expected = int(bounds[2])-int(bounds[1])+1
        if len(candidates) != 1 or len(candidates[0]['sequence']) != expected:
            issues.append('recorded_sequence_length_disagrees_with_named_construct')
    if re.search(r'\[[^]]*[A-Z]\d+[A-Z]', target):
        issues.append('named_mutations_need_reference_sequence_verification')
    if metadata.get('bindingdb_reported_target_sequences') is not None:
        issues.append('source_assay_correction_requires_sequence_review')
    if not metadata.get('organism'):
        issues.append('organism_not_recorded')
    return candidates, issues


def write_review(assignments, queue, environments, panel_count):
    """Regenerate the user-facing queue whenever canonical mappings change."""
    panel=[e for e in environments if e['scope']=='frozen_benchmark_panel']
    pending=[v for v in queue if v['in_current_benchmark_panel'] and v['status']=='needs_resolution']
    unreviewed=sum(assignments[e['assignment_id']]['status']=='recorded_chain_unverified_construct' for e in panel)
    lines=[f'Sequence/construct review requested: current {panel_count}-environment panel','']
    excluded=[v for v in assignments.values() if v['in_current_benchmark_panel'] and v['status']=='excluded_by_user']
    if excluded:
        lines += ['Excluded from future sequence-enabled runs (historical inputs retained):']
        lines += [v['target']+': '+v['resolution']['decision'] for v in excluded]
        lines += ['']
    scenarios=[v for v in assignments.values() if v['in_current_benchmark_panel'] and v['status']=='resolved_scenario_only']
    if scenarios:
        lines += ['User-approved scenario-only contexts (no protein sequences):']
        lines += [v['target']+': '+v['resolution']['decision'] for v in scenarios]
        lines += ['']
    for key,value in assignments.items():
        if value['in_current_benchmark_panel'] and value['status']=='resolved_by_user_with_source_conflict':
            lines += [value['target']+' — USER-RESOLVED WITH SOURCE CONFLICT',value['resolution']['decision']]+value['issues']+['']
    lines += [f'{len(pending)} additional panel entries have automatically detected review issues.',
              'These are missing metadata or candidate/construct ambiguities, not all proven',
              f'sequence conflicts. Another {unreviewed} panel entries have recorded chains but',
              'their assayed constructs have not yet been independently verified.','']
    for index,value in enumerate(pending,1):
        assignment=assignments[value['assignment_id']]
        ids=[e['environment_id'] for e in panel if e['assignment_id']==value['assignment_id']]
        lines += [f"{index}. {value['target']}",'   Environment: '+', '.join(ids),
                  '   Recorded chain lengths: '+(', '.join(map(str,value['candidate_lengths'])) or 'none'),
                  '   Issues: '+'; '.join(value['issues']),
                  '   Requested resolution: assayed species, chain(s)/stoichiometry, exact domain',
                  '   boundaries/mutations/isoform, and a sequence or accession/version.',
                  '   Source: '+str(assignment['source_metadata'].get('source_url') or 'See assignments.json'),
                  '   Decision: UNRESOLVED','']
    (HERE/'REVIEW.txt').write_text('\n'.join(lines)+'\n')
    write(HERE/'panel_resolution_requests.json',pending)


def build(workspace=WORKSPACE):
    workspace = Path(workspace)
    catalog = workspace/'bindingdb_campaigns/environments'
    panel = workspace/'medchem-rl-aditya/rl_rtg_sweep_20261204/panel'
    if not catalog.exists():
        raise FileNotFoundError('Use --workspace to point to the assay workspace')
    overrides = read(HERE/'overrides.json')
    groups = defaultdict(list)
    for path in sorted(catalog.glob('*.json')):
        groups[path.stem.split('__')[0]].append(path)
    con = sqlite3.connect('file:'+str(workspace/'bindingdb_campaigns/data/curated.sqlite')+'?mode=ro', uri=True)
    dbmeta = {pool: json.loads(value) for pool, value in con.execute('select id, metadata from pools')}
    con.close()
    sequences, assignments, environments = {}, {}, []
    errors = []

    def assign(pool, metadata):
        metadata = dict(metadata)
        key = pool+':'+hashlib.sha256(canonical(metadata).encode()).hexdigest()[:16]
        if key in assignments:
            return key
        chains, issues = classify(metadata)
        candidates = []
        for chain in chains:
            sid = sequence_id(chain['sequence'])
            sequences[sid] = dict(sequence=chain['sequence'], length=len(chain['sequence']), sha256=sid.split(':')[1])
            candidates.append(dict(chain_index=chain['chain_index'], sequence_id=sid, source='Recorded target chain in source-pool metadata'))
        value = dict(source_pool_id=pool, target=metadata.get('target'), organism=metadata.get('organism'),
                     status='needs_resolution' if issues else 'recorded_chain_unverified_construct',
                     candidates=candidates, selected_sequence_ids=[], issues=issues,
                     source_metadata=metadata, source_metadata_sha256=hashlib.sha256(canonical(metadata).encode()).hexdigest())
        override = overrides.get(pool)
        if override:
            for extra in override.get('additional_candidates', []):
                sid=sequence_id(extra['sequence'])
                sequences[sid]=dict(sequence=extra['sequence'],length=len(extra['sequence']),sha256=sid.split(':')[1])
                if not any(c['sequence_id']==sid for c in candidates):
                    candidates.append(dict(chain_index=None,sequence_id=sid,source=extra['source'],accession=extra['accession']))
            selected = []
            for sequence in override['selected_sequences']:
                sid=sequence_id(sequence)
                sequences[sid]=dict(sequence=sequence,length=len(sequence),sha256=sid.split(':')[1])
                selected.append(sid)
            value.update(status=override['status'],selected_sequence_ids=selected,
                         issues=override.get('issues',[]), resolved_recorded_issues=issues, resolution=override['resolution'],
                         public_scope=override['public_scope'])
            if override['status']=='resolved_scenario_only':
                scenario=override.get('assay_scenario')
                if override.get('context_mode')!='scenario_only' or selected or not isinstance(scenario,str) or not scenario.strip():
                    raise ValueError('Scenario-only override requires explicit mode, nonempty scenario, and no selected sequences')
                value.update(context_mode='scenario_only',assay_scenario=scenario)
            elif override.get('context_mode','protein_sequences')!='protein_sequences':
                raise ValueError('Scenario-only mode requires explicit resolved_scenario_only status')
            for field in ('target', 'organism'):
                if field in override:
                    value[field]=override[field]
        assignments[key]=value
        return key

    for pool, paths in groups.items():
        try:
            meta = prefix_metadata(paths[0])
            source = dict(meta['source_metadata'])
            if meta['target']:
                source['target']=meta['target']
            if meta['organism']:
                source['organism']=meta['organism']
            if meta['source_pool_id'] != pool:
                raise ValueError('Catalog pool identifier disagrees with embedded metadata')
        except (ValueError, TypeError, KeyError) as exc:
            source=dbmeta.get(pool,dict(target=None,target_sequences=[]))
            errors.append(dict(pool=pool,reason=str(exc),fallback='curated-pool metadata, unpinned catalog binding'))
        assignment=assign(pool,source)
        for path in paths:
            environments.append(dict(environment_id=path.stem,input_sha256=None,assignment_id=assignment,
                                     input_path=str(path.relative_to(workspace)),scope='catalog_unpinned',
                                     binding='Source-pool metadata; resolve requires an individually pinned input version.'))
    rows=read(panel/'manifest.json')['environments']
    for row in rows:
        path=panel/row['file']
        if sha(path)!=row['sha256']:
            raise ValueError('Frozen panel input changed: '+row['environment_id'])
        pool=row['environment_id'].split('__')[0]
        source=dbmeta.get(pool)
        if source is None:
            matches=[v for v in assignments.values() if v['source_pool_id']==pool]
            source=matches[0]['source_metadata'] if len(matches)==1 else dict(target=row['target'],target_sequences=[])
        source=dict(source)
        if source.get('target') and source['target']!=row['target']:
            source['bindingdb_reported_target_sequences']=source.get('target_sequences',[])
        source['target']=row['target']
        assignment=assign(pool,source)
        environments.append(dict(environment_id=row['environment_id'],input_sha256=row['sha256'],assignment_id=assignment,
                                 input_path=str(path.relative_to(workspace)),scope='frozen_benchmark_panel',
                                 binding='Exact frozen file hash; target-chain candidates linked through source-pool metadata.'))
    counts=Counter(e['assignment_id'] for e in environments)
    in_panel={e['assignment_id'] for e in environments if e['scope']=='frozen_benchmark_panel'}
    for key,value in assignments.items():value.update(environment_count=counts[key],in_current_benchmark_panel=key in in_panel)
    queue=[dict(assignment_id=key,source_pool_id=value['source_pool_id'],target=value['target'],status=value['status'],
                issues=value['issues'],candidate_lengths=[sequences[c['sequence_id']]['length'] for c in value['candidates']],
                environment_count=value['environment_count'],in_current_benchmark_panel=value['in_current_benchmark_panel'])
           for key,value in assignments.items() if value['status'] not in {'excluded_by_user','resolved_scenario_only'} and (value['issues'] or not value['selected_sequence_ids'])]
    queue.sort(key=lambda v:(not v['in_current_benchmark_panel'],v['status']!='needs_resolution',v['target'] or '',v['assignment_id']))
    write(HERE/'sequences.json',sequences)
    write(HERE/'assignments.json',assignments)
    with (HERE/'environments.jsonl').open('w') as handle:
        for e in environments:handle.write(canonical(e)+'\n')
    write(HERE/'review_queue.json',queue)
    summary=dict(schema_version=1,catalog_environments=sum(len(v) for v in groups.values()),
                 frozen_panel_environments=len(rows),unique_environment_ids=len({e['environment_id'] for e in environments}),
                 excluded_frozen_panel_environments=sum(assignments[e['assignment_id']]['status']=='excluded_by_user' for e in environments if e['scope']=='frozen_benchmark_panel'),
                 scenario_only_frozen_panel_environments=sum(assignments[e['assignment_id']]['status']=='resolved_scenario_only' for e in environments if e['scope']=='frozen_benchmark_panel'),
                 sequence_records=len(sequences),source_assignments=len(assignments),
                 assignment_status_counts=dict(Counter(v['status'] for v in assignments.values())),
                 current_panel_assignment_status_counts=dict(Counter(assignments[e['assignment_id']]['status'] for e in environments if e['scope']=='frozen_benchmark_panel')),
                 review_issue_counts=dict(Counter(issue for v in queue for issue in v['issues'])),
                 caveat='Catalog bindings are unpinned; only exact-hash reviewed environment versions can be exported for new prompts. Recorded chains are not assumed to be assayed constructs.',
                 metadata_read_errors=errors)
    write(HERE/'summary.json',summary)
    with (HERE/'sequences.fasta').open('w') as handle:
        for sid,value in sorted(sequences.items()):
            if re.fullmatch('[ACDEFGHIKLMNPQRSTVWYUO]+',value['sequence']):
                handle.write('>'+sid+' length='+str(value['length'])+'\n')
                for i in range(0,value['length'],80):handle.write(value['sequence'][i:i+80]+'\n')
    write_review(assignments,queue,environments,len(rows))
    artifacts=['registry.py','overrides.json','environments.jsonl','assignments.json','sequences.json',
               'sequences.fasta','summary.json','review_queue.json','panel_resolution_requests.json','REVIEW.txt']
    write(HERE/'checksums.json',{name:sha(HERE/name) for name in artifacts})
    print(json.dumps(summary,indent=2))


def resolve(environment_id, input_sha256):
    matches=[]
    with (HERE/'environments.jsonl').open() as handle:
        for line in handle:
            entry=json.loads(line)
            if entry['environment_id']==environment_id and entry['input_sha256']==input_sha256:
                matches.append(entry)
    if len(matches)!=1 or not input_sha256:
        raise ValueError('Expected one exact-hash environment version; catalog-only or changed inputs are refused')
    entry=matches[0]
    assignment=read(HERE/'assignments.json')[entry['assignment_id']]
    if assignment['status']=='excluded_by_user':
        raise ValueError('Environment excluded from future sequence-enabled runs: '+assignment['resolution']['decision'])
    mode=assignment.get('context_mode','protein_sequences')
    if assignment['status']=='resolved_scenario_only':
        scenario=assignment.get('assay_scenario')
        if mode!='scenario_only' or assignment['selected_sequence_ids'] or not isinstance(scenario,str) or not scenario.strip():
            raise ValueError('Invalid scenario-only mapping')
    elif mode!='protein_sequences' or assignment['status'] not in ACCEPTED or not assignment['selected_sequence_ids']:
        raise ValueError('Sequence mapping needs review: '+assignment['status']+'; '+', '.join(assignment['issues']))
    sequences=read(HERE/'sequences.json')
    chains=[]
    for sid in assignment['selected_sequence_ids']:
        sequence=sequences[sid]['sequence']
        if sequence_id(sequence)!=sid:raise ValueError('Sequence checksum mismatch')
        chains.append(dict(sequence_id=sid,amino_acid_sequence=sequence,length=len(sequence)))
    receipt=dict(environment=entry,target=assignment['target'],organism=assignment['organism'],context_mode=mode,
                status=assignment['status'],chains=chains,public_scope=assignment['public_scope'],
                issues=assignment['issues'],resolution=assignment['resolution'],
                registry_hashes={name:sha(HERE/name) for name in ['overrides.json','assignments.json','sequences.json','environments.jsonl']})
    if mode=='scenario_only':receipt['assay_scenario']=assignment['assay_scenario']
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('build');p.add_argument('--workspace',type=Path,default=WORKSPACE)
    p=sub.add_parser('resolve');p.add_argument('environment_id');p.add_argument('--sha256',required=True)
    args=parser.parse_args()
    if args.command=='build':build(args.workspace)
    else:print(json.dumps(resolve(args.environment_id,args.sha256),indent=2))


if __name__=='__main__':main()
