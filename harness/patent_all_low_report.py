"""Publish local full-panel audit artifacts from verified extraction receipts."""
import csv,json,hashlib,shutil
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent/'patent-all-low-20261113'

def save(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n')
def run():
    s=json.loads((ROOT/'summary.json').read_text());rs=s['results'];assert s['completed']+s['interrupted']==100
    manifest=json.loads((ROOT/'manifest.private.json').read_text());assert sum(r['environment_compounds'] for r in rs)==30341
    costs=[]
    for r in rs:
        u=r['token_usage'] or {}
        costs.append(dict(patent=r['patent'],environment_id=r['environment_id'],model='gpt-6-astra',reasoning='low',speed='Standard',run_status=r['run_status'],input_tokens=u.get('inputTokens'),cached_input_tokens=u.get('cachedInputTokens'),uncached_input_tokens=(u['inputTokens']-u['cachedInputTokens']) if u else None,output_tokens=u.get('outputTokens'),reasoning_tokens_included_in_output=u.get('reasoningOutputTokens'),total_tokens=u.get('totalTokens'),estimated_usd=r['estimated_standard_usd']))
    with (ROOT/'costs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(costs[0]));w.writeheader();w.writerows(costs)
    with (ROOT/'extracted-activities.csv').open('w') as f:
        writer=None
        for line in (ROOT/'extracted-measurements.jsonl').open():
            r=json.loads(line)
            if writer is None:writer=csv.DictWriter(f,fieldnames=list(r));writer.writeheader()
            writer.writerow(r)
    reports=[]
    for r in rs:
        ip=ROOT/'runs/low'/r['patent']/'interpretation.json'
        reports.append(dict(patent=r['patent'],environment_id=r['environment_id'],requested_target=r['target'],requested_endpoint=r['endpoint'],**(json.loads(ip.read_text()) if ip.exists() else dict(status='interrupted',report='Inspect preserved events and partial extraction.'))))
    save(ROOT/'source-interpretations.json',reports)
    with (ROOT/'source-interpretations.txt').open('w') as f:
        for r in reports:f.write(r['patent']+' | '+r['requested_target']+' | '+r['requested_endpoint']+'\n'+r['report']+'\n\n')
    exact=s['status_counts'].get('exact_values_and_aggregate',0);full=sum(r['exact_compounds']==r['environment_compounds'] for r in rs)
    assay_exact=sum(r['requested_assay_exact_compounds'] for r in rs);other=sum(r['nonrequested_target_exact_compounds'] for r in rs)
    num=sum(r['extracted_numeric_rows'] for r in rs);source= json.loads((ROOT/'source-integrity.json').read_text())
    u=s['token_usage'];cost=s['estimated_standard_usd']
    short=dict(completed=s['completed'],interrupted=s['interrupted'],environment_compounds=30341,extracted_numeric_measurements=num,strict_exact_compounds=exact,strict_exact_percent=100*exact/30341,entire_environments_exact=full,requested_assay_exact_diagnostic_compounds=assay_exact,nonrequested_target_exact_diagnostic_compounds=other,status_counts=s['status_counts'],token_usage=u,estimated_standard_usd=cost,source_integrity_patents=source['patents'])
    supplements=[json.loads(f.read_text()) for f in sorted((ROOT/'supplements').glob('*/summary.json'))]
    short['deterministic_supplements']=dict(patents=len(supplements),numeric_occurrences=sum(r['numeric_occurrences'] for r in supplements),new_model_calls=sum(r['new_model_calls'] for r in supplements),details=supplements)
    save(ROOT/'completion-summary.json',short)
    text=['Astra Low: all 100 frozen patent environments','2026-11-13','','RESULTS',
        f"Completed agent sessions: {s['completed']}/100; infrastructure interruptions: {s['interrupted']}.",
        f'Environment compounds: 30,341. Extracted numeric source measurements (all reported targets/endpoints): {num:,}.',
        f'Strict exact source value-set and aggregate preservation for model-assigned requested target: {exact:,}/30,341 ({100*exact/30341:.2f}%). Entire environments exact under this comparison: {full}/100.',
        f'At least one individual assay assigned to requested target has an exact value-set match: {assay_exact:,} compounds. This is a diagnostic, not an independently adjudicated choice of assay.',
        f'At least one related/uncertain target-assay has an exact value-set match: {other:,} compounds. This overlaps other categories and is not included in the primary match count.',
        '', 'Comparison categories:',*[f'{k}: {v:,}' for k,v in sorted(s['status_counts'].items())],
        '', 'INTERPRETATION',
        'These are agreement counts, not an independently established model accuracy score. Numeric values can differ because of database issues, extraction/interpretation errors, rounding, aggregation, or multiple legitimate source assays. The model may recover correct source values even when metadata, units, or label mapping remain unresolved.',
        'Strict comparison uses all extracted measurements assigned to the requested target and endpoint for each database patent alias. Distinct concentration/relation pairs must match exactly. Aggregate pActivity uses the median of distinct exact logarithmic activities (censored rows retain their bounds and do not enter the point estimate); tolerance 1e-12 only for logarithmic arithmetic. Censored exact bounds retain no invented point pActivity; matching null aggregates are preserved.',
        'Separate per-assay numerical agreement is diagnostic only; the evaluator never selects the requested target by matching database values. Source interpretation is retained for every patent. No values or metadata in the original environments were overwritten.',
        '', 'COST AND USAGE',
        f"Total SDK usage: {u['totalTokens']:,} tokens = {u['inputTokens']:,} input + {u['outputTokens']:,} output.",
        f"Cached input: {u['cachedInputTokens']:,}; uncached input: {u['inputTokens']-u['cachedInputTokens']:,}. Reasoning tokens {u['reasoningOutputTokens']:,} are already included in output.",
        f'Standard API-equivalent model-call cost: ${cost:.6f}. Formula: uncached input $10/M + cached input $1/M + output $50/M. Cache-write tokens zero. https://developers.openai.com/api/docs/pricing',
        'Existing ChatGPT authentication was used. This is an estimate from observed receipts, not a verified invoice or subscription charge. It excludes this desktop chat setup and analysis. Failed/interrupted usage is included when receipts exist. Offline mock audits made no paid inference requests.',
        '', 'PROTOCOL AND VERIFICATION',
        'One new independent persistent official Python SDK session per patent, Astra Low and Standard speed, six concurrently. All 100 source patents cached before inference. The original frozen panel and its source hashes were preserved.',
        'Benchmark calls launched through harness/isolated_codex.py --exclude-instructions with a stable private state directory. Offline wire audit verified the requested model, low effort, default service tier, source-tool allowlist, and absence of global/project AGENTS and private database answers.',
        'All 100 original HTML files were independently reparsed and their table-cell matrices compared with the model tools. Every extracted row was checked against its original label and value cell and parser configuration. This confirms transcription integrity, not completeness of every chosen assay or correctness of all target assignments.',
        'Paginated table inventory/search, explicit requested/related/uncertain target labels, exact unit preservation, logarithmic units, and explicit annotation parsers were added for the full panel. Nonnumeric categories and missing entries remain preserved; no exact numbers invented from potency bins. Prose-only results may appear in interpretations without a structured table extraction.',
        'Frozen runtime limits: 120 tool calls and 1800 seconds per session, no context compaction. Infrastructure endings remain distinct from scientific disagreements.',
        '', 'DETERMINISTIC PARSING SUPPLEMENTS',
        f"{len(supplements)} original runs explicitly reported structured-extraction tool limitations on paired cells or alternating rows. Separate parsers implemented their source interpretations and recovered {sum(r['numeric_occurrences'] for r in supplements):,} additional numeric source occurrences with zero new model calls. Original benchmark outcomes and primary agreement counts are unchanged.",
        'Supplement files under supplements/<patent>/ contain raw fragments, original row/column provenance, missing/ambiguous cells, parser source hashes and separate comparisons. TAAR1 species are selected for comparison using the frozen environment organism; NAMPT probe conditions are compared independently.',
        'The TAAR1 supplement corrects an arithmetic error in one model prose count: 305 mouse and 320 rat numeric occurrences, rather than 306/319. One source decimal-comma value remains unresolved; printed unusual values were not silently corrected.',
        'The original model requests provided target name and endpoint but omitted organism and assay metadata; this limits adjudication of exact species/assay choices from these runs. This omission is preserved and disclosed, not retroactively changed.',
        '', 'LIMITATIONS',*s['limitations'],
        '', 'FILES',
        'patent-results.csv: one row per patent with agreement counts, target labels and costs.',
        'node-comparisons.csv / .jsonl: all 30,341 environment compounds, source cells, aliases, statuses, and diagnostic assay matches.',
        'extracted-activities.csv / extracted-measurements.jsonl: every extracted numeric source measurement, with target/assay, original text, units, table/row/column provenance.',
        'source-interpretations.txt / .json: full model source interpretation for each patent, including bins, conflicts and limitations.',
        'supplements/<patent>/measurements.csv: additional deterministic paired-cell extraction, kept separate from original model-tool output.',
        'costs.csv: per-patent input/cache/output usage and Standard-equivalent cost.',
        'runs/low/<patent>/: raw SDK events, rollout, tool calls, extractions (including skipped cells), interpretation, token receipt and evaluator output.',
        'manifest.private.json, offline-audit/, source-integrity/, runner.py, evaluate.py, report.py: frozen experiment provenance and verification evidence.']
    (ROOT/'REPORT.txt').write_text('\n'.join(text)+'\n')
    for src,dst in [('patent_all_low_evaluate.py','evaluate.py'),('patent_all_low_report.py','report.py'),('patent_all_low_controls.py','controls.py')]:shutil.copy2(Path(__file__).parent/src,ROOT/dst)
    save(ROOT/'completion-receipt.json',dict(files={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['summary.json','completion-summary.json','patent-results.csv','node-comparisons.jsonl','extracted-measurements.jsonl','costs.csv','source-interpretations.json','evaluate.py','report.py','controls.py']},completed=s['completed'],interrupted=s['interrupted']))
    print(json.dumps(short,indent=2))

if __name__=='__main__':run()
