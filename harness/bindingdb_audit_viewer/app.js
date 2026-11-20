const $ = s => document.querySelector(s);
const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const params = x => new URLSearchParams(x).toString();
const safeURL = x => { try { const u = new URL(x); return ['https:','http:'].includes(u.protocol) ? u.href : '#'; } catch { return '#'; } };
const state = { index:[], environment:null, rows:[], total:0, offset:0, record:null, detail:null, mapping:0, listVersion:0, detailVersion:0 };
const flagNames = {structure_changed:'Structure changed',value_changed:'Source value changed',target_changed:'Target label changed',outside_graph:'Outside graph',not_curated:'Not in curated snapshot',multiple_aliases:'Multiple aliases'};
async function api(path, data={}) { const r = await fetch(path+'?'+params(data)); const x = await r.json(); if(!r.ok) throw new Error(x.error || r.statusText); return x; }
function error(e) { $('#error').textContent = e.message || String(e); $('#error').hidden = false; }
function clearError() { $('#error').hidden = true; }
function key() { return 'bindingdb-audit-review-v1:'+state.environment.patent+':'+state.record+':'+state.environment.id; }
function review() { try{return JSON.parse(localStorage.getItem(key()) || '{}');}catch{return {};} }
function saveReview(status) { const d=review(); d.status=status ?? d.status ?? 'unreviewed';d.note=$('#review-note').value;d.patent=state.environment.patent;d.rsid=state.record;d.environment=state.environment.id;d.updated_at=new Date().toISOString();d.manifest_sha256=state.manifest;localStorage.setItem(key(),JSON.stringify(d));showReviewState(); }
function showReviewState() { const d=review(); document.querySelectorAll('[data-review]').forEach(b=>b.classList.toggle('active',b.dataset.review===(d.status||'unreviewed')));$('#review-saved').textContent=d.updated_at?'Saved locally':'Stored only in this browser'; }
function download(name, data) {const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function facts(label, value, extra='') {return `<div class="fact"><span class="fact-label">${esc(label)}</span><div class="fact-value">${value}</div>${extra}</div>`;}
function chips(aliases) {return aliases.length?aliases.map(a=>`<span class="alias">${esc(a.label??a)}</span>`).join(''):'<span class="muted">No patent-qualified alias in the source name</span>';}
function measurements(activities) {return activities.map(a=>`<div class="measurement"><span class="endpoint">${esc(a.endpoint.replace(/\s*\([^)]*\)$/,''))}</span><b>${esc(a.text)}</b><span class="unit">${esc(a.unit)}</span></div>`).join('')||'<span class="muted">No numerical endpoint in this row</span>';}
function recordActivities(r) {return r.value == null ? [] : [{endpoint:r.endpoint||'',text:(r.relation==='='?'':r.relation||'')+r.value,unit:r.unit||''}];}
function structureURL(side) {return '/api/structure?'+params({patent:state.environment.patent,record:state.record,environment:state.environment.id,side,mapping:state.mapping});}
function structure(side, available) {return `<div class="structure">${available?`<a href="${structureURL(side)}" target="_blank" rel="noopener" title="Open larger structure"><img src="${structureURL(side)}" alt="${side==='raw'?'BindingDB original':'Our associated'} molecular structure"></a>`:'<div class="no-structure">No associated extracted molecule<br><small>This row is not represented in the selected graph or curated snapshot.</small></div>'}</div><div class="structure-caption">${side==='raw'?'Drawn directly from the original BindingDB SMILES':'Drawn from the associated stored SMILES'} · click to enlarge</div>`;}
function check(label, value) {return `<span class="check ${value===true?'good':value===false?'warn':''}">${value===true?'✓ ':value===false?'△ ':''}${esc(label)}</span>`;}

async function loadList(preferred=null, autoSelect=true) {
  const version=++state.listVersion;
  ++state.detailVersion;
  clearError();$('#record-list').innerHTML='<div class="loading">Reading source and extraction records…</div>';
  $('#page-prev').disabled=true;$('#page-next').disabled=true;
  if(autoSelect){state.record=null;state.detail=null;$('#detail').innerHTML='<div class="loading">Loading comparison…</div>';}
  const env=state.environment;
  try {
    const data=await api('/api/records',{patent:env.patent,environment:env.id,q:$('#search').value,flag:$('#filter').value,offset:state.offset});
    if(version!==state.listVersion)return;
    state.rows=data.rows;state.total=data.total;state.counts=data.counts;
    $('#list-count').textContent=data.total.toLocaleString()+' records';$('#list-scope').textContent=data.patent_total.toLocaleString()+' in patent';
    $('#page-info').textContent=data.total?`${state.offset+1}–${Math.min(state.offset+60,data.total)} of ${data.total}`:'No matches';
    $('#page-prev').disabled=state.offset===0;$('#page-next').disabled=state.offset+60>=data.total;
    renderList();
    if(autoSelect && (preferred || data.rows.length)) await loadDetail(preferred || data.rows[0].rsid);
    else if(autoSelect) {state.record=null;state.detail=null;$('#detail').innerHTML='<div class="empty-state"><h2>No matching records</h2><p>Try another alias, identifier, or filter.</p></div>';$('#patent-pane').hidden=true;}
  }catch(e){if(version===state.listVersion)error(e);}
}
function renderList() {
  $('#record-list').innerHTML=state.rows.length?state.rows.map(r=>{
    const title=r.patent_aliases[0]?.label || r.compound;
    const tags=[...(r.mapped?[`<span class="tiny-tag good">In benchmark</span>`]:[]),...r.flags.filter(f=>['structure_changed','value_changed','target_changed','outside_graph'].includes(f)).map(f=>`<span class="tiny-tag ${f==='outside_graph'?'':'warn'}">${flagNames[f]}</span>`)];
    return `<button class="record ${r.rsid===state.record?'selected':''}" role="listitem" data-record="${esc(r.rsid)}" aria-current="${r.rsid===state.record}"><div class="record-top"><span class="record-alias">${esc(title)}</span><span class="record-id">#${esc(r.rsid)}</span></div><div class="record-value">${esc(r.activities.map(a=>a.endpoint.replace(/\s*\([^)]*\)$/,'')+' '+a.text+' '+a.unit).join(' · '))}</div><div class="record-target">${esc(r.compound)} · ${esc(r.target)}</div><div class="record-status">${tags.join('')}</div></button>`;
  }).join(''):'<div class="loading">No matches</div>';
  document.querySelectorAll('[data-record]').forEach(b=>b.addEventListener('click',()=>loadDetail(b.dataset.record)));
}
async function loadDetail(rsid) {
  const version=++state.detailVersion;state.record=rsid;state.mapping=0;renderList();
  $('#detail').innerHTML='<div class="loading">Loading comparison…</div>';
  try {
    const d=await api('/api/record',{patent:state.environment.patent,environment:state.environment.id,record:rsid});
    if(version!==state.detailVersion)return;
    state.detail=d;
    history.replaceState(null,'','?'+params({patent:state.environment.patent,environment:state.environment.id,record:rsid}));
    renderDetail();
    if(!$('#patent-pane').hidden) showPatent(false);
  }catch(e){if(version===state.detailVersion){error(e);$('#detail').innerHTML='<div class="empty-state"><h2>Record unavailable</h2><p>Select another record.</p></div>';}}
}
function renderDetail() {
  const d=state.detail, raw=d.raw, mapping=d.mappings[state.mapping], curated=d.curated[state.mapping]||d.curated[0], rec=mapping?.record||curated?.record;
  const aliases=raw.patent_aliases, title=aliases[0]?.label||raw.compound;
  const target=mapping?.target||curated?.target;
  const savedAliases=mapping?.stored_aliases||Object.fromEntries(['source_patent_alias','source_alias','source_aliases'].filter(k=>rec?.[k]).map(k=>[k,rec[k]]));
  const aliasValues=Object.values(savedAliases).flat();
  const ourSMILES=mapping?.smiles||rec?.smiles;
  const checks=mapping?[check(mapping.structure_equal==null?'Structure comparison unavailable':mapping.structure_equal?'Structure matches':'Structure differs',mapping.structure_equal),check(mapping.value_equal==null?'Value comparison unavailable':mapping.value_equal?'Source value retained':'Source value differs',mapping.value_equal),check(raw.target===target?'Target label retained':'Target label changed',raw.target===target),check('Joined by exact source row',true)]:[check(curated?'Curated record · outside selected graph':'No association in this snapshot',null)];
  const nodeMeasure=mapping?.measurement;
  let aggregate='';
  if(nodeMeasure) {
    aggregate=facts('Graph measurement / aggregation',mapping.display_activities?.length?measurements(mapping.display_activities):'<span class="muted">Inspect stored graph measurement below</span>', `<p class="note">${esc(nodeMeasure.aggregation||'')} · ${nodeMeasure.source_records?.length||0} source record(s). This may differ from the selected row after aggregation.</p>`);
  }
  const navIndex=state.rows.findIndex(r=>r.rsid===state.record);
  $('#detail').innerHTML=`
  <div class="detail-heading"><div><div class="eyebrow">${esc(raw.patent)} · source record ${esc(raw.rsid)}</div><h2>${esc(title)}</h2><p>${esc(raw.compound)} · ${esc(raw.target)}</p></div><div class="actions"><div class="nav-buttons"><button id="record-prev" ${navIndex<=0?'disabled':''} aria-label="Previous record">←</button><button id="record-next" ${navIndex<0||navIndex>=state.rows.length-1?'disabled':''} aria-label="Next record">→</button></div><a href="${esc(safeURL(raw.links.compound))}" target="_blank" rel="noopener noreferrer">BindingDB ↗</a><button id="show-patent">Read patent</button><a href="${esc(raw.links.patent)}" target="_blank" rel="noopener noreferrer">Original patent ↗</a></div></div>
  <div class="check-strip">${checks.join('')}${aliases.length>1?check(aliases.length+' patent aliases',null):''}</div>
  ${mapping?.overlay?.status==='target_mismatch'?`<div class="warning-note"><strong>Recorded target was corrected in the benchmark.</strong> ${esc(mapping.overlay.recorded_target)} → ${esc(mapping.overlay.adjudicated_target)}. ${esc(mapping.overlay.public_context||'')}</div>`:''}
  <div class="compare">
  <section class="card"><div class="card-head"><div><span class="side-label">Source</span><h3>BindingDB original</h3></div><span>October 2026 TSV</span></div>${structure('raw',true)}<div class="card-body">
  ${facts('BindingDB compound',`<span class="mono">${esc(raw.compound)}</span>`)}
  ${facts('Original patent aliases',chips(aliases))}
  ${facts('Value and unit',measurements(raw.activities))}
  ${facts('Recorded target',esc(raw.target),`<p class="note">${esc(raw.organism)}</p>`)}
  ${facts('Original SMILES',`<textarea class="smiles" readonly aria-label="BindingDB original SMILES">${esc(raw.smiles)}</textarea>`)}
  <details><summary>All source aliases (${raw.aliases.length})</summary><pre>${esc(raw.aliases.join('\n'))}</pre></details>
  <details><summary>Original TSV fields</summary><pre>${esc(JSON.stringify(raw.raw_fields,null,2))}</pre></details>
  </div></section>
  <section class="card"><div class="card-head"><div><span class="side-label">Extraction</span><h3>${mapping?'Associated benchmark molecule':curated?'Associated curated molecule':'No associated molecule'}</h3></div><span>${mapping?'Frozen graph':curated?'Source pool':'Unmapped'}</span></div>${structure('ours',!!ourSMILES)}<div class="card-body">
  ${d.mappings.length>1?`<label class="fact-label">Stored mappings (${d.mappings.length})</label><select id="mapping" class="mapping-selector" aria-label="Associated mapping">${d.mappings.map((m,i)=>`<option value="${i}" ${i===state.mapping?'selected':''}>${esc(m.node_id+' · '+m.record.id)}</option>`).join('')}</select>`:''}
  ${facts('Associated compound',rec?`<span class="mono">${esc(rec.source_compound_id)}</span>${mapping?`<p class="mono">${esc(mapping.node_id)}</p>`:`<p class="note">No selected benchmark node for this exact source row. This does not mean the source record is wrong.</p>`}`:'<span class="muted">No record-level association found</span>')}
  ${facts('Stored extracted patent alias',aliasValues.length?chips(aliasValues):'<div class="empty-alias">No numbered patent alias stored in this pipeline record.</div>',`<div class="parsed-alias"><span class="fact-label">Parsed from BindingDB name · viewer-derived</span>${chips(aliases)}<p class="note">${esc(d.alias_note)}</p></div>`)}
  ${facts('Extracted source value',rec?measurements(recordActivities(rec)):'<span class="muted">Not available</span>', rec?.source_adjudication_action?`<p class="note">Source correction: ${esc(rec.source_adjudication_action)}</p>`:'')}
  ${facts('Our target',esc(target||'Not available'),mapping&&mapping.source_target!==target?`<p class="note">Stored graph label: ${esc(mapping.source_target)}</p>`:'')}
  ${aggregate}
  ${facts('Associated SMILES',ourSMILES?`<textarea class="smiles" readonly aria-label="Our associated SMILES">${esc(ourSMILES)}</textarea>`:'<span class="muted">Not available</span>')}
  <details><summary>Stored source record</summary><pre>${esc(JSON.stringify(rec||{},null,2))}</pre></details>
  ${mapping?`<details><summary>All measurements merged into this graph node</summary><pre>${esc(JSON.stringify(mapping.measurement,null,2))}</pre></details>`:''}
  </div></section></div>
  <p class="comparison-note">Structure comparison preserves stereochemistry, charge and isotopes. A match compares stored structures; it does not certify the original patent drawing.</p>
  <section class="section"><div class="section-heading"><h3>Assay context</h3><span class="mono">${esc(curated?.assay_key||'')}</span></div><p><strong>${esc(mapping?.assay||curated?.assay||'No linked assay')}</strong></p><details><summary>Read the assay description</summary><p>${esc(mapping?.assay_description||curated?.assay_description||'Not available')}</p></details></section>
  <section class="section"><div class="section-heading"><h3>Your review</h3><span id="review-saved" class="review-saved"></span></div><div class="review-actions"><button data-review="unreviewed">Unreviewed</button><button data-review="looks_right">Looks right</button><button data-review="needs_review">Needs review</button><button id="export-record" class="quiet">Download record JSON</button></div><textarea id="review-note" placeholder="Note a mismatch, an alias ambiguity, or a patent-table reference…" aria-label="Review note"></textarea></section>
  <section class="section"><div class="section-heading"><h3>Provenance</h3><span class="tiny-tag good">${mapping?'Environment hash verified':'Read-only snapshot'}</span></div><p>Original archive row <strong>${raw.source_row.toLocaleString()}</strong> · Reactant set <strong>${esc(raw.rsid)}</strong></p><details><summary>Paths, hashes and exact join evidence</summary><pre>${esc(JSON.stringify({join:'BindingDB Reactant_set_id → bindingdb_reactant_set_id in saved source records; no alias or nearest-structure join',...d.provenance,environment:mapping?{id:mapping.environment,node:mapping.node_id,path:mapping.path,sha256:mapping.sha256,source_record_id:mapping.record.id}:null},null,2))}</pre></details><details><summary>Curated source associations (${d.curated.length})</summary><pre>${esc(JSON.stringify(d.curated,null,2))}</pre></details></section>`;
  $('#record-prev').onclick=()=>loadDetail(state.rows[navIndex-1].rsid);
  $('#record-next').onclick=()=>loadDetail(state.rows[navIndex+1].rsid);
  $('#show-patent').onclick=()=>showPatent(true);
  if($('#mapping'))$('#mapping').onchange=e=>{state.mapping=Number(e.target.value);renderDetail();};
  document.querySelectorAll('[data-review]').forEach(b=>b.onclick=()=>saveReview(b.dataset.review));
  $('#review-note').value=review().note||'';$('#review-note').oninput=()=>saveReview();showReviewState();
  $('#export-record').onclick=()=>download(raw.patent+'-'+raw.compound+'-record-'+raw.rsid+'.json',{...d,review:review()});
  document.querySelectorAll('.structure img').forEach(img=>img.addEventListener('error',()=>{img.alt='Structure rendering unavailable — inspect the SMILES below';}));
}
function showPatent(scroll) {if(!state.detail)return;const label=state.detail.raw.patent_aliases[0]?.label||'';$('#patent-pane').hidden=false;$('#patent-frame').src='/patent/'+state.environment.patent+'?'+params({q:label});if(scroll)$('#patent-pane').scrollIntoView({behavior:'smooth',block:'start'});}
$('#close-patent').onclick=()=>{$('#patent-pane').hidden=true;$('#patent-frame').src='about:blank';};
$('#environment').onchange=()=>{state.environment=state.index.find(e=>e.id===$('#environment').value);state.offset=0;state.record=null;$('#search').value='';$('#patent-pane').hidden=true;loadList();};
let searchTimer;$('#search').oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>{state.offset=0;loadList();},250);};
$('#filter').onchange=()=>{state.offset=0;loadList();};
$('#page-prev').onclick=()=>{state.offset=Math.max(0,state.offset-60);loadList();};$('#page-next').onclick=()=>{state.offset+=60;loadList();};
$('#export-reviews').onclick=()=>{const reviews=[];for(let i=0;i<localStorage.length;i++){const k=localStorage.key(i);if(k.startsWith('bindingdb-audit-review-v1:'))try{reviews.push(JSON.parse(localStorage.getItem(k)));}catch{}}download('bindingdb-audit-reviews.json',{exported_at:new Date().toISOString(),reviews});};
document.addEventListener('keydown',e=>{if(['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)||e.metaKey||e.ctrlKey||e.altKey)return;const i=state.rows.findIndex(r=>r.rsid===state.record);if(e.key==='j'&&i>=0&&i<state.rows.length-1){e.preventDefault();loadDetail(state.rows[i+1].rsid);}if(e.key==='k'&&i>0){e.preventDefault();loadDetail(state.rows[i-1].rsid);}});
(async()=>{try{const d=await api('/api/index');state.index=d.environments;state.manifest=d.manifest_sha256;const q=new URLSearchParams(location.search);state.environment=state.index.find(e=>e.id===q.get('environment'))||state.index.find(e=>e.patent===(q.get('patent')||d.default_patent))||state.index[0];$('#environment').innerHTML=state.index.map(e=>`<option value="${esc(e.id)}">${String(e.ordinal).padStart(2,'0')} · ${esc(e.target)} · ${esc(e.patent)}</option>`).join('');$('#environment').value=state.environment.id;$('#snapshot').textContent=state.index.length+' patents · October 2026';await loadList(q.get('record') || (state.environment.patent==='US11319299'?'1166720':null));}catch(e){error(e);}})();
