(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let data, graph, registry, activeRun, index=0, selected=null, reveal=false, timer=null, loadToken=0;
  const runCache=new Map(), evidenceCache=new Map();
  let ioVisible=new URLSearchParams(location.search).get('view')!=='trajectory', wireTab='messages', wireAttempt=0, wireContext='', wireBundle=null, wireTicket=0, wireCopy='';
  let graphView={x:0,y:0,w:1000,h:720}, graphDrag=null, graphMoved=false;
  const fmt = v => Number(v).toLocaleString(undefined,{maximumSignificantDigits:4});
  const title = a => !a?'Initial state':a.action==='choose_mode'?`Choose ${a.mode} mode`:a.action==='branch'?`Branch #${a.branch_compound_id} · ${a.exact_jumps} edit${a.exact_jumps===1?'':'s'}`:a.action==='assay_potency'?`Potency assay · #${a.compound_id}`:a.action==='assay_endpoint'?`Secondary assay · #${a.compound_id}`:'Stop the rollout';
  const short = a => !a?'Supplied potency':a.action==='choose_mode'?`${a.mode==='potency'?'Potency':'Endpoint'} mode`:a.action==='branch'?`Branch #${a.branch_compound_id}, distance ${a.exact_jumps}`:a.action==='assay_potency'?`Measure #${a.compound_id}`:a.action==='assay_endpoint'?`Profile #${a.compound_id} · ${a.endpoint_id}`:'Stop';
  const typeLabel = a => !a?'Start':a.action==='choose_mode'?'Mode':a.action==='branch'?'Branch':a.action==='assay_endpoint'?(a.endpoint_id===data.goal_endpoint_id?'Secondary assay':'Auxiliary assay'):a.action==='assay_potency'?'Potency assay':'End';
  const current = () => data.steps[index];
  const input = () => current().input || current().observation;
  const node = cid => data.nodes.find(n=>n.compound_id===Number(cid));
  function primary(m){if(!m)return 'Not measured';if(m.p_activity!=null)return `pActivity ${fmt(m.p_activity)}`;const v=m.p_activity_lower!=null?m.p_activity_lower:m.p_activity_upper;const op=m.p_activity_lower!=null?(m.p_activity_lower_strict?'>':'≥'):(m.p_activity_upper_strict?'<':'≤');return `pActivity ${op} ${fmt(v)}`;}
  function secondary(records){if(!records?.length)return 'Not measured';return records.map(r=>`${r.raw_value} ${r.reported_unit||r.numeric?.unit||''}`.trim()).join('; ');}
  function numeric(records){const r=records?.find(r=>r.numeric?.relation==='='&&r.numeric.value>0);return r?r.numeric.value:null;}
  function observedPrimary(cid){const o=current().observation.potency_history.find(n=>n.compound_id===Number(cid));return o?.potency;}
  function observedSecondary(cid,key=data.goal_endpoint_id){return current().observation.endpoint_history.find(r=>r.compound_id===Number(cid)&&r.endpoint_id===key)?.measurements;}
  function selectCompound(cid){selected=Number(cid);renderInspector();renderLedger();renderPlot();renderGraph();updateUrl();}
  function setIndex(i){index=Math.max(0,Math.min(data.steps.length-1,Number(i)));const a=current().action;selected=a?.compound_id??a?.branch_compound_id??current().observation.potency_history.at(-1)?.compound_id;render();keepActiveDecisionInView();updateUrl();}
  function sizeTimeline(){const panel=$('timeline').parentElement;const top=Math.max(16,panel.getBoundingClientRect().top);panel.style.setProperty('--timeline-height',`${Math.max(160,window.innerHeight-top-100)}px`);}
  function keepActiveDecisionInView(){const list=$('timeline'),active=list.querySelector('[aria-current="step"]');if(!active)return;const r=active.getBoundingClientRect(),p=list.getBoundingClientRect();if(r.top<p.top)list.scrollTop-=p.top-r.top+6;else if(r.bottom>p.bottom)list.scrollTop+=r.bottom-p.bottom+6;}
  function render(){
    const step=current(),o=step.observation,conf=data.config,a=step.action,done=!!data.result;
    $('run-status').textContent=done?(data.result.status==='complete'?'Complete':'Protocol ended'):'Running';$('run-status').classList.toggle('complete',done);
    $('viewer-title').textContent=data.meta.target==='IRAK4'?'IRAK4, potency and efflux.':'Menin, two assays.';
    document.title=`Multienv · ${data.meta.target} · ${data.meta.percent}% trajectory`;
    $('run-description').textContent=`${conf.compounds} compounds · ${conf.endpoint_recorded_compounds} with the scored secondary assay · separate ${data.meta.percent}% assay caps`;
    $('run-condition').textContent=data.meta.percent===50?'50% condition · automatic first joint recovery or cap exhaustion · fresh start':'10% condition · fixed separate caps · voluntary stopping available';
    $('ledger-primary-title').textContent=data.meta.target+' potency';$('ledger-secondary-title').textContent=data.meta.secondary;
    $('plot-title').textContent='Potency × '+data.meta.secondary.toLowerCase();$('plot').setAttribute('aria-label','Acquired potency and '+data.meta.secondary.toLowerCase()+' measurements');
    $('objective-description').textContent=`Top 10% in ${data.meta.target} potency and top 10% in ${data.goal.name}, with both measurements acquired.`;
    $('objective-direction').textContent=`Better: higher pActivity; ${data.goal.direction} ${data.meta.secondary.toLowerCase()}.`;
    const goalCount=o.endpoint_history.filter(r=>r.endpoint_id===data.goal_endpoint_id).length,auxCount=o.endpoint_history.length-goalCount;
    $('endpoint-breakdown').textContent=`${goalCount} scored secondary${auxCount?' · '+auxCount+' auxiliary':''} · separate cap`;
    $('trajectory-download').href=activeRun.data;
    $('run-summary').textContent=(index===data.steps.length-1||reveal)?`Joint recall: ${fmt(data.initial_metrics.joint_recall_percent)}% to ${fmt(step.evaluation.joint_recall_percent)}% (${signed(step.evaluation.joint_recall_percent-data.initial_metrics.joint_recall_percent)} points). Potency elite recall: ${fmt(data.initial_metrics.potency_elite_recall_percent)}% to ${fmt(step.evaluation.potency_elite_recall_percent)}% (${signed(step.evaluation.potency_elite_recall_percent-data.initial_metrics.potency_elite_recall_percent)} points).`:'Replay the recorded decisions. Assay values appear only after acquisition; evaluator labels are hidden.';
    if(auxCount&&data.meta.percent===50)$('run-summary').textContent+=` ${auxCount} auxiliary assays counted against the secondary cap; they do not establish the efflux objective.`;
    $('potency-used').innerHTML=`${o.potency_assays_used_including_start} <span class="denominator">/ ${o.assay_caps.potency}</span>`;
    $('endpoint-used').innerHTML=`${o.endpoint_assays_used} <span class="denominator">/ ${o.assay_caps.endpoint}</span>`;
    $('potency-meter').style.width=`${100*o.potency_assays_used_including_start/o.assay_caps.potency}%`;
    $('endpoint-meter').style.width=`${100*o.endpoint_assays_used/o.assay_caps.endpoint}%`;
    const scoreVisible=reveal||(done&&index===data.steps.length-1);
    $('joint-score').innerHTML=scoreVisible?`${step.evaluation.recovered_joint_compounds} <span class="denominator">/ ${step.evaluation.certified_joint_compounds}</span>`:'Hidden';
    $('joint-context').textContent=scoreVisible?`${fmt(step.evaluation.joint_recall_percent??0)}% recall of the certified joint set`:'Not disclosed to the rollout model';
    $('step-label').textContent=index===0?'Initial state':`Decision ${index} of ${data.steps.length-1}`;
    $('step-range').max=data.steps.length-1;$('step-range').value=index;
    $('previous').disabled=index===0;$('next').disabled=index===data.steps.length-1;
    $('live-note').textContent=done?'Recorded rollout':'Updating from committed decisions';
    $('decision-count').textContent=data.steps.length-1;
    const timelineScroll=$('timeline').scrollTop;
    $('timeline').innerHTML=data.steps.map((s,i)=>`<button type="button" data-step="${i}" class="${i===index?'active ':''}${s.assay_cost?'assay ':''}${s.action?.action==='assay_endpoint'?'secondary':''}${s.action?.action==='assay_endpoint'&&s.action.endpoint_id!==data.goal_endpoint_id?' auxiliary':''}" ${i===index?'aria-current="step"':''}><span class="number">${i}</span><span><span class="type">${typeLabel(s.action)}</span>${esc(short(s.action))}</span></button>`).join('');
    $('timeline').scrollTop=timelineScroll;
    $('timeline').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>setIndex(b.dataset.step)));
    $('decision-stage').textContent=step.stage?step.stage.replaceAll('_',' ').toUpperCase():'INITIAL STATE';
    $('decision-badge').textContent=step.assay_cost?'One assay charged':a?'No assay charged':'Supplied starting potency';
    $('decision-title').textContent=title(a);
    $('rationale').textContent=a?.rationale||`One ${data.meta.target} potency measurement is supplied before Astra makes its first choice.`;
    $('result-box').hidden=!step.result;
    if(step.result){$('result-value').textContent=step.result.mode==='potency'?primary(step.result.measurement):secondary(step.result.measurements);const ep=data.catalog.find(e=>e.endpoint_id===step.result.endpoint_id);$('result-label').textContent=step.result.mode==='potency'?data.meta.target+' potency revealed':(ep?.name||'Secondary assay result');}
    loadEvidence();
    $('corrections-panel').hidden=!step.corrections?.length;
    $('correction-summary').textContent=`Rejected attempts (${step.corrections?.length||0})`;
    $('corrections').textContent=JSON.stringify(step.corrections||[],null,2);
    $('curator-legend').hidden=!reveal;
    $('footer-status').textContent=done?`Ending: ${data.ending.replaceAll('_',' ')}`:'Live view · three-second refresh';
    renderChoices();renderLedger();renderInspector();renderPlot();renderGraph();renderRaw();sizeTimeline();
  }
  function renderChoices(){
    const p=input(),a=current().action,c=$('choices');c.innerHTML='';
    if(index===0){$('choice-summary').textContent='No choice has been made yet.';return;}
    if(p.stage==='mode'){$('choice-summary').textContent='Modes available before this decision';c.innerHTML=(p.available_modes||[]).map(m=>`<span class="mode-chip">${esc(m)}</span>`).join('');return;}
    if(p.stage==='potency_branch'){$('choice-summary').textContent=`${p.branch_options.length} measured branch compounds available`;c.innerHTML=p.branch_options.map(b=>`<button type="button" data-cid="${b.compound_id}">#${b.compound_id} · ${b.available_exact_jumps.join(', ')} edits</button>`).join('');}
    else if(p.stage==='potency_selection'){$('choice-summary').textContent=`${p.available_choices.length} unmeasured compounds offered · inspect any structure`;c.innerHTML=p.available_choices.map(n=>`<button type="button" data-cid="${n.compound_id}" class="${a?.compound_id===n.compound_id?'selected':''}">#${n.compound_id}</button>`).join('');}
    else{$('choice-summary').textContent='Supported compound–endpoint pairs offered before the assay';c.innerHTML=p.available_choices.flatMap(n=>n.available_endpoints.map(e=>`<button type="button" data-cid="${n.compound_id}" class="${a?.compound_id===n.compound_id&&a?.endpoint_id===e?'selected':''}">#${n.compound_id} · ${esc(e)}</button>`)).join('');}
    c.querySelectorAll('button[data-cid]').forEach(b=>b.addEventListener('click',()=>selectCompound(b.dataset.cid)));
  }
  function renderLedger(){
    $('ledger').innerHTML=current().observation.potency_history.map((row,i)=>{const sec=observedSecondary(row.compound_id),p=row.potency;return `<tr class="${row.compound_id===selected?'selected-row':''}"><td><button type="button" data-cid="${row.compound_id}">#${row.compound_id}</button>${i===0?'<small>Starting compound</small>':''}</td><td>${esc(primary(p))}${p.p_activity!=null?`<small>${fmt(10**(9-p.p_activity))} nM</small>`:''}</td><td>${sec?esc(secondary(sec)):'<span class="muted">Not acquired</span>'}</td><td><span class="pill ${sec?'':'single'}">${sec?'Potency + objective':'Potency only'}</span></td></tr>`;}).join('');
    $('ledger').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>selectCompound(b.dataset.cid)));
  }
  function renderInspector(){
    const n=node(selected);if(!n)return;
    $('compound-tag').textContent=`#${n.compound_id}`;$('compound-image').src=n.image;$('compound-image').alt=`Molecular structure of compound ${n.compound_id}`;
    $('compound-smiles').textContent=n.smiles;
    $('compound-potency').textContent=primary(reveal?n.potency:observedPrimary(selected));
    $('compound-secondary').textContent=secondary(reveal?n.secondary[data.goal_endpoint_id]:observedSecondary(selected));
    $('compound-visibility').textContent=reveal?'Evaluator labels revealed; this information was withheld until purchased.':'Showing only information acquired by this point in the rollout.';
    $('compound-visibility').classList.toggle('revealed',reveal);
    const other=data.catalog.filter(e=>e.endpoint_id!==data.goal_endpoint_id).map(e=>({e,records:reveal?n.secondary[e.endpoint_id]:observedSecondary(selected,e.endpoint_id)})).filter(x=>x.records?.length);
    $('compound-other').innerHTML=other.length?'<h3>Auxiliary measurements</h3>'+other.map(x=>`<p><span>${esc(x.e.name)}</span><strong>${esc(secondary(x.records))}</strong></p>`).join(''):'';
    const branch=input().selected_branch||((current().action?.action==='branch')?current().action:null);
    $('branch-inspector').hidden=!branch;
    if(branch){const b=node(branch.branch_compound_id);$('branch-image').src=b.image;$('branch-label').textContent=`#${b.compound_id} · exact graph distance ${branch.exact_jumps}`;}
  }
  function renderPlot(){
    const pairs=[];
    for(const n of data.nodes){const p=reveal?n.potency:observedPrimary(n.compound_id),r=reveal?n.secondary[data.goal_endpoint_id]:observedSecondary(n.compound_id),v=numeric(r);if(p?.p_activity!=null&&v!=null)pairs.push({id:n.compound_id,x:p.p_activity,y:Math.log10(v),acquired:!!observedSecondary(n.compound_id),joint:reveal&&n.joint});}
    if(!pairs.length){$('plot').innerHTML='<div class="empty"><span>No paired measurements yet</span><small>Potency-only compounds remain in the ledger.</small></div>';return;}
    const W=Math.max(260,$('plot').clientWidth-24),H=300,L=62,R=18,T=18,B=58;
    const xmin=Math.floor(Math.min(...pairs.map(p=>p.x))-.1),xmax=Math.ceil(Math.max(...pairs.map(p=>p.x))+.1);
    const ymin=Math.floor(Math.min(...pairs.map(p=>p.y))-.1),ymax=Math.ceil(Math.max(...pairs.map(p=>p.y))+.1);
    const x=v=>L+(W-L-R)*(v-xmin)/(xmax-xmin),y=v=>H-B-(H-T-B)*(v-ymin)/(ymax-ymin);
    let svg=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" aria-label="Acquired potency and ${esc(data.meta.secondary)}"><g stroke="#e5eaf0" fill="none">`;
    for(let i=0;i<=4;i++){const v=xmin+(xmax-xmin)*i/4;svg+=`<path d="M${x(v)},${T}V${H-B}"/>`;}
    for(let i=ymin;i<=ymax;i++)svg+=`<path d="M${L},${y(i)}H${W-R}"/>`;
    svg+='</g>';
    if(reveal){const pc=data.evaluator.potency_cutoff?.lower,sc=data.evaluator.secondary_cutoff?.lower;if(pc!=null&&sc>0)svg+=`<path d="M${x(pc)},${T}V${H-B}M${L},${y(Math.log10(sc))}H${W-R}" fill="none" stroke="#b07527" stroke-dasharray="5 4"/>`;}
    svg+='<g fill="#647688" font-family="system-ui,sans-serif" font-size="12">';
    for(let i=0;i<=4;i++){const v=xmin+(xmax-xmin)*i/4;svg+=`<text x="${x(v)}" y="${H-B+20}" text-anchor="middle">${v.toFixed(1)}</text>`;}
    for(let i=ymin;i<=ymax;i++)svg+=`<text x="${L-10}" y="${y(i)+4}" text-anchor="end">${fmt(10**i)}</text>`;
    svg+=`<text x="${(L+W-R)/2}" y="${H-8}" text-anchor="middle">pActivity · higher is better</text><text x="15" y="${(T+H-B)/2}" text-anchor="middle" transform="rotate(-90 15 ${(T+H-B)/2})">${esc(data.meta.secondary)}${data.meta.secondary_unit==='nM'?', nM':''} · ${data.goal.direction} is better</text></g>`;
    pairs.sort((a,b)=>Number(a.acquired)-Number(b.acquired));
    for(const p of pairs)svg+=`<circle data-cid="${p.id}" cx="${x(p.x)}" cy="${y(p.y)}" r="${p.id===selected?7:p.joint?6:p.acquired?5:3.5}" fill="${p.joint?'#bd7a24':p.acquired?'#137d79':'#bdc9d4'}" stroke="${p.id===selected?'#172b3d':'none'}" stroke-width="2"><title>Compound #${p.id}; pActivity ${fmt(p.x)}; ${esc(data.meta.secondary)} ${fmt(10**p.y)} ${esc(data.meta.secondary_unit)}${p.acquired?'; acquired':'; evaluator only'}</title></circle>`;
    $('plot').innerHTML=svg+'</svg>';
    $('plot').querySelectorAll('[data-cid]').forEach(c=>c.addEventListener('click',()=>selectCompound(c.dataset.cid)));
  }
  function shortestPath(start,end){
    if(!graph||start==null||end==null)return [];
    const neighbors=new Map(graph.nodes.map(n=>[n.compound_id,[]]));
    graph.edges.forEach(e=>{neighbors.get(e.source).push(e.target);neighbors.get(e.target).push(e.source);});
    const queue=[Number(start)],previous=new Map([[Number(start),null]]);
    for(let i=0;i<queue.length;i++){const v=queue[i];if(v===Number(end))break;for(const n of neighbors.get(v)||[])if(!previous.has(n)){previous.set(n,v);queue.push(n);}}
    if(!previous.has(Number(end)))return [];
    const path=[];for(let n=Number(end);n!==null;n=previous.get(n))path.unshift(n);return path;
  }
  function graphPath(){
    const p=input(),a=current().action,branch=p.selected_branch;
    if(branch&&selected!==branch.branch_compound_id)return shortestPath(branch.branch_compound_id,selected);
    if(a?.action==='branch'&&selected!==a.branch_compound_id)return shortestPath(a.branch_compound_id,selected);
    return [];
  }
  function updateGraphView(){const svg=$('chemical-graph').querySelector('svg');if(svg)svg.setAttribute('viewBox',`${graphView.x} ${graphView.y} ${graphView.w} ${graphView.h}`);}
  function zoomGraph(factor){if(!graph)return;const w=Math.max(180,Math.min(1800,graphView.w*factor)),h=w*graph.height/graph.width;graphView={x:graphView.x+(graphView.w-w)/2,y:graphView.y+(graphView.h-h)/2,w,h};updateGraphView();}
  function renderGraph(){
    if(!graph)return;
    const positions=new Map(graph.nodes.map(n=>[n.compound_id,n]));
    const path=graphPath(),pathEdges=new Set(path.slice(1).map((n,i)=>[path[i],n].sort((a,b)=>a-b).join(':')));
    const measured=new Set(current().observation.potency_history.map(n=>n.compound_id));
    const both=new Set(current().observation.endpoint_history.filter(n=>n.endpoint_id===data.goal_endpoint_id).map(n=>n.compound_id));
    const start=data.steps[0].observation.potency_history[0].compound_id;
    const offered=new Set(input().stage==='potency_selection'?(input().available_choices||[]).map(n=>n.compound_id):[]);
    let svg=`<svg viewBox="${graphView.x} ${graphView.y} ${graphView.w} ${graphView.h}" role="group" aria-label="${graph.nodes.length} compounds connected by ${graph.edges.length} chemical graph edges" xmlns="http://www.w3.org/2000/svg"><g class="graph-edges">`;
    for(const e of graph.edges){const a=positions.get(e.source),b=positions.get(e.target),key=[e.source,e.target].sort((a,b)=>a-b).join(':');if(!pathEdges.has(key))svg+=`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`;}
    svg+='</g><g class="graph-path">';
    path.slice(1).forEach((n,i)=>{const a=positions.get(path[i]),b=positions.get(n);svg+=`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`;});
    svg+='</g><g class="graph-nodes">';
    for(const n of graph.nodes){const cid=n.compound_id,state=both.has(cid)?'both':measured.has(cid)?'measured':'unmeasured',isSelected=cid===selected,status=both.has(cid)?'potency and scored secondary acquired':measured.has(cid)?'potency acquired':'unmeasured';
      svg+=`<g data-cid="${cid}" class="graph-node ${state}${isSelected?' selected':''}${offered.has(cid)?' offered':''}${reveal&&node(cid).joint?' qualified':''}" transform="translate(${n.x} ${n.y})" role="button" tabindex="${isSelected?'0':'-1'}" aria-label="Compound ${cid}, ${status}${cid===start?', starting compound':''}"><title>Compound #${cid} · ${status}${cid===start?' · start':''}</title>${cid===start?'<circle class="start-ring" r="17"/>':''}<circle class="node-dot" r="${isSelected?14:measured.has(cid)?12:9}"/>${measured.has(cid)||isSelected?`<text y="-21">#${cid}${cid===start?' · start':''}</text>`:''}</g>`;
    }
    svg+='</g></svg>';$('chemical-graph').innerHTML=svg;
    $('graph-count').textContent=`${graph.nodes.length} compounds · ${graph.edges.length} edges`;
    if(!$('graph-compound').options.length)$('graph-compound').innerHTML=data.nodes.map(n=>`<option value="${n.compound_id}">#${n.compound_id}</option>`).join('');
    $('graph-compound').value=selected;
    const n=node(selected);$('graph-structure').src=n.image;$('graph-structure').alt=`Molecular structure of compound ${selected}`;
    $('graph-selected-title').textContent=`Compound #${selected}${selected===start?' · starting compound':''}`;
    const p=observedPrimary(selected),s=observedSecondary(selected);
    const shownP=reveal?n.potency:p;$('graph-selected-state').textContent=`${primary(shownP)}${shownP?.p_activity!=null?' ('+fmt(10**(9-shownP.p_activity))+' nM)':''} · ${data.meta.secondary}: ${secondary(reveal?n.secondary[data.goal_endpoint_id]:s)}`;
    $('graph-path-caption').textContent=path.length>1?`Branch #${path[0]} to #${path.at(-1)}: ${path.length-1} graph edge${path.length===2?'':'s'}${path.length>2?' (intermediate nodes are not assays)':''}.`:'Select any node to inspect its structure and acquired results.';
    const offers=offerSteps(selected);$('offer-count').textContent=`#${selected} was offered in ${offers.length} potency selection${offers.length===1?'':'s'} in this run. Purple outlines show the current menu.`;
    $('next-offer').disabled=!offers.length;
    $('evaluator-note').hidden=!reveal;
    if(reveal){const ids=data.evaluator.joint_compounds;$('evaluator-note').innerHTML=`<strong>Evaluator labels revealed</strong><p>Joint compounds: ${ids.map(cid=>`<button type="button" data-eval-cid="${cid}">Inspect #${cid}</button>`).join(' ')||'None certified'}. Gold outlines identify the certified joint set. These labels were withheld from Astra.</p>`;
      $('evaluator-note').querySelectorAll('[data-eval-cid]').forEach(b=>b.addEventListener('click',()=>selectCompound(b.dataset.evalCid)));}
    $('chemical-graph').querySelectorAll('[data-cid]').forEach(g=>{g.addEventListener('click',()=>{if(!graphMoved)selectCompound(g.dataset.cid);});g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectCompound(g.dataset.cid);}});});
  }
  const signed=v=>(v>=0?'+':'')+fmt(v);
  function updateUrl(){if(!activeRun)return;const u=new URL(location.href);u.searchParams.set('run',activeRun.id);u.searchParams.set('step',index);u.searchParams.set('compound',selected);history.replaceState(null,'',u);}
  function offerSteps(cid){return data.steps.filter(s=>s.input?.stage==='potency_selection'&&s.input.available_choices.some(n=>n.compound_id===Number(cid))).map(s=>s.index);}
  function renderRaw(){
    const rows=data.raw_assays.filter(r=>r.decision<=index);$('raw-count').textContent=rows.length;
    $('raw-ledger').innerHTML=rows.map(r=>`<tr><td>${r.decision===0?'Start':r.decision}</td><td><button type="button" data-cid="${r.compound_id}">#${r.compound_id}</button></td><td>${esc(r.name)}${r.scored?'':'<small class="aux-label">Auxiliary · not the joint objective</small>'}</td><td>${esc(r.value)} ${esc(r.unit)}</td></tr>`).join('');
    $('raw-ledger').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>selectCompound(b.dataset.cid)));
    const labels={'raw-assays.csv':'Assays CSV','raw-assays.json':'Raw assay JSON','native-calls.jsonl':'Native calls JSONL','raw-transcript.txt':'Full transcript','REPORT.txt':'Run report','model-io.zip':'All prompts and outputs ZIP'};
    $('raw-downloads').innerHTML=activeRun.downloads.map(f=>`<a href="${activeRun.base+f}" download>${labels[f]||f}</a>`).join('');
  }
  function setView(io){
    ioVisible=io;$('workspace').classList.toggle('io-mode',io);$('wire-panel').hidden=!io;
    $('view-io').setAttribute('aria-pressed',String(io));$('view-trajectory').setAttribute('aria-pressed',String(!io));
    const u=new URL(location.href);u.searchParams.set('view',io?'io':'trajectory');history.replaceState(null,'',u);
    if(io)loadEvidence();sizeTimeline();
  }
  async function evidenceText(url){
    if(!evidenceCache.has(url))evidenceCache.set(url,fetch(url).then(async r=>{if(!r.ok)throw new Error('HTTP '+r.status);return r.text();}).catch(e=>{evidenceCache.delete(url);throw e;}));
    return evidenceCache.get(url);
  }
  function renderWire(){
    if(!wireBundle)return;const b=wireBundle,m=b.meta,r=b.request;
    document.querySelectorAll('[data-wire-tab]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.wireTab===wireTab)));
    const messages=(r.input||[]).filter(item=>item.type==='message');
    $('wire-meta').textContent=`Decision ${index} · attempt ${m.attempt+1}${m.accepted?' · accepted':''} · ${r.model} · effort ${r.reasoning?.effort||'unspecified'} · ${messages.length} messages`;
    const captions={messages:'Ordered request items. Original message text is retained; role headings and formatting are added for readability.',request:'Verbatim JSON request body actually forwarded to the provider. Downloaded bytes match the saved evidence hash.',output:'Output items from the recorded final provider response. Tool argument text is shown as returned.',response:'Final provider response object extracted from the recorded response stream.',stream:m.stream_verbatim?'Original provider response stream, copied byte-for-byte.':'Recorded response stream with internal reasoning payloads omitted and explicitly labeled.'};
    $('wire-caption').textContent=captions[wireTab];
    let html='';wireCopy='';
    if(wireTab==='messages'){
      const parameters=Object.fromEntries(Object.entries(r).filter(([k])=>k!=='input'));
      html=`<details class="wire-parameters"><summary>Request parameters · model, effort, sampling and tool settings</summary><pre>${esc(JSON.stringify(parameters,null,2))}</pre></details>`;
      const transcript=[];
      if(r.instructions){html+=`<article class="wire-message"><h3>Top-level instructions</h3><pre>${esc(r.instructions)}</pre></article>`;transcript.push('[Top-level instructions]\n'+r.instructions);}
      for(const [i,item] of (r.input||[]).entries()){
        const label=item.type==='message'?`${item.role} message`:item.type==='additional_tools'?`${item.role||''} native tool definitions`:item.type;
        let text;
        if(item.type==='message')text=(item.content||[]).map(c=>c.text!==undefined?c.text:JSON.stringify(c,null,2)).join('\n');
        else text=JSON.stringify(item,null,2);
        html+=`<article class="wire-message ${item.type==='message'?esc(item.role):'configuration'}"><h3><span>Item ${i+1}</span> ${esc(label)}</h3><pre>${esc(text)}</pre></article>`;
        transcript.push(`[Item ${i+1} · ${label}]\n${text}`);
      }
      wireCopy=JSON.stringify(parameters,null,2)+'\n\n'+transcript.join('\n\n');
    }else if(wireTab==='output'){
      const items=b.response.output||[];
      html=items.map(item=>{
        if(item.omitted)return `<p class="wire-omitted">${esc(item.note)}</p>`;
        if(item.type==='function_call')return `<article class="wire-message output"><h3>${esc(item.namespace?item.namespace+'.':'')}${esc(item.name)} <span>native function call</span></h3><pre>${esc(item.arguments)}</pre></article>`;
        return `<article class="wire-message output"><h3>${esc(item.type)}</h3><pre>${esc(JSON.stringify(item,null,2))}</pre></article>`;
      }).join('')||'<p>No output items were recorded.</p>';
      wireCopy=items.map(item=>item.type==='function_call'?`${item.namespace?item.namespace+'.':''}${item.name}\n${item.arguments}`:JSON.stringify(item,null,2)).join('\n\n');
    }else{
      wireCopy=wireTab==='request'?b.requestText:wireTab==='response'?b.responseText:b.streamText;
      html='<pre class="wire-json">'+esc(wireCopy)+'</pre>';
    }
    $('wire-content').innerHTML=html;$('wire-content').scrollTop=0;
    $('wire-note').hidden=!m.internal_reasoning_items_omitted;
    $('wire-note').textContent=m.internal_reasoning_items_omitted?'Internal reasoning payloads are omitted in this call. Its visible tool-call output is preserved.':'';
    for(const [id,url] of [['wire-download-request',m.request_url],['wire-download-response',m.response_url],['wire-download-stream',m.stream_url],['wire-download-run',activeRun.base+'model-io.zip']]){$(id).href=url;$(id).removeAttribute('aria-disabled');}
    $('wire-hashes').textContent=JSON.stringify(m,null,2);$('wire-copy').disabled=false;
  }
  async function loadEvidence(){
    if(!data||!ioVisible)return;const step=current(),context=activeRun.id+':'+index,ticket=++wireTicket;
    if(context!==wireContext){wireContext=context;wireAttempt=0;wireBundle=null;}
    const attempts=step.wire_attempts||[];
    $('wire-attempt-label').hidden=attempts.length<2;
    $('wire-attempt').innerHTML=attempts.map((a,i)=>`<option value="${i}">Attempt ${a.attempt+1}${a.accepted?' · accepted':' · rejected'}</option>`).join('');$('wire-attempt').value=wireAttempt;
    if(!attempts.length){$('wire-meta').textContent='Initial supplied measurement · no model call';$('wire-caption').textContent='';$('wire-content').innerHTML='<p class="wire-empty">No prompt was sent at the initial state. Select decision 1 or later to inspect the exact request and model output.</p>';$('wire-note').hidden=true;$('wire-copy').disabled=true;$('wire-hashes').textContent='';for(const id of ['wire-download-request','wire-download-response','wire-download-stream']){$(id).removeAttribute('href');$(id).setAttribute('aria-disabled','true');}$('wire-download-run').href=activeRun.base+'model-io.zip';return;}
    const meta=attempts[wireAttempt]||attempts[0];$('wire-meta').textContent='Loading recorded request and response…';$('wire-content').innerHTML='<p class="wire-empty">Loading saved model I/O…</p>';$('wire-copy').disabled=true;
    try{
      const [requestText,responseText,streamText]=await Promise.all([evidenceText(meta.request_url),evidenceText(meta.response_url),evidenceText(meta.stream_url)]);
      if(ticket!==wireTicket||context!==activeRun.id+':'+index)return;
      wireBundle={meta,requestText,responseText,streamText,request:JSON.parse(requestText),response:JSON.parse(responseText)};renderWire();
    }catch(e){if(ticket===wireTicket){$('wire-content').textContent='Could not load saved model I/O: '+e.message;$('wire-meta').textContent='Evidence load error';}}
  }
  async function loadRun(id,initial=false){
    const ticket=++loadToken;stopPlayback();$('run-select').disabled=true;
    try{
      const run=registry.runs.find(r=>r.id===id)||registry.runs[0];let loaded=runCache.get(run.id);
      if(!loaded){const responses=await Promise.all([fetch(run.data),fetch(run.graph)]);if(responses.some(r=>!r.ok))throw new Error('Run assets could not be loaded');loaded=await Promise.all(responses.map(r=>r.json()));if(loaded[0].environment_fingerprint!==loaded[1].environment_fingerprint)throw new Error('Graph and trajectory do not match');runCache.set(run.id,loaded);}
      if(ticket!==loadToken)return;
      activeRun=run;[data,graph]=loaded;reveal=false;$('curator').checked=false;
      graphView={x:0,y:0,w:graph.width,h:graph.height};$('graph-compound').innerHTML='';
      const params=new URLSearchParams(location.search),requested=initial?Number(params.get('step')):NaN;
      index=initial&&params.has('step')&&Number.isInteger(requested)?Math.max(0,Math.min(data.steps.length-1,requested)):(ioVisible?1:data.steps.length-1);
      const action=current().action,requestedCid=initial?Number(params.get('compound')):null;
      selected=node(requestedCid)?requestedCid:action?.compound_id??action?.branch_compound_id??current().observation.potency_history.at(-1).compound_id;
      $('run-select').value=run.id;$('error').hidden=true;render();keepActiveDecisionInView();updateUrl();
    }catch(e){$('error').hidden=false;$('error').textContent='The trajectory could not be loaded: '+e.message;}
    finally{if(ticket===loadToken)$('run-select').disabled=false;}
  }
  function stopPlayback(){if(timer)clearInterval(timer);timer=null;$('play').textContent='Play';}
  async function init(){try{const r=await fetch('runs-wire-v2.json');if(!r.ok)throw new Error('Run list request failed');registry=await r.json();$('run-select').innerHTML=registry.runs.map(r=>`<option value="${r.id}">${esc(r.label)}</option>`).join('');await loadRun(new URLSearchParams(location.search).get('run')||registry.default,true);}catch(e){$('error').hidden=false;$('error').textContent=e.message;}}
  $('previous').addEventListener('click',()=>setIndex(index-1));$('next').addEventListener('click',()=>setIndex(index+1));$('step-range').addEventListener('input',e=>setIndex(e.target.value));
  $('curator').addEventListener('change',e=>{reveal=e.target.checked;render();});
  $('play').addEventListener('click',()=>{if(timer){clearInterval(timer);timer=null;$('play').textContent='Play';return;}if(index===data.steps.length-1)setIndex(0);$('play').textContent='Pause';timer=setInterval(()=>{if(index<data.steps.length-1)setIndex(index+1);else{clearInterval(timer);timer=null;$('play').textContent='Play';}},1100);});
  $('graph-compound').addEventListener('change',e=>selectCompound(e.target.value));
  $('graph-zoom-in').addEventListener('click',()=>zoomGraph(.75));$('graph-zoom-out').addEventListener('click',()=>zoomGraph(1/.75));
  $('graph-reset').addEventListener('click',()=>{if(graph){graphView={x:0,y:0,w:graph.width,h:graph.height};updateGraphView();}});
  $('chemical-graph').addEventListener('pointerdown',e=>{if(e.button!==0)return;graphMoved=false;graphDrag={id:e.pointerId,x:e.clientX,y:e.clientY,view:{...graphView}};});
  $('chemical-graph').addEventListener('pointermove',e=>{if(!graphDrag)return;const dx=e.clientX-graphDrag.x,dy=e.clientY-graphDrag.y;if(Math.hypot(dx,dy)<4&&!graphMoved)return;if(!graphMoved){graphMoved=true;$('chemical-graph').setPointerCapture(e.pointerId);}const rect=$('chemical-graph').getBoundingClientRect();graphView={...graphDrag.view,x:graphDrag.view.x-dx/rect.width*graphDrag.view.w,y:graphDrag.view.y-dy/rect.height*graphDrag.view.h};updateGraphView();});
  window.addEventListener('pointerup',()=>{graphDrag=null;});
  $('chemical-graph').addEventListener('pointercancel',()=>{graphDrag=null;});
  window.addEventListener('scroll',sizeTimeline,{passive:true});
  window.addEventListener('resize',()=>{sizeTimeline();if(data)renderPlot();});
  $('run-select').addEventListener('change',e=>loadRun(e.target.value));
  $('view-io').addEventListener('click',()=>setView(true));$('view-trajectory').addEventListener('click',()=>setView(false));
  $('wire-attempt').addEventListener('change',e=>{wireAttempt=Number(e.target.value);loadEvidence();});
  document.querySelectorAll('[data-wire-tab]').forEach(b=>b.addEventListener('click',()=>{wireTab=b.dataset.wireTab;if(wireBundle)renderWire();}));
  $('wire-copy').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(wireCopy);$('wire-copy').textContent='Copied';setTimeout(()=>{$('wire-copy').textContent='Copy current panel';},1500);}catch{$('wire-copy').textContent='Select and copy the text below';}});
  $('next-offer').addEventListener('click',()=>{const cid=selected,steps=offerSteps(cid),next=steps.find(n=>n>index)??steps[0];if(next!=null){setIndex(next);selectCompound(cid);}});
  setView(ioVisible);
  init();
})();
