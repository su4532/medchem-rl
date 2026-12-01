(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const esc = s => String(s ?? '').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  let data, graph, index=0, selected=null, reveal=false, timer=null, first=true;
  let graphView={x:0,y:0,w:1000,h:720}, graphDrag=null, graphMoved=false;
  const fmt = v => Number(v).toLocaleString(undefined,{maximumSignificantDigits:4});
  const title = a => !a?'Initial state':a.action==='choose_mode'?`Choose ${a.mode} mode`:a.action==='branch'?`Branch #${a.branch_compound_id} · ${a.exact_jumps} edit${a.exact_jumps===1?'':'s'}`:a.action==='assay_potency'?`Potency assay · #${a.compound_id}`:a.action==='assay_endpoint'?`Secondary assay · #${a.compound_id}`:'Stop the rollout';
  const short = a => !a?'Supplied potency':a.action==='choose_mode'?`${a.mode==='potency'?'Potency':'Endpoint'} mode`:a.action==='branch'?`Branch #${a.branch_compound_id}, distance ${a.exact_jumps}`:a.action==='assay_potency'?`Measure #${a.compound_id}`:a.action==='assay_endpoint'?`Profile #${a.compound_id} · ${a.endpoint_id}`:'Stop';
  const typeLabel = a => !a?'Start':a.action==='choose_mode'?'Mode':a.action==='branch'?'Branch':a.action==='assay_endpoint'?'Secondary assay':a.action==='assay_potency'?'Potency assay':'End';
  const current = () => data.steps[index];
  const input = () => current().input || current().observation;
  const node = cid => data.nodes.find(n=>n.compound_id===Number(cid));
  function primary(m){if(!m)return 'Not measured';if(m.p_activity!=null)return `pActivity ${fmt(m.p_activity)}`;const v=m.p_activity_lower!=null?m.p_activity_lower:m.p_activity_upper;const op=m.p_activity_lower!=null?(m.p_activity_lower_strict?'>':'≥'):(m.p_activity_upper_strict?'<':'≤');return `pActivity ${op} ${fmt(v)}`;}
  function secondary(records){if(!records?.length)return 'Not measured';return records.map(r=>`${r.raw_value} ${r.reported_unit||r.numeric?.unit||''}`.trim()).join('; ');}
  function numeric(records){const r=records?.find(r=>r.numeric?.relation==='='&&r.numeric.value>0);return r?r.numeric.value:null;}
  function observedPrimary(cid){const o=current().observation.potency_history.find(n=>n.compound_id===Number(cid));return o?.potency;}
  function observedSecondary(cid,key=data.goal_endpoint_id){return current().observation.endpoint_history.find(r=>r.compound_id===Number(cid)&&r.endpoint_id===key)?.measurements;}
  function selectCompound(cid){selected=Number(cid);renderInspector();renderLedger();renderPlot();renderGraph();}
  function setIndex(i){index=Math.max(0,Math.min(data.steps.length-1,Number(i)));const a=current().action;selected=a?.compound_id??a?.branch_compound_id??current().observation.potency_history.at(-1)?.compound_id;render();keepActiveDecisionInView();}
  function sizeTimeline(){const panel=$('timeline').parentElement;const top=Math.max(16,panel.getBoundingClientRect().top);panel.style.setProperty('--timeline-height',`${Math.max(160,window.innerHeight-top-100)}px`);}
  function keepActiveDecisionInView(){const list=$('timeline'),active=list.querySelector('[aria-current="step"]');if(!active)return;const r=active.getBoundingClientRect(),p=list.getBoundingClientRect();if(r.top<p.top)list.scrollTop-=p.top-r.top+6;else if(r.bottom>p.bottom)list.scrollTop+=r.bottom-p.bottom+6;}
  function render(){
    const step=current(),o=step.observation,conf=data.config,a=step.action,done=!!data.result;
    $('run-status').textContent=done?(data.result.status==='complete'?'Complete':'Protocol ended'):'Running';$('run-status').classList.toggle('complete',done);
    $('run-description').textContent=`${conf.compounds} compounds · ${conf.endpoint_recorded_compounds} with the scored cellular assay · separate 10% assay caps`;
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
    $('timeline').innerHTML=data.steps.map((s,i)=>`<button type="button" data-step="${i}" class="${i===index?'active ':''}${s.assay_cost?'assay ':''}${s.action?.action==='assay_endpoint'?'secondary':''}" ${i===index?'aria-current="step"':''}><span class="number">${i}</span><span><span class="type">${typeLabel(s.action)}</span>${esc(short(s.action))}</span></button>`).join('');
    $('timeline').scrollTop=timelineScroll;
    $('timeline').querySelectorAll('button').forEach(b=>b.addEventListener('click',()=>setIndex(b.dataset.step)));
    $('decision-stage').textContent=step.stage?step.stage.replaceAll('_',' ').toUpperCase():'INITIAL STATE';
    $('decision-badge').textContent=step.assay_cost?'One assay charged':a?'No assay charged':'Supplied starting potency';
    $('decision-title').textContent=title(a);
    $('rationale').textContent=a?.rationale||'One Menin potency measurement is supplied before Astra makes its first choice.';
    $('result-box').hidden=!step.result;
    if(step.result){$('result-value').textContent=step.result.mode==='potency'?primary(step.result.measurement):secondary(step.result.measurements);const ep=input().endpoint_catalog?.find(e=>e.endpoint_id===step.result.endpoint_id);$('result-label').textContent=step.result.mode==='potency'?'Menin potency revealed':(ep?.name||'Secondary assay result');}
    $('exact-input').textContent=step.input_text||JSON.stringify(o,null,2);
    $('corrections-panel').hidden=!step.corrections?.length;
    $('correction-summary').textContent=`Rejected attempts (${step.corrections?.length||0})`;
    $('corrections').textContent=JSON.stringify(step.corrections||[],null,2);
    $('curator-legend').hidden=!reveal;
    $('footer-status').textContent=done?`Ending: ${data.result.final_metrics.termination_reason.replaceAll('_',' ')}`:'Live view · three-second refresh';
    renderChoices();renderLedger();renderInspector();renderPlot();renderGraph();sizeTimeline();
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
    $('ledger').innerHTML=current().observation.potency_history.map((row,i)=>{const sec=observedSecondary(row.compound_id),p=row.potency;return `<tr class="${row.compound_id===selected?'selected-row':''}"><td><button type="button" data-cid="${row.compound_id}">#${row.compound_id}</button>${i===0?'<small>Starting compound</small>':''}</td><td>${esc(primary(p))}${p.p_activity!=null?`<small>${fmt(10**(9-p.p_activity))} nM</small>`:''}</td><td>${sec?esc(secondary(sec)):'<span class="muted">Not acquired</span>'}</td><td><span class="pill ${sec?'':'single'}">${sec?'Potency + cell':'Potency only'}</span></td></tr>`;}).join('');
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
    const branch=input().selected_branch||((current().action?.action==='branch')?current().action:null);
    $('branch-inspector').hidden=!branch;
    if(branch){const b=node(branch.branch_compound_id);$('branch-image').src=b.image;$('branch-label').textContent=`#${b.compound_id} · exact graph distance ${branch.exact_jumps}`;}
  }
  function renderPlot(){
    const pairs=[];
    for(const n of data.nodes){const p=reveal?n.potency:observedPrimary(n.compound_id),s=reveal?n.secondary[data.goal_endpoint_id]:observedSecondary(n.compound_id);const y=numeric(s);if(p?.p_activity!=null&&y!=null)pairs.push({id:n.compound_id,x:p.p_activity,y:Math.log10(y),acquired:!!observedSecondary(n.compound_id)});}
    if(!pairs.length){$('plot').innerHTML='<div class="empty"><span>No paired measurements yet</span><small>Potency-only compounds remain in the ledger above.</small></div>';return;}
    const W=Math.max(280,$('plot').clientWidth-24),H=290,L=65,R=20,T=15,B=52;
    let xmin=Math.floor(Math.min(...pairs.map(p=>p.x))-.1),xmax=Math.ceil(Math.max(...pairs.map(p=>p.x))+.1);
    let ymin=Math.floor(Math.min(...pairs.map(p=>p.y))-.1),ymax=Math.ceil(Math.max(...pairs.map(p=>p.y))+.1);
    if(xmax===xmin)xmax++;if(ymax===ymin)ymax++;
    const x=v=>L+(W-L-R)*(v-xmin)/(xmax-xmin),y=v=>H-B-(H-T-B)*(v-ymin)/(ymax-ymin);
    let svg=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" aria-label="Measured Menin pActivity versus cellular IC50"><g fill="none" stroke="#e5eaf0">`;
    for(let i=0;i<=4;i++){const v=xmin+(xmax-xmin)*i/4;svg+=`<path d="M${x(v)},${T}V${H-B}"/>`;}
    for(let i=ymin;i<=ymax;i++)svg+=`<path d="M${L},${y(i)}H${W-R}"/>`;
    svg+='</g><g fill="#647688" font-family="system-ui,sans-serif" font-size="12">';
    for(let i=0;i<=4;i++){const v=xmin+(xmax-xmin)*i/4;svg+=`<text x="${x(v)}" y="${H-B+20}" text-anchor="middle">${v.toFixed(1)}</text>`;}
    for(let i=ymin;i<=ymax;i++)svg+=`<text x="${L-10}" y="${y(i)+4}" text-anchor="end">${fmt(10**i)}</text>`;
    svg+=`<text x="${(L+W-R)/2}" y="${H-8}" text-anchor="middle">Menin pActivity · higher is better</text><text x="16" y="${(T+H-B)/2}" text-anchor="middle" transform="rotate(-90 16 ${(T+H-B)/2})">Cell IC50, nM · lower is better</text></g>`;
    pairs.sort((a,b)=>Number(a.acquired)-Number(b.acquired));
    for(const p of pairs){svg+=`<circle data-cid="${p.id}" cx="${x(p.x)}" cy="${y(p.y)}" r="${p.id===selected?7:p.acquired?5:3.5}" fill="${p.acquired?'#137d79':'#bdc9d4'}" stroke="${p.id===selected?'#172b3d':'none'}" stroke-width="2"><title>Compound #${p.id}; pActivity ${fmt(p.x)}; cell IC50 ${fmt(10**p.y)} nM${p.acquired?'; acquired':'; evaluator only'}</title></circle>`;}
    svg+='</svg>';$('plot').innerHTML=svg;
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
    let svg=`<svg viewBox="${graphView.x} ${graphView.y} ${graphView.w} ${graphView.h}" role="group" aria-label="${graph.nodes.length} compounds connected by ${graph.edges.length} chemical graph edges" xmlns="http://www.w3.org/2000/svg"><g class="graph-edges">`;
    for(const e of graph.edges){const a=positions.get(e.source),b=positions.get(e.target),key=[e.source,e.target].sort((a,b)=>a-b).join(':');if(!pathEdges.has(key))svg+=`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`;}
    svg+='</g><g class="graph-path">';
    path.slice(1).forEach((n,i)=>{const a=positions.get(path[i]),b=positions.get(n);svg+=`<line x1="${a.x}" y1="${a.y}" x2="${b.x}" y2="${b.y}"/>`;});
    svg+='</g><g class="graph-nodes">';
    for(const n of graph.nodes){const cid=n.compound_id,state=both.has(cid)?'both':measured.has(cid)?'measured':'unmeasured',isSelected=cid===selected,status=both.has(cid)?'potency and scored secondary acquired':measured.has(cid)?'potency acquired':'unmeasured';
      svg+=`<g data-cid="${cid}" class="graph-node ${state}${isSelected?' selected':''}" transform="translate(${n.x} ${n.y})" role="button" tabindex="${isSelected?'0':'-1'}" aria-label="Compound ${cid}, ${status}${cid===start?', starting compound':''}"><title>Compound #${cid} · ${status}${cid===start?' · start':''}</title>${cid===start?'<circle class="start-ring" r="17"/>':''}<circle class="node-dot" r="${isSelected?14:measured.has(cid)?12:9}"/>${measured.has(cid)||isSelected?`<text y="-21">#${cid}${cid===start?' · start':''}</text>`:''}</g>`;
    }
    svg+='</g></svg>';$('chemical-graph').innerHTML=svg;
    $('graph-count').textContent=`${graph.nodes.length} compounds · ${graph.edges.length} edges`;
    if(!$('graph-compound').options.length)$('graph-compound').innerHTML=data.nodes.map(n=>`<option value="${n.compound_id}">#${n.compound_id}</option>`).join('');
    $('graph-compound').value=selected;
    const n=node(selected);$('graph-structure').src=n.image;$('graph-structure').alt=`Molecular structure of compound ${selected}`;
    $('graph-selected-title').textContent=`Compound #${selected}${selected===start?' · starting compound':''}`;
    const p=observedPrimary(selected),s=observedSecondary(selected);
    $('graph-selected-state').textContent=`${primary(reveal?n.potency:p)} · Cellular IC50: ${secondary(reveal?n.secondary[data.goal_endpoint_id]:s)}`;
    $('graph-path-caption').textContent=path.length>1?`Branch #${path[0]} to #${path.at(-1)}: ${path.length-1} graph edge${path.length===2?'':'s'}${path.length>2?' (intermediate nodes are not assays)':''}.`:'Select any node to inspect its structure and acquired results.';
    $('chemical-graph').querySelectorAll('[data-cid]').forEach(g=>{g.addEventListener('click',()=>{if(!graphMoved)selectCompound(g.dataset.cid);});g.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();selectCompound(g.dataset.cid);}});});
  }
  async function refresh(){
    try{const response=await fetch('data.json?t='+Date.now(),{cache:'no-store'});if(!response.ok)throw new Error(`Data request returned ${response.status}`);const next=await response.json();if(!graph){const g=await fetch('graph.json');if(!g.ok)throw new Error(`Graph request returned ${g.status}`);graph=await g.json();if(graph.environment_fingerprint!==next.environment_fingerprint)throw new Error('Graph and trajectory belong to different environments');graphView={x:0,y:0,w:graph.width,h:graph.height};}const follow=first||index===(data?.steps.length??1)-1;data=next;if(follow){index=data.steps.length-1;selected=current().action?.compound_id??current().action?.branch_compound_id??current().observation.potency_history.at(-1).compound_id;}if(first){first=false;}if(!selected)selected=current().observation.potency_history[0].compound_id;$('error').hidden=true;render();if(follow)keepActiveDecisionInView();if(!data.result)setTimeout(refresh,3000);}catch(error){$('error').hidden=false;$('error').textContent='The trajectory data could not be loaded: '+error.message;setTimeout(refresh,5000);}
  }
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
  refresh();
})();
