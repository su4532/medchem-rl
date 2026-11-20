// Operator-only transcript presentation. Source text is always escaped or textContent.
let transcriptData=null, transcriptStep=0, transcriptRevision='', transcriptRequest=0;
const tx=id=>document.getElementById(id);
const pretty=value=>JSON.stringify(value,null,2);
function transcriptPolicy(){return tx('transcript-policy').value}
function transcriptParams(){return new URLSearchParams({run:selectedRun,episode:selected,policy:transcriptPolicy(),step:String(transcriptStep)})}
function measurementText(m){
 if(!m)return 'Not revealed';
 if(Number.isFinite(m.p_activity))return fmt(m.p_activity)+' pActivity';
 const parts=[];
 if(Number.isFinite(m.p_activity_lower))parts.push((m.p_activity_lower_strict?'> ':'≥ ')+fmt(m.p_activity_lower));
 if(Number.isFinite(m.p_activity_upper))parts.push((m.p_activity_upper_strict?'< ':'≤ ')+fmt(m.p_activity_upper));
 return parts.length?parts.join(' and ')+' pActivity':'No point measurement';
}
function syncTranscriptEnvironment(){
 if(!data)return;
 const options=data.episodes.map(e=>`<option value="${esc(e.key)}">${esc(names[e.environment]||e.environment)} · seed ${e.seed}</option>`).join('');
 if(tx('transcript-environment').innerHTML!==options)tx('transcript-environment').innerHTML=options;
 tx('transcript-environment').value=selected;
}
async function loadTranscript(force=false){
 if(!data||!selected)return;
 syncTranscriptEnvironment();
 const key=selectedRun+'|'+selected+'|'+transcriptPolicy();
 if(transcriptData&&transcriptData.run_id+'|'+transcriptData.episode+'|'+transcriptData.policy!==key){transcriptStep=0;transcriptData=null;transcriptRevision='';tx('transcript-content').textContent='Loading transcript…'}
 const e=current(),revision=[key,transcriptStep,e?.queries,e?.responses_audited,e?.status].join('|');
 if(!force&&transcriptRevision===revision)return;
 transcriptRevision=revision;const request=++transcriptRequest;
 tx('transcript-error').hidden=true;
 try{
  const response=await fetch('/api/transcript?'+transcriptParams(),{cache:'no-store'});
  if(!response.ok)throw Error('Transcript unavailable. Refresh to retry.');
  const result=await response.json();
  if(request!==transcriptRequest)return;
  result.run_id=selectedRun;transcriptData=result;renderTranscript();
 }catch(error){if(request!==transcriptRequest)return;transcriptRevision='';tx('transcript-error').textContent=error.message;tx('transcript-error').hidden=false}
}
function renderTranscript(){
 const t=transcriptData,s=t.step,random=t.policy==='random',actor=random?'Random policy':'Luna';
 tx('transcript-step').innerHTML=t.turns.map(turn=>`<option value="${turn.index}">Selection ${String(turn.selection_number).padStart(2,'0')} · ${esc(turn.status==='complete'?measurementText(turn.measurement):turn.status==='rejected'?'Rejected action':'No completed reply yet')}</option>`).join('');
 tx('transcript-step').value=String(transcriptStep);tx('transcript-step').disabled=!s;
 tx('transcript-prev').disabled=!s||transcriptStep===0;tx('transcript-next').disabled=!s||transcriptStep>=t.turns.length-1;
 tx('transcript-log').href='/api/transcript/log?'+new URLSearchParams({run:selectedRun,episode:t.episode,policy:t.policy});tx('transcript-log').hidden=!t.records;
 tx('transcript-summary').textContent=`${names[current()?.environment]||current()?.environment||''} · ${actor} · ${t.records} saved controller messages`;
 tx('transcript-artifacts').hidden=!s;
 tx('transcript-note').textContent=random?'The random policy records choices and feedback; it does not make model requests.':(data.config.response_mode==='decision_record'?'Decision explanations were recorded before assay feedback. They are the model’s reported justifications, not a verified account of its internal computation.':'Replies were constrained to action JSON. No explanation text was returned. Reasoning token counts, where present, are usage metadata.');
 if(!s){tx('transcript-content').innerHTML='<div class="empty">No transcript has been recorded for this episode yet.</div>';return}
 const before=s.before?.observation||{},after=s.feedback?.observation,output=s.response?.response?.output||[];
 const returned=output.filter(i=>i.type==='message').flatMap(i=>(i.content||[]).filter(b=>b.type==='output_text').map(b=>b.text)).join('\n');
 const reply=returned||s.action_text,selectedCandidate=s.selected_candidate;
 const decisionLabels={chemical_hypothesis:'Chemical hypothesis',evidence:'Evidence from prior observations',alternative:'Alternative considered',uncertainty:'Uncertainty / what this tests'};
 const decisionHTML=s.decision?'<dl class="decision-record">'+Object.entries(decisionLabels).map(([key,label])=>'<div><dt>'+label+'</dt><dd>'+esc(s.decision[key]||'')+'</dd></div>').join('')+'</dl>':'';
 const summaryHTML=s.reasoning_summaries?.length?'<details><summary>Codex reasoning summary</summary><p class="summary-text">'+esc(s.reasoning_summaries.join('\n\n'))+'</p></details>':'';
 const candidateRows=(before.candidates||[]).map(c=>`<tr class="${c.id===s.selected_id?'chosen':''}"><td><code>${esc(c.id)}</code>${c.id===s.selected_id?'<span class="badge complete">Selected</span>':''}<details><summary>SMILES & edit</summary><pre>${esc(pretty(c))}</pre></details></td></tr>`).join('');
 const observed=(before.observed||[]).length;
 const usage=s.response?.response?.usage||{},transport=s.response?.transport||{};
 tx('transcript-content').innerHTML=`
 <article class="message-card"><div class="message-label"><span>01</span> Harness → ${actor}</div><h3>Observation before selection ${s.selection_number}</h3><div class="transcript-stats"><span>${(before.candidates||[]).length} candidates offered</span><span>${observed} acquired compound${observed===1?'':'s'}</span><span>${before.remaining_budget??'—'} queries left</span></div><p class="transcript-sub">${esc(before.task?.target||'')}${before.task?.endpoint?' · '+esc(before.task.endpoint):''}</p><details><summary>Candidate menu (${(before.candidates||[]).length})</summary><table class="candidate-transcript"><tbody>${candidateRows}</tbody></table></details><details><summary>Exact controller message before selection</summary><pre>${esc(pretty(s.before))}</pre></details></article>
 <article class="message-card reply-card"><div class="message-label"><span>02</span> ${actor} → harness</div><h3>${reply?'Selected compound':'No reply recorded yet'}</h3><pre class="action-reply">${esc(s.decision?JSON.stringify({action:s.selected_id}):(reply||'Awaiting a saved action.'))}</pre>${decisionHTML}${summaryHTML}${selectedCandidate?`<details><summary>Selected structure and edit</summary><pre>${esc(pretty(selectedCandidate))}</pre></details>`:''}<p class="transcript-sub">${Number.isFinite(transport.elapsed_seconds)?fmt(transport.elapsed_seconds,1)+' seconds · ':''}${Number.isFinite(usage.output_tokens)?usage.output_tokens.toLocaleString()+' output tokens':''}${Number.isFinite(transport.tool_events)?' · '+transport.tool_events+' tool calls':''}</p></article>
 <article class="message-card"><div class="message-label"><span>03</span> Harness → ${actor}</div><h3>${s.feedback?.error?'Action rejected':after?'Assay result revealed':'No feedback recorded yet'}</h3>${after?`<div class="transcript-result">${esc(measurementText(s.measurement))}</div><div class="transcript-stats"><span>Reward ${s.reward==null?'not revealed':'+'+fmt(s.reward)}</span><span>Best so far ${fmt(after.best_p_activity)}</span><span>${after.remaining_budget} queries left</span></div>`:s.feedback?.error?`<p>${esc(s.feedback.error)}</p>`:'<p class="muted">Feedback will appear once the controller records it.</p>'}<details><summary>Exact feedback message</summary><pre>${esc(pretty(s.feedback))}</pre></details></article>`;
 const artifact=tx('transcript-artifact');
 for(const option of artifact.options)option.disabled=random&&['request','response','events'].includes(option.value);
 if(artifact.selectedOptions[0]?.disabled)artifact.value='before';
 renderTranscriptArtifact();
}
function renderTranscriptArtifact(){
 const s=transcriptData?.step;if(!s)return;
 const kind=tx('transcript-artifact').value,value=s[kind];
 tx('transcript-raw').textContent=pretty(value??{note:'This artifact has not been recorded.'});
 tx('transcript-artifact-note').textContent=kind==='request'?'Saved harness request, including the complete public history supplied for this selection. Codex adds its configured instruction wrapper; this file is not a full CLI wire capture.':kind==='events'?'Original saved Codex JSONL events, displayed as a JSON array. Startup warnings and token usage are retained.':'Exact saved content for this selection; formatting is expanded for readability.';
}
function selectTranscriptStep(step){transcriptStep=step;loadTranscript(true)}
tx('transcript-environment').onchange=event=>{transcriptStep=0;choose(event.target.value)};
tx('transcript-policy').onchange=()=>{transcriptStep=0;loadTranscript(true)};
tx('transcript-step').onchange=event=>selectTranscriptStep(Number(event.target.value));
tx('transcript-prev').onclick=()=>selectTranscriptStep(Math.max(0,transcriptStep-1));
tx('transcript-next').onclick=()=>selectTranscriptStep(Math.min(transcriptData.turns.length-1,transcriptStep+1));
tx('transcript-artifact').onchange=renderTranscriptArtifact;
tx('transcript-copy').onclick=async()=>{try{await navigator.clipboard.writeText(tx('transcript-raw').textContent);tx('transcript-copy').textContent='Copied';setTimeout(()=>tx('transcript-copy').textContent='Copy artifact',1500)}catch{tx('transcript-copy').textContent='Select text to copy'}};
window.addEventListener('benchmarkchange',()=>{transcriptData=null;transcriptStep=0;transcriptRevision='';transcriptRequest++;tx('transcript-content').textContent='Loading selected run…'});
window.addEventListener('resultsupdated',()=>loadTranscript());
loadTranscript();
