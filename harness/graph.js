// Graph data is confined to this operator dashboard; it is never a policy input.
let graphData=null,graphKey='',graphRevision='',graphRequest=0,graphQuery=0,graphTouched=false;
let graphPicked=null,graphTransform={scale:1,x:0,y:0},graphTimer=null,graphScreen=[],graphDrag=null;
const gx=id=>document.getElementById(id),canvas=gx('graph-canvas'),ctx=canvas.getContext('2d');
const graphColors={gray:'#c7cfc5',offered:'#9caec0',candidate:'#e0ad4a',acquired:'#388d70',current:'#15513e',order:'#b46b37'};
function graphPolicy(){return gx('graph-policy').value}
function frame(){return graphData?.frames.find(f=>f.query===graphQuery)||graphData?.frames[0]}
function stopGraphPlay(){clearInterval(graphTimer);graphTimer=null;gx('graph-play').textContent='Play traversal'}
async function loadGraph(force=false){
 if(!data||!selected)return;
 gx('graph-environment').innerHTML=data.episodes.map(e=>`<option value="${esc(e.key)}">${esc(names[e.environment]||e.environment)} · seed ${e.seed}</option>`).join('');gx('graph-environment').value=selected;
 const key=[selectedRun,selected,graphPolicy()].join('|'),revision=[key,current()?.queries,current()?.responses_audited].join('|');
 if(!force&&revision===graphRevision)return;
 graphRevision=revision;const request=++graphRequest;
 if(key!==graphKey){stopGraphPlay();graphData=null;graphQuery=0;graphPicked=null;graphTouched=false;graphTransform={scale:1,x:0,y:0};gx('graph-empty').hidden=false;gx('graph-empty').textContent='Loading graph…';ctx.clearRect(0,0,canvas.width,canvas.height)}
 try{
  const r=await fetch('/api/graph?'+new URLSearchParams({run:selectedRun,episode:selected,policy:graphPolicy()}),{cache:'no-store'});
  if(!r.ok)throw Error('Graph unavailable. Refresh to retry.');const payload=await r.json();if(request!==graphRequest)return;
  const changed=graphKey!==key;graphKey=key;graphData=payload;
  const last=payload.frames.at(-1)?.query||0;if(!graphTouched)graphQuery=last;graphQuery=Math.min(graphQuery,last);
  gx('graph-step').max=last;gx('graph-step').value=graphQuery;gx('graph-empty').hidden=true;
  gx('graph-title').textContent=(names[current().environment]||current().environment)+' compound graph';
  gx('graph-counts').textContent=`${payload.node_count.toLocaleString()} compounds · ${payload.edge_count.toLocaleString()} chemical edges`;
  if(changed)fitGraph();else drawGraph();
 }catch(error){if(request!==graphRequest)return;graphRevision='';gx('graph-empty').hidden=false;gx('graph-empty').textContent=error.message}
}
function visibleGraph(){
 const f=frame(),acquired=new Map((f?.observed||[]).map((n,i)=>[n.node,{...n,order:i}]));
 const candidates=new Set((f?.candidates||[]).map(c=>c.node)),offered=new Set(),shownLinks=new Map();
 for(const entry of graphData?.frames||[]){if(entry.query>graphQuery)continue;for(const c of entry.candidates){offered.add(c.node);shownLinks.set([Math.min(c.node,c.parent),Math.max(c.node,c.parent)].join(','),[c.parent,c.node])}}
 const visible=gx('graph-scope').value==='full'?new Set((graphData?.nodes||[]).map(n=>n.index)):new Set([...offered,...acquired.keys()]);
 return {f,acquired,candidates,offered,visible,shownLinks};
}
function fitGraph(){
 if(!graphData)return;const v=visibleGraph();
 // Keep the viewport stable while scrubbing: reserve space for every recorded offer.
 const fitNodes=gx('graph-scope').value==='full'?v.visible:new Set(graphData.frames.flatMap(f=>[...f.observed,...f.candidates].map(n=>n.node)));
 const nodes=graphData.nodes.filter(n=>fitNodes.has(n.index));
 const minX=Math.min(...nodes.map(n=>n.x)),maxX=Math.max(...nodes.map(n=>n.x)),minY=Math.min(...nodes.map(n=>n.y)),maxY=Math.max(...nodes.map(n=>n.y));
 graphTransform={scale:1,x:0,y:0};graphData.bounds=nodes.length?{minX,maxX,minY,maxY}:{minX:-1,maxX:1,minY:-1,maxY:1};drawGraph();
}
function arrow(a,b,color,width,dashed=false){
 if(!a||!b)return;ctx.save();ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=width;ctx.setLineDash(dashed?[5,5]:[]);ctx.beginPath();ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y);ctx.stroke();ctx.setLineDash([]);
 const angle=Math.atan2(b.y-a.y,b.x-a.x),distance=Math.hypot(b.x-a.x,b.y-a.y),offset=Math.min(12,distance*.25),x=b.x-offset*Math.cos(angle),y=b.y-offset*Math.sin(angle),size=dashed?4:5;
 ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x-size*Math.cos(angle-.5),y-size*Math.sin(angle-.5));ctx.lineTo(x-size*Math.cos(angle+.5),y-size*Math.sin(angle+.5));ctx.closePath();ctx.fill();ctx.restore();
}
function drawGraph(){
 if(!graphData)return;const width=canvas.clientWidth,height=canvas.clientHeight,dpr=window.devicePixelRatio||1;
 if(!width||!height)return;canvas.width=width*dpr;canvas.height=height*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,width,height);
 const v=visibleGraph(),bounds=graphData.bounds||{minX:-1,maxX:1,minY:-1,maxY:1},base=Math.min((width-85)/Math.max(.15,bounds.maxX-bounds.minX),(height-85)/Math.max(.15,bounds.maxY-bounds.minY));
 const midX=(bounds.maxX+bounds.minX)/2,midY=(bounds.maxY+bounds.minY)/2;
 graphScreen=graphData.nodes.map(n=>({x:width/2+(n.x-midX)*base*graphTransform.scale+graphTransform.x,y:height/2+(n.y-midY)*base*graphTransform.scale+graphTransform.y}));
 const edges=gx('graph-scope').value==='full'?graphData.edges:[...v.shownLinks.values()];
 ctx.strokeStyle=gx('graph-scope').value==='full'?'rgba(105,126,108,.12)':'rgba(105,126,108,.24)';ctx.lineWidth=.65;ctx.beginPath();
 for(const [a,b] of edges){if(!v.visible.has(a)||!v.visible.has(b))continue;ctx.moveTo(graphScreen[a].x,graphScreen[a].y);ctx.lineTo(graphScreen[b].x,graphScreen[b].y)}ctx.stroke();
 for(const a of graphData.acquisitions){if(a.query>graphQuery)continue;arrow(graphScreen[a.parent],graphScreen[a.node],'rgba(37,115,90,.8)',1.9);if(gx('graph-order').checked)arrow(graphScreen[a.previous],graphScreen[a.node],'rgba(180,107,55,.75)',1.25,true)}
 const ordered=graphData.nodes.filter(n=>v.visible.has(n.index)).sort((a,b)=>Number(v.acquired.has(a.index))-Number(v.acquired.has(b.index)));
 for(const node of ordered){const p=graphScreen[node.index],observed=v.acquired.get(node.index),isCurrent=observed?.order===graphQuery;
  ctx.fillStyle=observed?(isCurrent?graphColors.current:graphColors.acquired):v.candidates.has(node.index)?graphColors.candidate:v.offered.has(node.index)?graphColors.offered:graphColors.gray;
  const radius=observed?5.5:v.candidates.has(node.index)?4.8:v.offered.has(node.index)?3.4:2.1;ctx.beginPath();
  if(observed?.order===0){ctx.moveTo(p.x,p.y-7);ctx.lineTo(p.x+7,p.y);ctx.lineTo(p.x,p.y+7);ctx.lineTo(p.x-7,p.y);ctx.closePath()}else ctx.arc(p.x,p.y,radius,0,2*Math.PI);ctx.fill();
  if(isCurrent||node.index===graphPicked){ctx.beginPath();ctx.arc(p.x,p.y,radius+3,0,2*Math.PI);ctx.strokeStyle=isCurrent?graphColors.current:'#576e95';ctx.lineWidth=1.5;ctx.stroke()}
 }
 // Place order labels without overlaps; leader lines retain the true node positions.
 const labels=[],acquiredPositions=[...v.acquired.keys()].map(i=>graphScreen[i]);
 ctx.font='600 11px -apple-system, sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
 for(const [index,n] of [...v.acquired].sort((a,b)=>Number(b[1].order===graphQuery)-Number(a[1].order===graphQuery))){
  const p=graphScreen[index],w=ctx.measureText(String(n.order)).width+6,h=15;let label=null;
  for(const radius of [13,24,36,48,62,78]){for(const angle of [-Math.PI/2,0,Math.PI/2,Math.PI,-Math.PI/4,Math.PI/4,3*Math.PI/4,-3*Math.PI/4]){
   const x=p.x+radius*Math.cos(angle),y=p.y+radius*Math.sin(angle),box={x,y,w,h};
   if(x-w/2<2||x+w/2>width-2||y-h/2<2||y+h/2>height-2)continue;
   if(labels.some(a=>Math.abs(a.x-x)<(a.w+w)/2+2&&Math.abs(a.y-y)<(a.h+h)/2+2))continue;
   if(acquiredPositions.some(a=>Math.abs(a.x-x)<w/2+6&&Math.abs(a.y-y)<h/2+6))continue;
   label=box;break;
  }if(label)break}
  if(!label)label={x:p.x,y:p.y-13,w,h};labels.push(label);
  if(Math.hypot(label.x-p.x,label.y-p.y)>18){ctx.strokeStyle='rgba(41,76,59,.35)';ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(p.x,p.y);ctx.lineTo(label.x,label.y);ctx.stroke()}
  ctx.fillStyle='rgba(255,255,255,.9)';ctx.fillRect(label.x-w/2,label.y-h/2,w,h);ctx.fillStyle='#294c3b';ctx.fillText(String(n.order),label.x,label.y);
 }
 gx('graph-step').value=graphQuery;gx('graph-query').textContent=graphQuery;gx('graph-progress').textContent=`${v.acquired.size} acquired · ${v.candidates.size} candidates in this menu · ${v.offered.size} offered so far`;
 const a=graphData.acquisitions.find(a=>a.query===graphQuery),parentOrder=a?v.acquired.get(a.parent)?.order:null;
 gx('graph-path-note').textContent=a?`Selection ${a.query} used the displayed parent link from compound ${parentOrder}. ${a.parent===a.previous?'Its parent was the most recently acquired compound.':'This returns to an earlier measured parent; the dashed line records the change in selection order.'}`:v.f?'Compound 0 is the free starting point. The amber nodes are the first offered menu.':'This episode has not started. The stored compound graph is shown without a traversal.';
 canvas.setAttribute('aria-label',`${names[current()?.environment]||'Compound'} graph, query ${graphQuery}, ${v.acquired.size} acquired compounds and ${v.candidates.size} offered candidates. Numbered nodes show selection order.`);
 drawGraphInspector();
}
function drawGraphInspector(){
 const v=visibleGraph();const index=graphPicked??v.f?.observed.at(-1)?.node;if(index==null){gx('graph-node-title').textContent='Click a compound';gx('graph-node-details').textContent='Inspect its structure and whether it was offered or measured.';gx('graph-node-image').hidden=true;gx('graph-to-transcript').hidden=true;return}
 const node=graphData.nodes[index],observed=v.acquired.get(index),candidate=v.f?.candidates.find(c=>c.node===index);
 gx('graph-node-title').textContent=observed?'Acquired compound '+observed.order:candidate?'Current candidate':v.offered.has(index)?'Previously offered':'Not yet offered';
 const degree=graphData.edges.reduce((n,e)=>n+Number(e[0]===index||e[1]===index),0);
 gx('graph-node-details').textContent=(observed?measurementText(observed.measurement):'No assay result revealed at this query.')+` · ${degree} full-graph neighbors`;
 gx('graph-node-smiles').textContent=node.smiles;
 const imageURL='/api/graph/structure?'+new URLSearchParams({run:selectedRun,episode:selected,policy:graphPolicy(),node:String(index)});
 if(gx('graph-node-image').getAttribute('src')!==imageURL)gx('graph-node-image').src=imageURL;gx('graph-node-image').hidden=false;
 gx('graph-to-transcript').hidden=!observed||observed.order===0;gx('graph-to-transcript').dataset.step=observed?.order-1;
 gx('graph-selection-list').innerHTML=(v.f?.observed||[]).map((n,i)=>`<button class="graph-order-chip ${index===n.node?'active':''}" data-node="${n.node}" aria-label="Inspect acquired compound ${i}">${i}</button>`).join('');
 for(const button of gx('graph-selection-list').children)button.onclick=()=>{graphPicked=Number(button.dataset.node);drawGraph()};
}
function setGraphQuery(query){stopGraphPlay();graphTouched=true;graphQuery=query;graphPicked=null;drawGraph()}
gx('graph-environment').onchange=e=>choose(e.target.value);gx('graph-policy').onchange=()=>loadGraph(true);gx('graph-scope').onchange=fitGraph;gx('graph-order').onchange=drawGraph;
gx('graph-step').oninput=e=>setGraphQuery(Number(e.target.value));gx('graph-fit').onclick=fitGraph;
gx('graph-zoom-in').onclick=()=>{graphTransform.scale=Math.min(12,graphTransform.scale*1.3);drawGraph()};gx('graph-zoom-out').onclick=()=>{graphTransform.scale=Math.max(.3,graphTransform.scale/1.3);drawGraph()};
gx('graph-play').onclick=()=>{if(graphTimer){stopGraphPlay();return}const last=graphData?.frames.at(-1)?.query||0;if(!last)return;if(graphQuery===last)graphQuery=0;graphTouched=true;graphPicked=null;gx('graph-play').textContent='Pause';drawGraph();graphTimer=setInterval(()=>{if(graphQuery>=last){stopGraphPlay();return}graphQuery++;drawGraph()},850)};
gx('graph-to-transcript').onclick=()=>{if(transcriptPolicy()!==graphPolicy()){transcriptData=null;transcriptRevision='';transcriptRequest++}tx('transcript-policy').value=graphPolicy();selectTranscriptStep(Number(gx('graph-to-transcript').dataset.step));gx('transcript').scrollIntoView({behavior:'smooth',block:'start'})};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);graphDrag={x:e.offsetX,y:e.offsetY,startX:e.offsetX,startY:e.offsetY,moved:false}};
canvas.onpointermove=e=>{if(!graphDrag)return;const dx=e.offsetX-graphDrag.x,dy=e.offsetY-graphDrag.y;if(Math.hypot(e.offsetX-graphDrag.startX,e.offsetY-graphDrag.startY)>4)graphDrag.moved=true;if(graphDrag.moved){graphTransform.x+=dx;graphTransform.y+=dy;drawGraph()}graphDrag.x=e.offsetX;graphDrag.y=e.offsetY};
canvas.onpointerup=e=>{if(!graphDrag)return;if(!graphDrag.moved&&graphData){const v=visibleGraph();let best=null,distance=12;for(const n of graphData.nodes){if(!v.visible.has(n.index))continue;const p=graphScreen[n.index],d=Math.hypot(p.x-e.offsetX,p.y-e.offsetY);if(d<distance){best=n.index;distance=d}}if(best!==null){graphPicked=best;drawGraph()}}graphDrag=null};canvas.onpointercancel=()=>{graphDrag=null};
canvas.addEventListener('wheel',e=>{e.preventDefault();const before=graphTransform.scale;graphTransform.scale=Math.max(.3,Math.min(12,before*Math.exp(-e.deltaY*.002)));const ratio=graphTransform.scale/before;graphTransform.x=e.offsetX-canvas.clientWidth/2-(e.offsetX-canvas.clientWidth/2-graphTransform.x)*ratio;graphTransform.y=e.offsetY-canvas.clientHeight/2-(e.offsetY-canvas.clientHeight/2-graphTransform.y)*ratio;drawGraph()},{passive:false});
new ResizeObserver(()=>drawGraph()).observe(canvas);
window.addEventListener('resultsupdated',()=>loadGraph());window.addEventListener('benchmarkchange',()=>{stopGraphPlay();graphRequest++;graphKey='';graphRevision='';graphData=null;gx('graph-empty').hidden=false;gx('graph-empty').textContent='Loading selected run…'});
loadGraph();
