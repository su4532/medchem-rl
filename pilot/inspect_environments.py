"""Generate a self-contained curator dashboard; never use its embedded data as a policy observation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import networkx as nx
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D


def molecule_svg(smiles: str, width: int = 440, height: int = 260) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return '<svg xmlns="http://www.w3.org/2000/svg" width="440" height="260"><text x="16" y="40">Structure drawing unavailable</text></svg>'
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.drawOptions().clearBackground = False
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    return svg[svg.index("<svg"):]


def load_environment(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not all(key in data for key in ("environment_id", "nodes", "edges", "starts")):
        raise ValueError(f"Not a runtime environment: {path}")
    graph = nx.Graph()
    graph.add_nodes_from(node["id"] for node in data["nodes"])
    graph.add_edges_from((edge["source"], edge["target"]) for edge in data["edges"])
    positions = nx.spring_layout(graph, seed=20261021, iterations=120, scale=1)
    for node in data["nodes"]:
        node["drawing_svg"] = molecule_svg(node["smiles"])
        x, y = positions[node["id"]]
        node["position"] = [round(450 + float(x) * 360, 3), round(300 + float(y) * 240, 3)]
        node["degree"] = graph.degree[node["id"]]
    data["inspector"] = {
        "source_file": path.name,
        "components": nx.number_connected_components(graph),
        "layout": "NetworkX spring layout, seed 20261021, 120 iterations; coordinates are not molecular similarity distances.",
        "root_distances": {root: dict(nx.single_source_shortest_path_length(graph, root)) for root in data["starts"]},
        "root_depth": {root: max(nx.single_source_shortest_path_length(graph, root).values()) for root in data["starts"]},
    }
    core = data.get("series_core_smiles") or data.get("metadata", {}).get("series_core_smiles") or data.get("metadata", {}).get("core_smiles")
    variants = data.get("metadata", {}).get("series_audit", {}).get("labeled_core_variants", {})
    if not core and isinstance(variants, dict) and variants:
        core = next(iter(variants))
    if isinstance(core, str) and core:
        data["inspector"]["core_svg"] = molecule_svg(core)
    return data


def load_results(path: Path | None) -> list[dict]:
    if path is None or not path.exists():
        return []
    if path.is_dir():
        candidate = path / "summary.json"
        if candidate.exists():
            return json.loads(candidate.read_text())
        return []
    return json.loads(path.read_text())


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Measured medchem environments</title>
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#173039;background:#edf2f2;font-size:14px}*{box-sizing:border-box}body{margin:0}button,select,input{font:inherit}button,select{border:1px solid #c4d0d1;border-radius:7px;background:#fff;padding:8px 11px;color:inherit}button{cursor:pointer}button:hover{background:#edf5f5}button.active{background:#daf2ec;border-color:#297d69}header{background:#173b40;color:white;padding:26px 32px 22px}.eyebrow{font-size:11px;letter-spacing:2px;font-weight:700;text-transform:uppercase;color:#a0d8cf}h1{font-size:27px;line-height:1.2;margin:7px 0}header p{margin:8px 0 0;color:#cfdddd;max-width:1000px;line-height:1.5}main{max-width:1560px;margin:auto;padding:22px 26px 40px}.toolbar{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:16px}.toolbar label{display:flex;gap:8px;align-items:center}.toolbar select{max-width:520px}.reveal{margin-left:auto;font-weight:650;color:#8b5014}.reveal input{width:18px;height:18px;accent-color:#b65f16}.stats{display:grid;grid-template-columns:repeat(5,minmax(100px,1fr));gap:10px;margin-bottom:16px}.stat,.panel{border:1px solid #d4dfe0;background:#fff;border-radius:11px}.stat{padding:12px 16px}.stat strong{display:block;font-size:25px;line-height:1.2;font-weight:650}.stat span{font-size:11px;text-transform:uppercase;letter-spacing:.7px;color:#61777c;display:block;margin-top:6px}.grid{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(360px,1fr);gap:16px;align-items:start}.panel{overflow:hidden}.panel-head{padding:14px 17px;border-bottom:1px solid #e0e8e8;display:flex;align-items:center;gap:10px;justify-content:space-between}.panel-head h2{font-size:15px;margin:0}.panel-body{padding:16px 18px}.graph-area{position:relative;background:#fcfefe}.graph-area>svg{width:100%;height:540px;display:block;touch-action:none;cursor:grab}.graph-area>svg:active{cursor:grabbing}.graph-controls{position:absolute;left:12px;top:12px;display:flex;gap:5px}.graph-controls button{padding:5px 10px}.legend{padding:9px 16px;background:#f4f8f8;font-size:12px;color:#526b70;display:flex;gap:16px;flex-wrap:wrap}.legend i{display:inline-block;width:9px;height:9px;border-radius:50%;background:#388f95;margin-right:5px}.legend .selected{background:#e89c33}.legend .root{background:#173b40}.muted{color:#667d82;font-size:12px;line-height:1.5}.pill{display:inline-block;border-radius:20px;background:#e9f3f2;color:#326864;padding:3px 8px;font-size:11px;margin:0 4px 5px 0}.node-title{font-size:17px;font-weight:650;overflow-wrap:anywhere;margin:0 0 7px}.structure{display:flex;align-items:center;justify-content:center;min-height:230px;background:#fbfdfd;border-radius:7px;margin:8px 0}.structure svg{max-width:100%;height:auto}.section-label{font-size:11px;text-transform:uppercase;letter-spacing:.9px;font-weight:700;color:#5b7277;margin:19px 0 8px}.measurement{border:1px solid #d8e3e3;border-radius:7px;padding:13px;background:#f7faf9}.measurement strong{font-size:23px}.locked{color:#637b80;font-size:13px}.keyvalue{display:grid;grid-template-columns:125px 1fr;gap:7px 10px;font-size:12px;line-height:1.45;margin:0}.keyvalue dt{color:#61777c}.keyvalue dd{margin:0;overflow-wrap:anywhere}.node-links{display:flex;gap:7px;flex-wrap:wrap;margin-top:10px}a{color:#14736d;text-decoration:underline;text-underline-offset:2px}.neighbors{max-height:230px;overflow:auto}.neighbor{display:block;width:100%;text-align:left;padding:9px 10px;margin-bottom:5px;font-size:12px;overflow-wrap:anywhere}.neighbor small{display:block;color:#72888c;margin-top:4px}.edge-info{padding:10px;border:1px solid #d9e4e3;border-radius:7px;background:#f7faf9;max-height:240px;overflow:auto;font-size:12px}.edge-info pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11px/1.5 ui-monospace,monospace;margin:5px 0}.wide{margin-top:16px}.lower-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}.notice{background:#f8f3e9;border:1px solid #e8dcc6;color:#6f5b38;border-radius:7px;padding:11px 13px;line-height:1.5;font-size:12px}.empty{padding:30px;text-align:center;color:#61777c}.limits li{margin:0 0 8px;line-height:1.5}.limits{padding-left:20px;font-size:12px}.results table{border-collapse:collapse;width:100%;font-size:12px}.results th,.results td{padding:9px 8px;border-bottom:1px solid #e5eceb;text-align:right}.results th:first-child,.results td:first-child{text-align:left}.results svg{width:100%;height:auto;margin-bottom:8px}.subtitle{font-size:12px;color:#60777c;margin:6px 0 0}.core-drawing svg{max-width:100%;height:190px}.smiles{font:11px/1.5 ui-monospace,monospace;overflow-wrap:anywhere;color:#637c80;margin:8px 0 0}.footer{margin-top:18px;font-size:11px;line-height:1.6;color:#6f8285}.hidden{display:none!important}@media(max-width:1050px){.grid,.lower-grid{grid-template-columns:1fr}.graph-area>svg{height:480px}.reveal{margin-left:0}}@media(max-width:640px){header{padding:21px}main{padding:16px}.stats{grid-template-columns:repeat(3,1fr)}.toolbar select{max-width:100%}.toolbar label{width:100%}.graph-area>svg{height:400px}}
</style></head><body>
<header><div class="eyebrow">Experimental acquisition pilot</div><h1>Measured medchem environments</h1><p>Explore the chemical neighborhoods, inspect their source measurements, and examine how much room each starting point leaves for sequential decisions.</p></header>
<main>
<div class="toolbar"><label>Environment <select id="environment"></select></label><label>Start <select id="root"></select></label><label class="reveal"><input id="reveal" type="checkbox"> Reveal measurements</label></div>
<div class="stats" id="stats"></div>
<div class="grid">
<section class="panel"><div class="panel-head"><h2>Chemical edit graph</h2><span class="muted" id="graph-caption"></span></div><div class="graph-area"><svg id="graph" viewBox="0 0 900 600" role="img" aria-label="Interactive chemical edit graph"></svg><div class="graph-controls"><button id="zoom-in" title="Zoom in">+</button><button id="zoom-out" title="Zoom out">−</button><button id="fit">Fit</button></div></div><div class="legend"><span><i></i>Measured compound</span><span><i class="selected"></i>Selected compound</span><span><i class="root"></i>Starting compound</span></div><div class="panel-body"><div class="muted" id="depth-summary"></div><div class="notice" style="margin-top:12px">Curator view: this HTML contains the full measurement table. Hiding labels is a display aid, not a model evaluation boundary. Give models only runtime observation files.</div></div></section>
<section class="panel"><div class="panel-head"><h2>Compound inspector</h2><span id="selection-state" class="muted"></span></div><div class="panel-body" id="node-panel"></div></section>
</div>
<div class="lower-grid"><section class="panel"><div class="panel-head"><h2>Environment and evidence</h2></div><div class="panel-body" id="environment-details"></div></section><section class="panel"><div class="panel-head"><h2>Saved policy runs</h2><span class="muted">Measured reward</span></div><div class="panel-body results" id="results"></div></section></div>
<div class="footer">Standalone local artifact. No external scripts, fonts, analytics, or network requests are needed. Clickable provenance links open original sources. Graph coordinates show connectivity only; they are not a similarity embedding or a reconstructed synthesis history.</div>
</main>
<script id="embedded-data" type="application/json">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('embedded-data').textContent);
const $=id=>document.getElementById(id), NS='http://www.w3.org/2000/svg';
let env=null,nodes=new Map(),adj=new Map(),selected=null,root=null,edgeSelected=null,view=[0,0,900,600],drag=null;
const el=(tag,cls,text)=>{const x=document.createElement(tag);if(cls)x.className=cls;if(text!==undefined)x.textContent=String(text);return x};
const svgEl=(tag,attrs={})=>{const x=document.createElementNS(NS,tag);for(const [k,v]of Object.entries(attrs))x.setAttribute(k,String(v));return x};
const displayName=n=>n?.measurement?.source_compound_id||n?.id||'';
const fmt=x=>typeof x==='number'?Number(x.toFixed(3)).toString():x==null?'Not recorded':String(x);
const pretty=x=>typeof x==='object'?JSON.stringify(x,null,2):String(x);
function safeLink(url,label){try{const u=new URL(String(url));if(!['http:','https:'].includes(u.protocol))return null;const a=el('a',null,label||u.hostname);a.href=u.href;a.target='_blank';a.rel='noopener noreferrer';return a}catch{return null}}
function pairs(container,entries){const dl=el('dl','keyvalue');for(const[k,v]of entries){if(v===undefined||v===null||v==='')continue;dl.append(el('dt',null,k),el('dd',null,typeof v==='object'?pretty(v):v))}container.append(dl)}
function insertDrawing(container,svg){const doc=new DOMParser().parseFromString(svg,'image/svg+xml');const imported=document.importNode(doc.documentElement,true);if(imported.localName==='svg')container.append(imported)}
function selectedRootDistances(){return env.inspector.root_distances[root]||{}}
function measurementNumber(n){return n.measurement?.p_activity??null}
function loadEnv(index){env=DATA.environments[index];nodes=new Map(env.nodes.map(n=>[n.id,n]));adj=new Map(env.nodes.map(n=>[n.id,[]]));for(const e of env.edges){adj.get(e.source).push(e);adj.get(e.target).push(e)}$('root').replaceChildren();for(const id of env.starts){const o=el('option',null,displayName(nodes.get(id))+' · '+id.slice(-6));o.value=id;$('root').append(o)}root=env.starts[0];selected=root;edgeSelected=null;view=[0,0,900,600];renderAll()}
function renderStats(){const dist=selectedRootDistances(),values=Object.values(dist),max=values.length?Math.max(...values):0;const exact=env.nodes.filter(n=>measurementNumber(n)!==null).length;const specs=[[env.nodes.length,'Measured compounds'],[env.edges.length,'Allowed edits'],[values.length,'Reachable from start'],[max,'Deepest edit layer'],[exact,'Exact primary results']];$('stats').replaceChildren();for(const[v,k]of specs){const box=el('div','stat');box.append(el('strong',null,v),el('span',null,k));$('stats').append(box)}const layers={};for(const x of values)layers[x]=(layers[x]||0)+1;$('depth-summary').textContent='Compounds at successive edit distances: '+Object.entries(layers).map(([k,v])=>k+': '+v).join('  ·  ')+'. Depth counts structural graph edits, not historical design rounds.';$('graph-caption').textContent=env.inspector.components+' connected component'+(env.inspector.components===1?'':'s')}
function valueColor(v,min,max){if(v===null)return '#b2c0c2';const t=max===min?.5:Math.max(0,Math.min(1,(v-min)/(max-min)));return 'hsl('+(190-145*t)+', '+(35+30*t)+'%, '+(62-18*t)+'%)'}
function renderGraph(){const graph=$('graph');graph.replaceChildren();graph.setAttribute('viewBox',view.join(' '));const reveal=$('reveal').checked;const values=env.nodes.map(measurementNumber).filter(v=>v!==null),min=Math.min(...values),max=Math.max(...values);const neighborIds=new Set((adj.get(selected)||[]).map(e=>e.source===selected?e.target:e.source));for(const e of env.edges){const a=nodes.get(e.source).position,b=nodes.get(e.target).position,highlight=e.source===selected||e.target===selected;const line=svgEl('line',{x1:a[0],y1:a[1],x2:b[0],y2:b[1],stroke:highlight?'#79a6a2':'#dce5e5','stroke-width':highlight?2:1,opacity:highlight?1:.7});line.addEventListener('click',ev=>{ev.stopPropagation();edgeSelected=e;renderNode()});graph.append(line)}for(const n of env.nodes){const isRoot=n.id===root,isSelected=n.id===selected;const circle=svgEl('circle',{cx:n.position[0],cy:n.position[1],r:isSelected?9:isRoot?8:neighborIds.has(n.id)?5.8:4.8,fill:isSelected?'#e89c33':isRoot?'#173b40':reveal?valueColor(measurementNumber(n),min,max):'#388f95',stroke:isRoot?'#173b40':'#fff','stroke-width':isSelected?2.5:1,opacity:!selected||isSelected||isRoot||neighborIds.has(n.id)?1:.7,tabindex:0,role:'button','aria-label':'Inspect '+n.id});const title=svgEl('title');title.textContent=displayName(n)+' · '+n.id+(reveal?' · pActivity '+fmt(measurementNumber(n)):'')+' · '+n.degree+' neighbors';circle.append(title);const choose=ev=>{ev.stopPropagation();selected=n.id;edgeSelected=null;renderGraph();renderNode()};circle.addEventListener('click',choose);circle.addEventListener('keydown',ev=>{if(ev.key==='Enter')choose(ev)});graph.append(circle)}if(reveal){const label=svgEl('text',{x:view[0]+20*view[2]/900,y:view[1]+580*view[3]/600,fill:'#516e73','font-size':12*view[2]/900});label.textContent='Color: lower → higher pActivity ('+fmt(min)+' → '+fmt(max)+'). Orange = selected.';graph.append(label)}}
function sourceLinks(container,node){const links=el('div','node-links'),seen=new Set(),m=node.measurement||{};const candidates=[m.source_url,node.source_url,...(m.source_urls||[]),...(node.source_urls||[])];for(const row of (m.source_records||m.source_rows||m.provenance||[])){if(row&&typeof row==='object')candidates.push(row.source_url||row.url)}for(const url of candidates){if(!url||seen.has(url))continue;seen.add(url);const a=safeLink(url,seen.size===1?'Open original source':'Source '+seen.size);if(a)links.append(a)}if(links.children.length)container.append(links)}
function renderNode(){const n=nodes.get(selected),panel=$('node-panel');panel.replaceChildren();if(!n)return;const dist=selectedRootDistances()[n.id];$('selection-state').textContent=n.id===root?'Starting compound':'';panel.append(el('p','node-title',displayName(n)));const pills=el('div');for(const text of [(dist===undefined?'Unreachable':dist+' edits from start'),n.degree+' neighbors'])pills.append(el('span','pill',text));panel.append(pills);const drawing=el('div','structure');insertDrawing(drawing,n.drawing_svg);panel.append(drawing);const details=el('details');details.append(el('summary','muted','SMILES and source identifiers'));details.append(el('div','smiles',n.smiles));pairs(details,[['Graph ID',n.id],['Source IDs',n.source_ids||n.measurement?.source_compound_id]]);panel.append(details);panel.append(el('div','section-label','Primary experimental measurement'));const measure=el('div','measurement'),m=n.measurement||{};if($('reveal').checked){measure.append(el('strong',null,m.p_activity!=null?'pActivity '+fmt(m.p_activity):'Censored result'));pairs(measure,[['Endpoint',m.endpoint||env.metadata?.endpoint],['Original value',m.original_value],['Original unit',m.original_unit],['Original relation',m.source_records?.length===1?m.source_records[0].relation:undefined],['pActivity relation',m.relation],['pActivity lower',m.p_activity_lower],['pActivity upper',m.p_activity_upper],['Aggregation',m.aggregation||m.aggregation_method],['Replicates',m.replicate_count],['Compound ID',m.source_compound_id]]);const extra=el('details');extra.style.marginTop='10px';extra.append(el('summary','muted','Full measurement and provenance'));extra.append(el('pre','smiles',JSON.stringify(m,null,2)));measure.append(extra)}else{measure.append(el('div','locked','Measurements are hidden. Use “Reveal measurements” for curator inspection.'))}panel.append(measure);sourceLinks(panel,n);if($('reveal').checked&&n.additional_experimental_endpoints?.length){const extra=el('details');extra.style.marginTop='12px';extra.append(el('summary','muted','Additional measured endpoints'));extra.append(el('pre','smiles',JSON.stringify(n.additional_experimental_endpoints,null,2)));panel.append(extra)}if(edgeSelected){panel.append(el('div','section-label','Selected structural edit'));const box=el('div','edge-info');box.append(el('div',null,edgeSelected.source+' → '+edgeSelected.target));box.append(el('pre',null,JSON.stringify(edgeSelected.edit,null,2)));panel.append(box)}panel.append(el('div','section-label','One-jump neighbors'));const neighbors=el('div','neighbors');for(const edge of (adj.get(n.id)||[])){const other=edge.source===n.id?edge.target:edge.source,button=el('button','neighbor',displayName(nodes.get(other)));button.append(el('small',null,(edge.edit?.kind||edge.edit?.type||'Structural edit').replaceAll('_',' ')));button.addEventListener('click',()=>{edgeSelected=edge;selected=other;renderGraph();renderNode()});neighbors.append(button)}if(!neighbors.children.length)neighbors.append(el('div','muted','No allowed neighbors.'));panel.append(neighbors)}
function renderEnvironment(){const box=$('environment-details'),m=env.metadata||{};box.replaceChildren();pairs(box,[['Environment',env.environment_id],['Target',m.target],['Organism',m.organism],['Endpoint',m.endpoint],['Assay',m.assay_description||m.assay],['Chronology',m.chronology_status],['Source file',env.inspector.source_file]]);sourceLinks(box,{measurement:m});pairs(box,[['Shared core atoms',m.series_audit?.core_atoms],['Variable positions',m.series_audit?.variable_R_labels?.join(', ')],['Qualification',m.qualification],['Start policy',m.seed_policy]]);const limits=env.limitations||m.known_limitations||m.limitations||[];const always=['Edges represent allowed structural modifications, not verified one-step synthesis routes.','The historical compound pool and graph disclose where human chemists explored.','Graph distance and synthetic starts do not establish historical experiment order.'];box.append(el('div','section-label','Interpretation and limitations'));const list=el('ul','limits');for(const item of [...(Array.isArray(limits)?limits:[limits]),...always])if(item)list.append(el('li',null,typeof item==='object'?pretty(item):item));box.append(list);if(env.inspector.core_svg){box.append(el('div','section-label','Series core'));const c=el('div','core-drawing');insertDrawing(c,env.inspector.core_svg);box.append(c)}const detail=el('details');detail.append(el('summary','muted','Full environment metadata'));detail.append(el('pre','smiles',JSON.stringify(m,null,2)));box.append(detail)}
function renderResults(){
const box=$('results');box.replaceChildren();
const rows=DATA.results.filter(x=>x.environment_id===env.environment_id);
if(!$('reveal').checked){box.append(el('div','empty','Reveal measurements to inspect saved policy outcomes.'));return}
const matched=(DATA.comparison||[]).filter(x=>x.environment_id===env.environment_id);
if(matched.length){
box.append(el('div','section-label','Matched 20-query smoke test'));
box.append(el('p','muted','One frozen LLM episode and three baselines, all using seed 0 and the same starting compound. These results are independent of the Start selector above. Lower potency values are better.'));
const table=el('table'),head=el('tr');for(const name of ['Policy','Best '+(env.environment_id==='jak1'?'Ki (nM)':'IC50 (µM)'),'Regret (log10)'])head.append(el('th',null,name));table.append(head);
for(const r of matched){const tr=el('tr');const unitOffset=env.environment_id==='jak1'?9:6;for(const v of [r.policy==='frozen_llm_single_episode'?'Frozen LLM':r.policy,fmt(10**(unitOffset-r.best_p_activity)),fmt(r.reachable_simple_regret)])tr.append(el('td',null,v));table.append(tr)}box.append(table);
box.append(el('p','notice','One LLM episode per environment does not establish an advantage. The LLM ties degree selection on JAK1 and trails random/RF selection on Moonshot. No RL training was performed.'));
}
if(!rows.length){box.append(el('div','empty','No aggregate baseline results embedded.'));return}
box.append(el('div','section-label','Baseline averages across 10 seeds'));
const plot=svgEl('svg',{viewBox:'0 0 560 '+(rows.length*34+45),role:'img','aria-label':'Mean regret by policy and budget; lower is better'});
const max=Math.max(.01,...rows.map(r=>r.reachable_simple_regret_mean||0));
rows.forEach((r,i)=>{const y=12+i*34,label=svgEl('text',{x:0,y:y+17,'font-size':12,fill:'#536d73'});label.textContent=r.policy+' · '+r.budget+' queries';plot.append(label);plot.append(svgEl('rect',{x:165,y:y+3,width:330*Math.max(0,r.reachable_simple_regret_mean||0)/max,height:20,rx:3,fill:r.policy==='rf_ucb'?'#2b8a78':r.policy==='degree'?'#9caeaf':'#75a4b0'}));const value=svgEl('text',{x:505,y:y+18,'font-size':12,fill:'#23474d'});value.textContent=fmt(r.reachable_simple_regret_mean);plot.append(value)});box.append(plot);
box.append(el('p','muted','Bars show mean regret: best exact pActivity in the selected series minus best observed pActivity; lower is better. Bounds are never treated as exact values. Seeds are paired across policies and sample five declared starts. These development environments do not establish broad generalization.'));
const table=el('table'),head=el('tr');for(const name of ['Policy / budget','Runs','Best pActivity','Mean regret'])head.append(el('th',null,name));table.append(head);
for(const r of rows){const tr=el('tr');for(const v of [r.policy+' / '+r.budget,r.episodes,fmt(r.best_p_activity_mean),fmt(r.reachable_simple_regret_mean)])tr.append(el('td',null,v));table.append(tr)}box.append(table)
}
function renderAll(){renderStats();renderGraph();renderNode();renderEnvironment();renderResults()}
function zoom(factor){view=[view[0]+view[2]*(1-factor)/2,view[1]+view[3]*(1-factor)/2,view[2]*factor,view[3]*factor];renderGraph()}
$('environment').addEventListener('change',e=>loadEnv(Number(e.target.value)));$('root').addEventListener('change',e=>{root=e.target.value;selected=root;edgeSelected=null;renderAll()});$('reveal').addEventListener('change',()=>{renderGraph();renderNode();renderResults()});$('zoom-in').addEventListener('click',()=>zoom(.8));$('zoom-out').addEventListener('click',()=>zoom(1.25));$('fit').addEventListener('click',()=>{view=[0,0,900,600];renderGraph()});$('graph').addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY<0?.9:1.1)},{passive:false});$('graph').addEventListener('pointerdown',e=>{if(e.target.tagName==='circle')return;drag={x:e.clientX,y:e.clientY,view:[...view]};$('graph').setPointerCapture(e.pointerId)});$('graph').addEventListener('pointermove',e=>{if(!drag)return;const rect=$('graph').getBoundingClientRect();view=[drag.view[0]-(e.clientX-drag.x)/rect.width*drag.view[2],drag.view[1]-(e.clientY-drag.y)/rect.height*drag.view[3],drag.view[2],drag.view[3]];$('graph').setAttribute('viewBox',view.join(' '))});$('graph').addEventListener('pointerup',()=>drag=null);
for(const [i,e]of DATA.environments.entries()){const option=el('option',null,e.metadata?.title||e.environment_id);option.value=i;$('environment').append(option)}if(DATA.environments.length)loadEnv(0);else document.querySelector('main').replaceChildren(el('div','empty','No environment JSON files found.'));
</script></body></html>'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environments", type=Path, default=Path(__file__).parent / "environments")
    parser.add_argument("--results", type=Path, help="Baseline output directory or summary.json")
    parser.add_argument("--comparison", type=Path, default=Path(__file__).parent / "results" / "matched-comparison.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "inspect.html")
    args = parser.parse_args()
    paths = [path for path in sorted(args.environments.glob("*.json")) if not path.name.endswith(".audit.json")]
    data = {"environments": [load_environment(path) for path in paths], "results": load_results(args.results),
            "comparison": json.loads(args.comparison.read_text())["comparison"] if args.comparison.exists() else []}
    # Escape raw-text HTML delimiters in JSON; all source text is inserted using textContent.
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    output = TEMPLATE.replace("__DATA__", payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output)
    print(json.dumps({"output": str(args.output.resolve()), "environments": len(paths), "compounds": sum(len(item["nodes"]) for item in data["environments"]), "bytes": args.output.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
