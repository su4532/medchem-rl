"""Replay archived TTK selections on the frozen graph; no model calls."""
from pathlib import Path
import hashlib
import hmac
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np

from numeric_tool_protocol import numeric_mapping

HERE = Path(__file__).resolve().parent
OUT = HERE / 'trajectory-trace-ttk-20261116'
EID = 'bindingdb_patents_14b3d1aef11e2dac__b0ef757cd1fa'
LABELS = {
    'astra-low': 'Astra low · run 1', 'astra-low-repeat2': 'Astra low · run 2',
    'astra-medium': 'Astra medium · run 1', 'astra-medium-repeat2': 'Astra medium · run 2',
    'astra-high': 'Astra high · run 1', 'astra-high-repeat2': 'Astra high · run 2',
    'luna-high-corrections': 'Luna high · run 1',
}


def read(p):
    return json.loads(Path(p).read_text())


def build():
    source = HERE / 'trajectory-divergence-20261116/trajectories.json'
    trajectories = read(source)[EID]
    manifest = read(HERE / 'luna-retry-high-20261116/manifest.private.json')['environments'][EID]
    env_path = Path(manifest['path'])
    assert hashlib.sha256(env_path.read_bytes()).hexdigest() == manifest['sha256']
    env = read(env_path)
    aliases = {n['id']: 'C_' + hmac.new(manifest['id_key'].encode(), n['smiles'].encode(),
               hashlib.sha256).hexdigest()[:20] for n in env['nodes']}
    numbers = numeric_mapping(EID, manifest['id_key'], aliases.values())
    ids = {node: numbers[alias] for node, alias in aliases.items()}
    g = nx.Graph()
    g.add_nodes_from(ids.values())
    g.add_edges_from((ids[e['source']], ids[e['target']]) for e in env['edges'])
    assert nx.is_connected(g)
    pos = nx.spring_layout(g, seed=20261116, iterations=600, k=.23)
    # Preserve one fixed layout across all runs and all replay frames.
    xx = np.array(list(pos.values()))
    lo, hi = xx.min(axis=0), xx.max(axis=0)
    pos = {i: ((v-lo)/(hi-lo)).tolist() for i,v in pos.items()}
    nodes = []
    for n in env['nodes']:
        m = n['measurement']
        exact = m['p_activity'] if m['relation']=='=' else None
        nodes.append(dict(id=ids[n['id']], x=round(pos[ids[n['id']]][0],5),
                          y=round(pos[ids[n['id']]][1],5), p=exact,
                          nm=10**(9-exact) if exact is not None else None,
                          relation=m['relation'], result=(
                              '' if exact is not None else {'<':'>','<=':'≥','>':'<','>=':'≤'}[m['relation']]
                              )+f"{10**(9-(exact if exact is not None else (m['p_activity_upper'] if m['p_activity_upper'] is not None else m['p_activity_lower']))):.5g} nM"))
    assert max(n['p'] for n in nodes if n['p'] is not None) == 9
    by_number = {n['id']:n for n in nodes}
    runs = []
    for key,label in LABELS.items():
        t = trajectories[key]
        assert hashlib.sha256(Path(t['evaluation']).read_bytes()).hexdigest() == t['evaluation_sha256']
        measured = []
        rows = []
        unlocked = set()
        for row in t['rows']:
            i = row['id']
            assert ids[row['opaque_id']] == i
            parents = [r['id'] for r in measured if g.has_edge(r['id'], i)]
            assert not measured or parents, (key,row)
            frontier = set().union(*(set(g.neighbors(r['id'])) for r in measured)) if measured else set()
            frontier.difference_update(r['id'] for r in measured)
            assert not measured or i in frontier
            rows.append(dict(assay=row['assay'],id=i,p=row['p_activity'],best=row['best_so_far'],
                nm=by_number[i]['nm'], result=by_number[i]['result'], rationale=row['rationale'] or 'Free starting compound.',
                prior_neighbor_ids=parents, adjacent_to_previous=bool(measured and g.has_edge(measured[-1]['id'],i))))
            measured.append(row)
        best_at = next(r['assay'] for r in rows if r['id']==74)
        unlock = next(r for r in rows if g.has_edge(r['id'],74))
        runs.append(dict(key=key,label=label,rows=rows,stop=t['stop_rationale'],
            n=len(rows)-1,best_at=best_at,available_after=unlock['assay'],unlocked_by=unlock['id'],
            other_assays_after_available=best_at-unlock['assay']-1,
            net_reward=t['metrics'].get('net_reward'),evaluation=t['evaluation']))
    data = dict(environment=EID,target='TTK / MPS1',nodes=nodes,edges=list(g.edges()),runs=runs,
        start=79,best=74,environment_path=str(env_path),environment_sha256=manifest['sha256'],
        definitions=dict(selection='Actual chronological paid assays; step 0 is the free starter.',
            graph='Undirected edges are allowed structural edits. Consecutive selections need not share an edge.',
            availability='A choice becomes available after any measured graph neighbor. All rows verified against this rule.',
            best='ID 74 is the unique archived maximum (1 nM); this is evaluator hindsight.',
            scope='Six Astra runs and the one completed Luna run under the current protocol for this environment.'))
    assert sum(n['p']==9 for n in nodes)==1
    OUT.mkdir(exist_ok=True)
    (OUT/'trace-data.json').write_text(json.dumps(data,indent=2)+'\n')
    with (OUT/'selection-traces.txt').open('w') as f:
        for run in runs:
            f.write(f"\n{run['label']}\n")
            f.write(f"ID 74 available after assay {run['available_after']} (ID {run['unlocked_by']}); selected at {run['best_at']}; stopped at {run['n']}.\n")
            for row in run['rows']:
                f.write(f"{row['assay']:02d}: ID {row['id']}; {row['result']}; available via previously measured IDs {row['prior_neighbor_ids']}\n{row['rationale']}\n")
            f.write('STOP: '+run['stop']+'\n')
    return data,g,pos


def plot(data,g,pos):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#19283a',
        'axes.labelcolor':'#19283a','xtick.color':'#526177','ytick.color':'#526177',
        'axes.spines.top':False,'axes.spines.right':False})
    runs=data['runs']; colors=['#517cba','#517cba','#2e927e','#2e927e','#6b59a3','#6b59a3','#d66b27']
    fig=plt.figure(figsize=(21,10),facecolor='white')
    fig.text(.04,.947,'TTK: seven actual selection sequences',fontsize=25,weight='bold')
    fig.text(.04,.908,'Six Astra runs share the opening 7 → 91 → 77; Luna starts at 77 and explores another branch.',fontsize=13,color='#526177')
    ax=fig.add_axes([.145,.39,.82,.46]);ax.set_xlim(-.65,42.3);ax.set_ylim(-.65,6.65);ax.invert_yaxis()
    ax.set_xticks(range(0,42,5));ax.xaxis.tick_top();ax.xaxis.set_label_position('top');ax.set_xlabel('Assay number · 0 is the free starting compound',labelpad=12)
    ax.set_yticks(range(7));ax.set_yticklabels([r['label'] for r in runs]);ax.tick_params(axis='both',length=0)
    for s in ax.spines.values():s.set_visible(False)
    for j,(run,color) in enumerate(zip(runs,colors)):
        # Pale span identifies decisions when 74 was available but still untested.
        ax.add_patch(FancyBboxPatch((run['available_after']+.5,j-.39),run['best_at']-run['available_after'],.78,
                    boxstyle='round,pad=0.02',facecolor='#fff1c8',edgecolor='none',zorder=0))
        ax.plot([0,run['n']],[j,j],color=color,alpha=.4,lw=1.3,zorder=1)
        for row in run['rows']:
            i=row['assay'];best=row['id']==74
            fill=color if best else ('#e3e7ed' if i==0 else 'white')
            ax.scatter(i,j,s=440 if best else 330,marker='s',c=fill,edgecolors=color if i else '#9aa7b5',linewidths=1.1,zorder=2)
            ax.text(i,j,str(row['id']),ha='center',va='center',fontsize=8.5,color='white' if best else '#19283a',weight='bold' if best else 'normal',zorder=3)
        ax.text(run['n']+.65,j,'STOP',fontsize=8.5,va='center',color=color)
    fig.text(.145,.347,'Numbers inside squares = compound IDs. Filled square = best compound 74 (1 nM). Yellow span = 74 already available.',fontsize=11,color='#526177')
    bx=fig.add_axes([.145,.09,.50,.20]);bx.set_xlim(0,42);bx.set_ylim(6.7,9.15)
    for i,(run,c) in enumerate(zip(runs,colors)):
        bx.step([r['assay'] for r in run['rows']],[r['best'] for r in run['rows']],where='post',color=c,
                lw=1.7,ls='--' if 'repeat2' in run['key'] else '-',alpha=.9)
        bx.scatter(run['n'],9,s=25,c=c,marker='s',zorder=4)
    bx.set_xlabel('Paid assays');bx.set_ylabel('Best exact pActivity');bx.grid(alpha=.12)
    bx.set_title('Potency discovered along each sequence',loc='left',fontsize=12,pad=12)
    fig.text(.70,.278,'Compound 74: available → tested → stop',fontsize=12,weight='bold')
    for i,(run,c) in enumerate(zip(runs,colors)):
        fig.text(.70,.25-i*.024,run['label'],fontsize=10,color=c)
        fig.text(.855,.25-i*.024,f"{run['available_after']:2d}  →  {run['best_at']:2d}  →  {run['n']:2d}",fontsize=10,family='DejaVu Sans Mono')
    fig.text(.04,.025,'153 compounds · 3,208 structural-edit edges · no reference ligands · Luna has correction attempts. Selection order is not necessarily a walk along graph edges.',fontsize=10,color='#526177')
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'ttk-all-selection-sequences.{ext}',dpi=180)
    plt.close(fig)
    # Identical spatial layout; arrows encode assay order, not chemical edges.
    fig,axes=plt.subplots(2,4,figsize=(18,10),facecolor='white')
    fig.subplots_adjust(left=.025,right=.975,top=.86,bottom=.10,wspace=.10,hspace=.22)
    fig.suptitle('TTK: each trajectory on the same compound graph',fontsize=22,x=.04,ha='left',y=.96,weight='bold')
    fig.text(.04,.91,'Gray lines: allowed structural edits. Colored arrows: successive assays, which can return to an earlier branch.',fontsize=11,color='#526177')
    for ax,run,c in zip(axes.flat,runs,colors):
        nx.draw_networkx_edges(g,pos,ax=ax,edge_color='#6b7786',width=.28,alpha=.07)
        nx.draw_networkx_nodes(g,pos,ax=ax,node_size=12,node_color='#d7dde5',linewidths=0)
        seq=[r['id'] for r in run['rows']]
        for a,b in zip(seq,seq[1:]):
            ax.annotate('',xy=pos[b],xytext=pos[a],arrowprops=dict(arrowstyle='-|>',color=c,lw=.75,alpha=.45,mutation_scale=6,shrinkA=3,shrinkB=3))
        nx.draw_networkx_nodes(g,pos,ax=ax,nodelist=seq,node_size=42,node_color=c,alpha=.85,edgecolors='white',linewidths=.4)
        for node,marker,label in [(79,'s','79 · start'),(74,'*',f"74 · assay {run['best_at']}")]:
            nx.draw_networkx_nodes(g,pos,ax=ax,nodelist=[node],node_size=155,node_shape=marker,node_color='#f2bf4c',edgecolors='#19283a',linewidths=.8)
            ax.annotate(label,pos[node],xytext=(7,7),textcoords='offset points',fontsize=8,weight='bold',bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=1))
        ax.set_title(run['label']+f" · {run['n']} assays",loc='left',fontsize=11,color=c,pad=8)
        ax.set_xlim(-.10,1.15);ax.set_ylim(-.12,1.12);ax.set_axis_off()
    ax=axes.flat[-1];ax.set_axis_off()
    ax.text(.02,.85,'All seven reach the same best compound',fontsize=11,weight='bold',va='top',transform=ax.transAxes)
    ax.text(.02,.73,'Astra tests 74 at assays 23–35.\nLuna tests it at assay 16.\n\nAstra had 74 available by assays 8–10.\nLuna unlocks it at assay 14.',fontsize=10.5,linespacing=1.6,va='top',transform=ax.transAxes)
    ax.text(.02,.23,'Use the interactive replay for one step\nat a time, IDs and recorded rationales.',fontsize=10,color='#526177',va='top',transform=ax.transAxes)
    fig.text(.04,.035,'Positions reflect graph connectivity, not a physical binding geometry. Complete archived graph shown for analysis; unknown assay results were hidden from the models.',fontsize=10,color='#526177')
    for ext in ['png','pdf','svg']:fig.savefig(OUT/f'ttk-graph-paths.{ext}',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    d,g,pos=build();plot(d,g,pos)
    print(json.dumps([{k:r[k] for k in ['label','n','best_at','available_after','unlocked_by','other_assays_after_available']} for r in d['runs']],indent=2))
