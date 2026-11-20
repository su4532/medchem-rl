"""Read-only starting-node diagnostics and an EGFR potency graph figure."""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import networkx as nx
import numpy as np

from benchmark import digest
from cost005_tool_protocol import CleanContextEpisode
from hit_start_prepare import eligible_nodes

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'output/egfr-graph-20261116'
EID = 'bindingdb_patents_058ef0d11afaca9f__65dd36192ebb'


def graph(data):
    g = nx.Graph()
    g.add_nodes_from(n['id'] for n in data['nodes'])
    g.add_edges_from((e['source'], e['target']) for e in data['edges'])
    assert nx.is_connected(g)
    return g


def analyze():
    rows = json.loads((HERE/'cost005-numeric-20261116/manifest.private.json').read_text())['environments']
    new = json.loads((HERE/'hit-start-10um-20261116/manifest.private.json').read_text())['environments']
    review = {}
    coverage = {str(c): dict(exact=set(), censored=set()) for c in (1, 3, 10)}
    for eid, row in rows.items():
        assert digest(row['path']) == row['sha256']
        data = json.loads(Path(row['path']).read_text())
        nodes = {n['id']: n for n in data['nodes']}
        g = graph(data)
        assert row['diameter_is_exact']
        diameter = row['diameter']
        eccentricities = {}
        def position(node):
            if node not in eccentricities:
                eccentricities[node] = max(nx.single_source_shortest_path_length(g, node).values())
            return dict(id=node, degree=g.degree(node), eccentricity=eccentricities[node],
                        peripheral=eccentricities[node] == diameter)
        exact = [n for n in data['nodes'] if n['measurement'].get('p_activity') is not None]
        weakest_p = min(n['measurement']['p_activity'] for n in exact)
        weakest = [position(n['id']) for n in exact if n['measurement']['p_activity'] == weakest_p]
        eligible = [position(n['id']) for n in eligible_nodes(data)]
        censored = []
        for node in data['nodes']:
            m = node['measurement']; value = m.get('p_activity'); upper = m.get('p_activity_upper')
            proven = []
            for cutoff in (1, 3, 10):
                limit = 6-math.log10(cutoff)
                if value is not None and value <= limit + 1e-12:
                    coverage[str(cutoff)]['exact'].add(eid)
                elif value is None and upper is not None and upper <= limit + 1e-12:
                    coverage[str(cutoff)]['censored'].add(eid)
                    proven.append(cutoff)
            if proven:
                censored.append(dict(position(node['id']), proven_cutoffs_uM=proven,
                    p_activity_upper=upper, upper_strict=m.get('p_activity_upper_strict', False)))
        review[eid] = dict(target=row['target_overlay']['adjudicated_target'], diameter=diameter,
            selected_start=position(new[eid]['start_id']) if eid in new else None,
            weakest_exact=weakest, exact_3_to_30uM=eligible,
            censored_proving_weakness_cutoff=censored)
    selected = [r['selected_start'] for r in review.values() if r['selected_start']]
    eligible = [n for r in review.values() for n in r['exact_3_to_30uM']]
    summary = dict(peripheral_definition='Eccentricity equals the exact graph diameter; distances count allowed structural-edit edges.',
        selected_starts=dict(total=len(selected), peripheral=sum(n['peripheral'] for n in selected),
                            median_degree=statistics.median(n['degree'] for n in selected)),
        eligible_exact_3_to_30uM=dict(total=len(eligible), peripheral=sum(n['peripheral'] for n in eligible)),
        weakest_exact_compound_peripheral_in_environments=sum(any(n['peripheral'] for n in r['weakest_exact']) for r in review.values()),
        cutoff_coverage={c: dict(exact_only=len(v['exact']), exact_or_proven_censored=len(v['exact']|v['censored']),
                               added_by_censoring=sorted(v['censored']-v['exact'])) for c, v in coverage.items()})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'start-topology-and-censoring.private.json').write_text(json.dumps(dict(summary=summary, environments=review), indent=2)+'\n')
    print(json.dumps(summary), flush=True)
    return rows[EID]


def draw(row):
    data = json.loads(Path(row['path']).read_text()); nodes = {n['id']: n for n in data['nodes']}
    g = graph(data); ecc = nx.eccentricity(g); diameter = max(ecc.values())
    potency = {n: 10**(9-nodes[n]['measurement']['p_activity']) for n in nodes}
    weakest = max(nodes, key=lambda n: potency[n]); best = min(nodes, key=lambda n: potency[n]); start = row['start_id']
    route = nx.shortest_path(g, weakest, best)
    ep = CleanContextEpisode(row)
    ids = {n: ep.numeric_by_opaque[ep.inner.menu._ids[n]] for n in nodes}
    report = dict(environment_id=EID, endpoint='EGFR exon19 del746-750 enzyme inhibition; IC50 in nM',
        environment_path=row['path'], environment_sha256=row['sha256'],
        source_patent=data['metadata']['source_metadata']['patent'],
        interpretation='Archived potency range and graph routes, not a historical optimization trajectory.',
        nodes=g.number_of_nodes(), edges=g.number_of_edges(), diameter=diameter,
        radius=min(ecc.values()), peripheral_nodes=sum(v == diameter for v in ecc.values()),
        weakest_to_best_fold=potency[weakest]/potency[best],
        weakest_to_best_delta_p_activity=math.log10(potency[weakest]/potency[best]),
        old_start_to_best_fold=potency[start]/potency[best],
        landmarks={name: dict(node_id=n, numeric_id=ids[n], IC50_nM=potency[n], degree=g.degree(n),
                              eccentricity=ecc[n], peripheral=ecc[n] == diameter)
                   for name, n in [('weakest', weakest), ('best', best), ('old_start', start)]},
        shortest_weakest_to_best_route=[dict(node_id=n, numeric_id=ids[n], IC50_nM=potency[n]) for n in route])
    (OUT/'egfr-graph-analysis.private.json').write_text(json.dumps(report, indent=2)+'\n')

    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.labelcolor':'#243043', 'text.color':'#182638'})
    fig = plt.figure(figsize=(15, 9), facecolor='#fafbfc')
    fig.text(.045, .946, 'EGFR: a potent series with 105-fold measured spread', fontsize=22, weight='bold')
    fig.text(.045, .907, 'Exon19 del746–750  •  220 compounds  •  4,032 structural-edit edges  •  graph diameter: 8 edits',
             fontsize=12, color='#526173')
    ax = fig.add_axes([.025,.18,.635,.68]); ax.set_facecolor('#fafbfc'); ax.set_axis_off()
    pos = nx.spring_layout(g, seed=20261116, k=.32, iterations=450)
    norm = LogNorm(vmin=min(potency.values()), vmax=max(potency.values())); cmap=plt.get_cmap('viridis_r')
    nx.draw_networkx_edges(g,pos,ax=ax,width=.45,edge_color='#728196',alpha=.075)
    nx.draw_networkx_edges(g,pos,ax=ax,edgelist=list(zip(route,route[1:])),width=2.1,edge_color='#dd6b34',alpha=.9)
    nx.draw_networkx_nodes(g,pos,ax=ax,nodelist=list(nodes),node_size=34,
        node_color=[cmap(norm(potency[n])) for n in nodes],edgecolors='white',linewidths=.35)
    settings=[(weakest,'o','#dc6b32', 'Weakest: 21 nM', (17,25)),
              (best,'*','#128373','Best: 0.2 nM', (17,-30)),
              (start,'s','#3568b8','Old start: 0.9 nM', (15,25))]
    for n,marker,color,label,offset in settings:
        nx.draw_networkx_nodes(g,pos,ax=ax,nodelist=[n],node_size=200 if marker=='*' else 115,
            node_shape=marker,node_color=[cmap(norm(potency[n]))],edgecolors=color,linewidths=2)
        ax.annotate(label+'\nID '+str(ids[n])+f' · {g.degree(n)} neighbors',pos[n],xytext=offset,
            textcoords='offset points',fontsize=10,weight='bold',color=color,
            bbox=dict(boxstyle='round,pad=.4',fc='white',ec=color,lw=.7,alpha=.96),
            arrowprops=dict(arrowstyle='-',color=color,lw=.8))
    ax.margins(.17)
    cax=fig.add_axes([.07,.145,.52,.018]);bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal')
    bar.set_ticks([.2,.5,1,2,5,10,21]);bar.set_ticklabels(['0.2','0.5','1','2','5','10','21'])
    bar.ax.minorticks_off();bar.set_label('IC₅₀ (nM), logarithmic color scale  ·  lower = more potent',labelpad=7)

    hist=fig.add_axes([.73,.60,.235,.23]);hist.set_facecolor('#fafbfc')
    hist.hist(list(potency.values()),bins=np.geomspace(.19,22,18),color='#728fbd',edgecolor='white',lw=.8)
    hist.set_xscale('log');hist.set_xlim(.17,26)
    hist.set_xticks([.2,1,5,21]);hist.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
    hist.set_xlabel('IC₅₀ (nM)');hist.set_ylabel('Compounds')
    hist.set_title('All 220 have exact measurements',loc='left',fontsize=12,weight='bold',pad=13)
    hist.grid(axis='y',alpha=.15);hist.set_axisbelow(True)
    fig.text(.73,.53,'Old start → best: 4.5-fold headroom',fontsize=12,color='#3568b8',weight='bold')

    path_ax=fig.add_axes([.73,.25,.235,.205]);path_ax.set_facecolor('#fafbfc')
    yy=[potency[n] for n in route]
    path_ax.plot(range(len(route)),yy,'o-',color='#dd6b34',lw=2,ms=6)
    path_ax.set_yscale('log');path_ax.set_ylim(.11,70)
    path_ax.set_yticks([.2,1,10]);path_ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'))
    path_ax.set_xticks(range(len(route)));path_ax.set_xlabel('Structural edits from weakest compound')
    path_ax.set_ylabel('IC₅₀ (nM)');path_ax.grid(axis='y',alpha=.15)
    path_ax.set_title('A shortest route to the best: 5 edits',loc='left',fontsize=12,weight='bold',pad=13)
    for i,value in enumerate(yy):
        path_ax.annotate(f'{value:g}',(i,value),xytext=(0,9),textcoords='offset points',ha='center',fontsize=10)
    fig.text(.73,.13,'Orange path is one allowed graph route.\nIt is not the order of experiments.',fontsize=10,color='#647184',linespacing=1.6)
    fig.text(.045,.045,'Each dot is an archived compound; each edge is an allowed structural edit. All potencies are shown for inspection.\n'
             'The graph does not establish the historical starting hit or experimental chronology. Source: US20250236608 / BindingDB.',
             fontsize=10,color='#647184',linespacing=1.6)
    for extension in ('png','svg'):
        fig.savefig(OUT/f'egfr-potency-graph.{extension}',dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)
    print(json.dumps(report),flush=True)


if __name__ == '__main__':
    draw(analyze())
