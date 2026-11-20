"""Plot the frozen panel and scan assay-cost reward bounds without model calls.

Bounds are exact for a relaxed controller exposing every frontier neighbor.
The actual eight-candidate menus restrict that controller, so its minimum and
maximum enclose, but need not equal, attainable rewards in the benchmark.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

import networkx as nx
import numpy as np

from benchmark import digest, save
from run import load_manifest


def graph_bounds(graph, values, start, budget, costs):
    initial = values[start]
    assert initial is not None and nx.is_connected(graph)
    distances = nx.single_source_shortest_path_length(graph, start)
    exact = [(node, value) for node, value in values.items() if value is not None]
    # The least possible best-so-far value after N acquisitions is the first
    # potency threshold whose start-connected component contains N+1 nodes.
    # Censored nodes are included at the initial threshold: they incur assay
    # cost but never increase this benchmark's exact-value reward.
    levels = collections.defaultdict(list)
    for node, value in values.items():
        levels[max(initial, value) if value is not None else initial].append(node)
    union = nx.utils.UnionFind()
    active = set()
    floor = [None] * (budget + 1)
    next_n = 0
    for level in sorted(levels):
        for node in levels[level]:
            active.add(node)
            union[node]
            for neighbor in graph[node]:
                if neighbor in active:
                    union.union(node, neighbor)
        size = union.weights[union[start]] if start in active else 0
        while next_n <= budget and next_n < size:
            floor[next_n] = level - initial
            next_n += 1
    assert all(value is not None for value in floor)
    rows = []
    for cost in costs:
        lower, worst_n = min((gain - cost*n, n) for n, gain in enumerate(floor))
        # Reaching a node needs at least its shortest-path distance in assays.
        # Maximizing over all endpoints also accounts for better intermediates.
        upper, negative_n = max([(0.0, 0)] + [(value-initial-cost*distances[node], -distances[node])
                                             for node, value in exact if distances[node] <= budget])
        rows.append(dict(assay_cost=float(cost), worst_reward_lower_bound=float(lower),
                         best_reward_upper_bound=float(upper), reward_span=float(upper-lower),
                         relaxed_best_queries=-negative_n, relaxed_worst_queries=worst_n))
    break_even = max([0.0] + [(value-initial)/distances[node] for node, value in exact
                              if 0 < distances[node] <= budget])
    return rows, floor, break_even


def quantiles(values):
    a = np.asarray(values, dtype=float)
    return dict(zip(('min', 'p10', 'median', 'p90', 'max'), map(float, np.quantile(a, [0, .1, .5, .9, 1]))))


def analyze(root, budget=75, selected_cost=.01):
    manifest = load_manifest(root/'manifest.private.json')
    costs = sorted(set([0., .001, .0025, .005, .01, .02, .05, .1, selected_cost] + list(np.geomspace(.0001, .1, 61))))
    environments, scan = [], []
    for name, row in manifest['environments'].items():
        data = json.loads(Path(row['path']).read_text())
        if digest(row['path']) != row['sha256']:
            raise ValueError('Environment changed: '+name)
        graph = nx.Graph()
        graph.add_nodes_from(n['id'] for n in data['nodes'])
        graph.add_edges_from((e['source'], e['target']) for e in data['edges'])
        diameter = nx.diameter(graph, usebounds=True)
        if diameter != row['diameter']:
            raise ValueError('Diameter does not reproduce: '+name)
        values = {n['id']: n['measurement'].get('p_activity') for n in data['nodes']}
        exact = [v for v in values.values() if v is not None]
        bounds, floor, break_even = graph_bounds(graph, values, row['start_id'], budget, costs)
        selected = next(r for r in bounds if r['assay_cost'] == selected_cost)
        record = dict(environment=name, nodes=len(graph), exact_nodes=len(exact), diameter=diameter,
                      minimum_exact_pactivity=min(exact), maximum_exact_pactivity=max(exact),
                      initial_pactivity=values[row['start_id']], potency_span=max(exact)-min(exact),
                      gross_gain_ceiling=max(exact)-values[row['start_id']],
                      break_even_assay_cost=break_even,
                      **{k:v for k,v in selected.items() if k != 'assay_cost'})
        environments.append(record)
        scan.extend(dict(environment=name, **r) for r in bounds)
    aggregate = []
    for cost in costs:
        rows = [r for r in scan if r['assay_cost'] == cost]
        aggregate.append(dict(assay_cost=cost, full_budget_penalty=cost*budget,
                              worst_reward=quantiles([r['worst_reward_lower_bound'] for r in rows]),
                              best_reward=quantiles([r['best_reward_upper_bound'] for r in rows]),
                              reward_span=quantiles([r['reward_span'] for r in rows]),
                              immediate_stop_optimal_fraction=sum(r['best_reward_upper_bound'] <= 1e-12 for r in rows)/len(rows),
                              best_queries=quantiles([r['relaxed_best_queries'] for r in rows])))
    report = dict(manifest_sha256=digest(root/'manifest.private.json'), code_sha256=digest(__file__),
                  budget=budget, selected_assay_cost=selected_cost, environments=len(environments),
                  reward='best exact pActivity improvement from free initial compound - assay_cost * additional measurements',
                  qualification='Menu-relaxed graph bounds, not exact best/worst policies for the sampled eight-candidate menus. STOP at zero queries is allowed. Exact pActivity only; censored values do not increase reward.',
                  worst_bound_method='Threshold-induced start-connected component size gives minimum possible best potency at each query count; minimize improvement minus cost over 0..budget.',
                  best_bound_method='Maximize potency improvement minus cost times shortest-path distance over nodes reachable within budget, also allowing immediate STOP.',
                  summary={k:quantiles([r[k] for r in environments]) for k in ['nodes','diameter','potency_span','gross_gain_ceiling','break_even_assay_cost']},
                  selected_cost_bounds=next(r for r in aggregate if r['assay_cost']==selected_cost),
                  aggregate_scan=aggregate)
    out=root/'preflight';out.mkdir(exist_ok=True)
    save(out/'panel-and-reward-scan.json',report)
    for name, rows in [('environments.csv',environments),('reward-cost-scan.csv',scan)]:
        with (out/name).open('w') as f:
            writer=csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    plot(out,environments,aggregate,budget,selected_cost)
    print(json.dumps({k:report[k] for k in ['summary','selected_cost_bounds','qualification']}))
    return report


def plot(out, environments, aggregate, budget, cost):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white'})
    teal, blue, orange = '#167c80', '#4267a9', '#c77829'
    fig, axes=plt.subplots(1,3,figsize=(15,4.8))
    diameters=[r['diameter'] for r in environments]
    counts=collections.Counter(diameters)
    xs=range(min(diameters),max(diameters)+1)
    axes[0].bar(xs,[counts[x] for x in xs],color=teal,width=.75)
    for x in xs:
        if counts[x]:axes[0].text(x,counts[x]+.4,str(counts[x]),ha='center',fontsize=10)
    axes[0].set(title='Graph diameter',xlabel='Shortest-path diameter (edges)',ylabel='Environments',xticks=list(xs))
    for ax,key,title,color in [(axes[1],'potency_span','Best minus worst exact potency',blue),
                               (axes[2],'gross_gain_ceiling','Available improvement from the start',orange)]:
        vals=[r[key] for r in environments]
        ax.hist(vals,bins=12,color=color,edgecolor='white')
        med=float(np.median(vals));ax.axvline(med,color='#263238',ls='--',label=f'Median {med:.2f}')
        ax.set(title=title,xlabel='pActivity units',ylabel='Environments');ax.legend(frameon=False)
    fig.suptitle('Frozen 100-environment panel | 30,341 compounds',fontsize=16,fontweight='bold',y=1.02)
    fig.text(.5,-.025,'One pActivity unit is a tenfold concentration difference within an assay. Only exact values enter reward.',ha='center',fontsize=10,color='#48545e')
    fig.tight_layout();fig.savefig(out/'panel-distributions.png',dpi=180,bbox_inches='tight');fig.savefig(out/'panel-distributions.svg',bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    xs=np.array([r['assay_cost'] for r in aggregate])
    for key,label,color in [('best_reward','Best-case upper bound',teal),('worst_reward','Worst-case lower bound',orange)]:
        axes[0,0].plot(xs,[r[key]['median'] for r in aggregate],color=color,label=label)
        axes[0,0].fill_between(xs,[r[key]['p10'] for r in aggregate],[r[key]['p90'] for r in aggregate],color=color,alpha=.16)
    axes[0,0].set(title='Reward bounds as assay cost changes',ylabel='Net episode reward');axes[0,0].legend(frameon=False)
    key='reward_span'
    axes[0,1].plot(xs,[r[key]['median'] for r in aggregate],color=blue)
    axes[0,1].fill_between(xs,[r[key]['p10'] for r in aggregate],[r[key]['p90'] for r in aggregate],color=blue,alpha=.16)
    axes[0,1].set(title='Best-to-worst reward range',ylabel='Upper bound minus lower bound')
    axes[1,0].plot(xs,[100*r['immediate_stop_optimal_fraction'] for r in aggregate],color=teal)
    stop_max=max(10, 2+max(100*r['immediate_stop_optimal_fraction'] for r in aggregate))
    axes[1,0].set(title='Immediate STOP optimal even with full graph access',ylabel='Environments (%)',ylim=(0,stop_max))
    for ax in [axes[0,0],axes[0,1],axes[1,0]]:
        ax.set_xscale('symlog',linthresh=.001);ax.set_xlabel('Assay cost c (pActivity per measurement)')
        ax.set_xticks([0,.001,.005,.01,.02,.05,.1],labels=['0','.001','.005','.01','.02','.05','.1'])
        ax.set_xlim(-.00005,.11)
        ax.axvline(cost,color='#263238',ls='--',lw=1);ax.axhline(0,color='#aab1b5',lw=.7)
    ordered=sorted(environments,key=lambda r:r['best_reward_upper_bound'])
    ix=np.arange(1,len(ordered)+1)
    axes[1,1].vlines(ix,[r['worst_reward_lower_bound'] for r in ordered],[r['best_reward_upper_bound'] for r in ordered],color=blue,alpha=.55)
    axes[1,1].scatter(ix,[r['best_reward_upper_bound'] for r in ordered],color=teal,s=9,label='Best upper bound')
    axes[1,1].scatter(ix,[r['worst_reward_lower_bound'] for r in ordered],color=orange,s=9,label='Worst lower bound')
    axes[1,1].axhline(0,color='#263238',lw=.8)
    axes[1,1].set(title=f'All 100 environments at c = {cost:g}',xlabel='Environment rank by best-case bound',ylabel='Net episode reward');axes[1,1].legend(frameon=False)
    fig.suptitle(f'Reward scaling scan | R = best potency gain − c × assays | cap {budget}',fontsize=16,fontweight='bold')
    fig.text(.5,.015,'Lines: environment medians; shading: 10th–90th percentiles. Dashed line: selected cost.\nBounds allow every frontier neighbor; sampled eight-candidate menus can narrow the attainable range.',ha='center',fontsize=10,color='#48545e')
    fig.tight_layout(rect=[0,.06,1,.96]);fig.savefig(out/'reward-scaling-scan.png',dpi=180);fig.savefig(out/'reward-scaling-scan.svg');plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--budget',type=int,default=75);p.add_argument('--assay-cost',type=float,default=.01)
    a=p.parse_args();analyze(a.root.resolve(),a.budget,a.assay_cost)
