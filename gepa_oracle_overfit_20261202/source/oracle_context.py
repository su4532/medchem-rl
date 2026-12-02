"""Complete privileged training-pool context; never added to policy messages."""
import math
from common import ROOT, load_panel, read
from environment import Episode
from prepare import elites


def oracle_context():
    rows, pools = load_panel()
    splits = read(ROOT/'panel/splits.json')
    assert len(splits['train']) == 1
    eid = splits['train'][0]
    row, data = rows[eid], pools[eid]
    ep = Episode(row, data)
    elite = elites(data)
    best = max(ep.nodes[n]['measurement']['p_activity'] for n in elite)
    compounds = [dict(compound_id=ep.to_id[n['id']], smiles=n['smiles'],
                      measurement=n['measurement'], exact_elite=n['id'] in elite)
                 for n in sorted(data['nodes'], key=lambda n: ep.to_id[n['id']])]
    edges = sorted({tuple(sorted((ep.to_id[a], ep.to_id[b])))
                    for a, neighbors in ep.adj.items() for b in neighbors})
    return dict(
        visibility='PRIVILEGED TEACHER ONLY: all records from one training environment; no held-out pool labels',
        environment_id=eid, target=row['target'], public_assay_context=row['public_context'],
        start_compound_id=ep.to_id[row['start_id']], total_budget=row['total_budget'],
        additional_budget=row['additional_budget'], compound_count=len(compounds),
        best_exact_p_activity=best, elite_threshold=best-math.log10(3), tolerance=1e-10,
        elite_rule='Finite exact pActivity >= best exact pActivity - log10(3) - 1e-10; censored bounds are not exact labels',
        elite_compound_ids=sorted(ep.to_id[n] for n in elite), compounds=compounds,
        graph_semantics='Each undirected edge is one edit. Choose an already measured anchor and exact shortest-path distance 1, 2 or 3, then assay one displayed unmeasured endpoint. Displaying does not measure or unlock.',
        undirected_edges=edges,
    )
