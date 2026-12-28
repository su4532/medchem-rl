"""Freeze an auditable human-target panel for 20%-budget PPO training and held-out evaluation."""
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
sys.path.insert(0,str(WORK/"rl_cross_target_budgets_20261211"))
import train10 as parent

CANDIDATES={
 "OX2R":"8087f04324ee","P2X7":"07b137d348ba","FLAP":"19ae41d50642",
 "DGAT2":"54e2f3eb3011","PDE10A":"efd581eb24a5","IKBKE":"059055a23d13",
 "ROCK1":"b3666fd44a04","CDK9-cyclinT1":"ccb832f1ee12","TLR9":"82d6c767705e","MCL1":"c6256d504751",
}
HELDOUT={
 "CatS":"693632996641","TYK2":"74fbb96d8dd8","GSK3B":"24b2fc78b96a",
 "LIPG":"01696c87368d","NaV1.5":"f541ec327d83","KCNK3":"b575393ab92e",
 "PRMT5-MEP50":"d3affc07c7e6","IRAK4":"c27d9237984a",
}
SOURCE=WORK/"rl_ox2r142_start20_ppo400_20261221/results/plan.json"

def witness(ep,elite):
    pred={ep.measured[0]:None}
    queue=deque(pred)
    while queue:
        node=queue.popleft()
        for child in sorted(ep.adj[node],key=ep.to_id.get):
            if child not in pred:
                pred[child]=node;queue.append(child)
    needed=set()
    for elite_node in elite:
        node=elite_node
        while pred[node] is not None:
            needed.add(node);node=pred[node]
    actions=[ep.to_id[node] for node in pred if node in needed]
    assert len(actions)<=ep.row["additional_budget"]
    for c in actions:
        ep.step(dict(action="assay",compound_id=c,rationale="Verify a legal assay."))
    assert ep.score()["elite_recall_percent"]==100
    return actions

def prepare():
    mpath=parent.CANONICAL/"manifest.private.json"
    manifest=parent.read(mpath)["environments"]
    enabled=parent.read(parent.CANONICAL/"plan.private.json")["inputs"]
    config=dict(parent.read(SOURCE)["config"],display_name="Human cross-target PPO 20 percent, 400 updates",
        target_updates=400,max_groups=800,eval_checkpoints=[0,100,200,300,400],training_seed_base=847820000)
    config.pop("new_assays",None)
    config.pop("eval_seeds",None)
    assert config["model"]==parent.FREE_MODEL and config["auxiliary_progress_weight"]==0
    private={}
    ligand_sets={"candidate":set(),"heldout":set()}
    sequence_sets={"candidate":set(),"heldout":set()}
    provenances=set()
    for split,labels in (("candidate",CANDIDATES),("heldout",HELDOUT)):
        for label,suffix in labels.items():
            matches=[eid for eid in enabled if eid.endswith(suffix)]
            if label=="NaV1.5":
                matches=[eid for eid in matches if "NaV1.5" in parent.read(Path(manifest[eid]["input_path"]))["target"]]
            assert len(matches)==1,(label,matches)
            eid=matches[0]
            item=manifest[eid]
            inp,graph_file=[Path(item[k]) for k in ("input_path","graph_path")]
            assert parent.digest(inp)==item["input_sha256"] and parent.digest(graph_file)==item["graph_sha256"]
            row=parent.read(inp)
            raw=graph_file.read_bytes()
            graph=json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
            assert row["environment_id"]==graph["environment_id"]==eid
            protein=row["public_context"]["assayed_protein"]
            assert protein["organism"].lower() in ("homo sapiens","human")
            hashes=sorted(hashlib.sha256(chain["amino_acid_sequence"].encode()).hexdigest() for chain in protein["chains"])
            assert hashes and row["provenance_group"] not in provenances
            provenances.add(row["provenance_group"])
            sequence_sets[split].update(hashes)
            ligand_sets[split].update(x["smiles"] for x in graph["nodes"])
            budget=len(graph["nodes"])*20//100
            prepared=dict(row,prefix_actions=[],budget_percent=20,total_budget=budget,additional_budget=budget-1)
            ep=parent.Episode(prepared,graph)
            elites=parent.elite_nodes(ep)
            assert len(elites)>=3 and ep.measured[0] not in elites
            route=witness(ep,elites)
            destination=ROOT/"panel"/label
            destination.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(inp,destination/"canonical-row.json")
            (destination/"graph.json.gz").write_bytes(raw if raw.startswith(b"\x1f\x8b") else gzip.compress(raw,mtime=0))
            private[label]=dict(split=split,environment_id=eid,target=row["target"],compounds=len(graph["nodes"]),
                total_budget=budget,new_assays=budget-1,elite_count=len(elites),all_elites_reachable_in=len(route),
                witness_assays=route,protein_sequence_sha256=hashes,
                protein_sequence_status=protein.get("sequence_status",protein.get("construct","recorded construct")),
                source_group=row["provenance_group"],input_sha256=parent.digest(destination/"canonical-row.json"),
                graph_sha256=parent.digest(destination/"graph.json.gz"),canonical_graph_sha256=item["graph_sha256"])
    assert not sequence_sets["candidate"]&sequence_sets["heldout"], "Exact protein sequence overlap"
    assert not ligand_sets["candidate"]&ligand_sets["heldout"], "Exact ligand overlap"
    plan=dict(cases=private,config=config,source_plan_sha256=parent.digest(SOURCE),
        source_hashes=parent.read(parent.REF/"frozen-hashes.json"),
        trainer_source_sha256=parent.digest(parent.__file__),
        engine_source_sha256=parent.digest(WORK/"rl_rorgamma_six_assay_rtg_ablation_20261210/run.py"),
        canonical_manifest_sha256=parent.digest(mpath),training_candidates=list(CANDIDATES),heldout=list(HELDOUT),
        initialization="fresh rank-8 LoRA and Adam from base Inkling",
        selection="Eight candidates at most, preflight group of eight with mixed terminal elite counts, full budget, ordered by within-group elite count variance and headroom. Held-out set is fixed before any sampling.",
        eval_checkpoints=[0,100,200,300,400],heldout_eval_replicates=8,train_eval_replicates=4,
        seed_domains=dict(screen=847800000,evaluation=847810000,training=847820000),
        assay_budget_percent=20,primary_endpoint="Update-400 paired macro held-out full-pool elite recall, target as unit",
        runtime=dict(tinker="0.43.0",torch="2.15.0",numpy="2.4.6",**{"tml-renderers":"0.5.0"}))
    path=ROOT/"panel-plan.json"
    if path.exists():assert parent.read(path)==plan
    else:parent.save(path,plan)
    for name,item in private.items():
        print(name,item["split"],item["compounds"],item["elite_count"],item["new_assays"],item["all_elites_reachable_in"])
    print("Disjoint protein sequences, ligand identities and source groups verified")

if __name__=="__main__":
    prepare()
