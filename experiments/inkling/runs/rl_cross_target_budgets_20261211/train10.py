"""Train fresh Inkling with the canonical 10%-of-pool measurement allowance."""
import asyncio
from collections import Counter
import fcntl
import gzip
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import random
import statistics
import sys
import time

import tinker

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent
OUT=ROOT/"results/train10"
REF=WORK/"rl_rorgamma_three_assay_dense_20261209"
SOURCE=WORK/"rl_cross_target_base100_20261210/results"
CANONICAL=WORK/"medchem-rl/output/canonical-frontier30-final-20261207"
sys.path.insert(0,str(REF/"source"))
from common import observation,read
from credit import turn_advantages
from environment import Episode,InvalidAction,digest,save
from native import LikelihoodMismatch,guarded_update,split_records
from prepare import elite_nodes
from provider import Backend,FREE_MODEL,render

spec=spec_from_file_location("ror_ppo",WORK/"rl_rorgamma_six_assay_rtg_ablation_20261210/run.py")
engine=module_from_spec(spec)
spec.loader.exec_module(engine)
engine.ROOT=ROOT
engine.OUT=OUT

CASES={
    "IKBKE":("train","1b0883040dbd8506__059055a23d13"),
    "OX2R":("train","8ab6d765dca7665b__fdca467c1bcc"),
    "PDE10A":("train","0b30d535e0cc6cc1__40b68a4dc1ba"),
    "P2X7":("test","016844caf2b92fc4__07b137d348ba"),
    "PARG":("test","68eb518faeee0dfe__b85e0bdf9a9e"),
    "FLAP":("test","3d57749450b175e7__62c2d3b2f4b8"),
    "WDR5":("test","4fadf2b515d89119__5b11a0512f29"),
}
ASSAY_PERCENT=10
ADDITIONAL_UPDATES=100
MAX_GROUPS=200
SEED_BASE=847750000
EVAL_SEEDS=list(range(847730000,847730008))


def status(phase,**fields):
    save(OUT/"progress.json",dict(phase=phase,at=time.time(),**fields))
    print(json.dumps(dict(phase=phase,**fields)),flush=True)


def random_feasibility(ep,elite,label):
    rng=random.Random(803654)
    counts=Counter()
    best=[]
    for _ in range(512):
        seen=set(ep.measured)
        frontier=set(ep.frontier())
        path=[]
        for _ in range(ep.row["additional_budget"]):
            if not frontier:
                break
            action=rng.choice(sorted(frontier))
            path.append(action)
            seen.add(action)
            frontier=(frontier|ep.adj[action])-seen
        n=len(elite&seen)
        counts[n]+=1
        if n>len(set(best)&elite):
            best=path
    assert len(set(best)&elite)>=2,label
    return counts,best


def prepare():
    for rel,expected in read(REF/"frozen-hashes.json").items():
        assert digest(REF/rel)==expected,rel
    mpath=CANONICAL/"manifest.private.json"
    manifest=read(mpath)["environments"]
    enabled=read(CANONICAL/"plan.private.json")["inputs"]
    original=read(SOURCE/"plan.json")
    assert original["initialization"]=="fresh LoRA, fresh Adam" and set(original["cases"])==set(CASES)
    config=dict(original["config"],display_name="Fresh base Inkling cross-target 10 percent PPO (100 updates)")
    assert config["model"]==FREE_MODEL
    backend=Backend(config,engine.Meter(config))
    train_seqs,test_seqs,train_ligands,test_ligands=set(),set(),set(),set()
    cases={}; audited={}; provenance=set()
    for label,(split,key) in CASES.items():
        eid="bindingdb_patents_"+key
        m=manifest[eid]
        ipath=Path(m["input_path"]); gpath=Path(m["graph_path"])
        assert eid in enabled and digest(ipath)==m["input_sha256"] and digest(gpath)==m["graph_sha256"]
        r=read(ipath)
        assert r["environment_id"]==eid and r["budget_percent"]==30
        protein=r["public_context"]["assayed_protein"]
        assert protein["organism"].lower() in {"human","homo sapiens"}
        protein_hashes={hashlib.sha256(c["amino_acid_sequence"].encode()).hexdigest() for c in protein["chains"]}
        assert protein_hashes and r["provenance_group"] not in provenance
        provenance.add(r["provenance_group"])
        raw=gpath.read_bytes()
        g=json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
        assert g["environment_id"]==eid
        mols={x["smiles"] for x in g["nodes"]}
        (train_seqs if split=="train" else test_seqs).update(protein_hashes)
        (train_ligands if split=="train" else test_ligands).update(mols)
        allowance=len(g["nodes"])*ASSAY_PERCENT//100
        assert 1<allowance<r["total_budget"]
        r.update(prefix_actions=[], budget_percent=ASSAY_PERCENT,
                 total_budget=allowance,additional_budget=allowance-1)
        e=Episode(r,g)
        elite=elite_nodes(e)
        assert e.measured[0] not in elite
        counts,witness=random_feasibility(e,elite,label)
        start=e.observation()
        assert start["measurements_remaining"]==r["additional_budget"] and start["measurements_used"]==1
        assert not {"source","background_activity","context_limitation"} & start["assay_context"].keys()
        for choice in start["available_choices"]:
            assert set(choice)=={"compound_id","smiles"}
        messages,prompt,_=render(backend.renderer,observation(e,(),config["contract"]),config)
        assert len(prompt.to_ints()) < 20000
        try:
            e.step(dict(action="assay",compound_id=start["assay_history"][0]["compound_id"],rationale="Check a duplicate."))
        except InvalidAction:
            pass
        else:
            raise AssertionError("A duplicate assay was accepted")
        for node in witness:
            e.step(dict(action="assay",compound_id=e.to_id[node],rationale="Verify an available assay."))
        assert e.score()["new_elites"]==max(counts)
        audited[label]=dict(split=split,target=r["target"],environment_id=eid,source_group=r["provenance_group"],
            compounds=len(g["nodes"]),elite_count=len(elite),protein_status=protein["sequence_status"],
            new_assays=r["additional_budget"],starting_compound=e.to_id[r["start_id"]],
            protein_sequence_sha256=sorted(protein_hashes),input_sha256=digest(ipath),
            graph_sha256=digest(gpath),random_512_counts={str(k):v for k,v in counts.items()},
            legal_witness=[e.to_id[n] for n in witness],witness_elites=max(counts),starting_prompt_tokens=prompt.length)
        cases[label]=(r,g)
        initial=dict(messages=messages,token_ids=prompt.to_ints())
        previous=original["cases"][label]
        assert all(audited[label][key]==previous[key] for key in
             ("split","environment_id","input_sha256","graph_sha256","protein_sequence_sha256"))
        save(OUT/"initial-prompts"/f"{label}.json",initial)
    assert not train_seqs&test_seqs and not train_ligands&test_ligands
    plan=dict(assay_budget_percent=ASSAY_PERCENT,count_start=True,start="canonical original molecule for each pool",cases=audited,
        trainer_sha256=digest(__file__),canonical_manifest_sha256=digest(mpath),
        base_model=FREE_MODEL,initialization="fresh LoRA, fresh Adam",
        prior_split_plan_sha256=digest(SOURCE/"plan.json"),config=config,training_seed_base=SEED_BASE,
        eval_seeds=EVAL_SEEDS,training_target_eval_seeds=EVAL_SEEDS[:4],
        additional_updates=ADDITIONAL_UPDATES,max_rollout_groups=MAX_GROUPS,eval_checkpoints=[50,100],
        design="Primary contrast is macro held-out elite recall after 100 PPO updates versus base Inkling.")
    destination=OUT/"plan.json"
    if destination.exists():
        assert read(destination)==plan
    save(destination,plan)
    return backend,cases,plan


def metrics(episodes):
    return dict(n=len(episodes),mean_recall_percent=statistics.mean(x["elite_recall_percent"] for x in episodes),
        mean_new_elites=statistics.mean(x["new_elites"] for x in episodes),
        any_hit=sum(x["new_elites"]>0 for x in episodes),
        multi_hit=sum(x["new_elites"]>=2 for x in episodes),
        terminations=dict(Counter(x["termination"] for x in episodes)))


async def evaluate(backend,sampler,version,cases,label,include_train):
    root=OUT/"eval"/label
    file=root/"summary.json"
    if file.exists():
        d=read(file)
        assert d["checkpoint"]==version
        return d
    by_case={}
    for case,(r,g) in cases.items():
        train=CASES[case][0]=="train"
        if train and not include_train:
            continue
        seeds=EVAL_SEEDS[:4] if train else EVAL_SEEDS
        status("evaluating",stage=label,target=case)
        scores,_=await backend.batch(sampler,root/case,seeds,version,r,g)
        by_case[case]=dict(**metrics(scores),episodes=scores)
    value=dict(checkpoint=version,targets=by_case)
    save(file,value)
    return value


def comparison(before,after,split):
    summary={}
    for case,(role,_) in CASES.items():
        if role!=split:
            continue
        a=before["targets"][case];b=after["targets"][case]
        assert [x["seed"] for x in a["episodes"]]==[x["seed"] for x in b["episodes"]]
        delta=b["mean_recall_percent"]-a["mean_recall_percent"]
        summary[case]=dict(before_recall_percent=a["mean_recall_percent"],after_recall_percent=b["mean_recall_percent"],
            recall_delta_pp=delta,before_any_hit=a["any_hit"],after_any_hit=b["any_hit"],matched_rollouts=a["n"])
    return dict(targets=summary,macro_before_recall_percent=statistics.mean(x["before_recall_percent"] for x in summary.values()),
        macro_after_recall_percent=statistics.mean(x["after_recall_percent"] for x in summary.values()),
        macro_delta_pp=statistics.mean(x["recall_delta_pp"] for x in summary.values()))


async def experiment():
    backend,cases,plan=prepare()
    c=backend.config
    if not (OUT/"eval/base/summary.json").exists():
        svc=tinker.ServiceClient(display_name=c["display_name"]+" base")
        ok=False
        try:
            cli=await backend.meter.wait(svc.create_sampling_client(base_model=FREE_MODEL))
            await evaluate(backend,backend.limit(cli),FREE_MODEL,cases,"base",True)
            ok=True
        finally:
            await asyncio.wait_for(svc.close("success" if ok else "errored"),timeout=30)
    base=read(OUT/"eval/base/summary.json")
    state_path=OUT/"resume.json"
    state=read(state_path) if state_path.exists() else dict(checkpoint=None,updates=0,groups=0,milestones={})
    train_ids=[k for k,(role,_) in CASES.items() if role=="train"]
    ok=False
    try:
        status("opening_trainer",updates=state["updates"])
        save(OUT/"provider-info.json",await backend.connect(state["checkpoint"]))
        if state["checkpoint"] is None:
            state["checkpoint"]=await backend.save_state("cross-target-base10pct-update-00")
            save(state_path,state)
        await backend.prune({state["checkpoint"],*state["milestones"].values()},final=True)
        updates=state["updates"]
        def launch_snapshot():
            return backend.meter.wait(backend.training.save_weights_and_get_sampling_client())
        sampler=backend.limit(await launch_snapshot())
        session=OUT/"sessions"/backend.training.model_id.replace(":","-")
        for group in range(state["groups"],MAX_GROUPS):
            if updates==50 and not (OUT/"eval/update-50/summary.json").exists():
                assert state["updates"]==updates
                await evaluate(backend,sampler,state["checkpoint"],cases,"update-50",False)
            if updates==ADDITIONAL_UPDATES:
                break
            case=train_ids[group%len(train_ids)]
            row,graph=cases[case]
            version=f"{backend.training.model_id}/update-{updates}"
            folder=session/f"group-{group+1:03d}"
            seeds=range(SEED_BASE+group*c["group_size"],SEED_BASE+(group+1)*c["group_size"])
            status("sampling_training",updates=updates,committed_updates=state["updates"],group=group+1,target=case)
            started=time.monotonic()
            scores,traces=await backend.batch(sampler,folder,seeds,version,row,graph)
            sampling_seconds=time.monotonic()-started
            advantage,credit=turn_advantages(scores,traces,assignment="reward_to_go")
            save(folder/"credit.json",credit)
            signal=any(a!=0 for lane in advantage for a in lane)
            if signal:
                chunks=split_records(traces,advantage,c["backward_token_budget"],c["backward_max_records"])
                async def discard(_):
                    await backend.close(False)
                    backend.service=None
                status("updating",updates=updates,committed_updates=state["updates"],group=group+1,target=case)
                diagnostics,optim=await guarded_update(backend.training,chunks,c,version,discard,
                                                     pipeline_depth=4,await_call=backend.meter.wait)
                updates+=1
                save(folder/"optimizer.json",optim.model_dump(mode="json"))
                save(folder/"native-ppo.json",diagnostics)
            save(folder/"metrics.json",dict(target=case,group=group+1,updates=updates,signal=signal,
                 sampling_seconds=sampling_seconds,new_elites=[x["new_elites"] for x in scores],**metrics(scores)))
            at_cap=group+1==MAX_GROUPS
            if (signal and updates%5==0) or at_cap:
                checkpoint=state["checkpoint"]
                if updates!=state["updates"]:
                    checkpoint=await backend.save_state(f"cross-target-base10pct-update-{updates:02d}")
                state.update(checkpoint=checkpoint,updates=updates,groups=group+1)
                if updates in (50,100):
                    state["milestones"][str(updates)]=checkpoint
                save(state_path,state)
                await backend.prune({checkpoint,*state["milestones"].values()},final=True)
            if signal:
                sampler=backend.limit(await launch_snapshot())
            status("trained_group",updates=updates,committed_updates=state["updates"],group=group+1,target=case,
                   mean_elite_recall_percent=metrics(scores)["mean_recall_percent"])
        assert state["updates"]==updates
        after=await evaluate(backend,sampler,state["checkpoint"],cases,"after",True)
        report=dict(status="complete" if updates==ADDITIONAL_UPDATES else "group_cap",updates=updates,
            groups=state["groups"],checkpoint=state["checkpoint"],assay_budget_percent=ASSAY_PERCENT,
            assays_by_target={k:x["new_assays"] for k,x in plan["cases"].items()},cases=plan["cases"],
            initialization=plan["initialization"],base_model=plan["base_model"],
            held_out_at_50_vs_base=comparison(base,read(OUT/"eval/update-50/summary.json"),"test") if
              (OUT/"eval/update-50/summary.json").exists() else None,
            held_out_post_vs_base=comparison(base,after,"test"),
            training_post_vs_base=comparison(base,after,"train"),
            evaluation_scope="Four held-out human targets and eight matched seeds per target. Descriptive pilot.")
        save(OUT/"report.json",report)
        status(report["status"],updates=updates,groups=state["groups"])
        ok=True
    finally:
        await backend.close(ok)


async def main():
    for attempt in range(3):
        try:
            await experiment()
            return
        except (LikelihoodMismatch, TimeoutError, tinker.APIConnectionError, tinker.RateLimitError,tinker.InternalServerError) as error:
            save(OUT/f"interruption-{time.time_ns()}.json",dict(attempt=attempt,error=str(error)))
            if attempt==2:
                raise
            status("recovering",attempt=attempt+1,error=type(error).__name__)
            await asyncio.sleep(20)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if "--preflight" in sys.argv:
            prepare()
        elif not (OUT/"report.json").exists():
            try:
                asyncio.run(main())
            except BaseException as error:
                status("interrupted",error=type(error).__name__,reason=str(error))
                raise
