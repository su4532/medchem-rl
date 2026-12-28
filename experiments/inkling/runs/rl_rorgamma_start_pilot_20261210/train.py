"""Continue reward-to-go PPO from RORγ’s original starting molecule."""
import asyncio
import fcntl
import json
from importlib.util import module_from_spec, spec_from_file_location
import statistics

from pilot import OUT, PARENT, CONTINUATION, Backend, digest, prepare, read, save

spec=spec_from_file_location("six_assay_continuation",CONTINUATION/"run.py")
continuation=module_from_spec(spec)
spec.loader.exec_module(continuation)

TRAIN = OUT/"training"
continuation.EVAL_UPDATES = (230,240)
continuation.MAX_GROUPS = 280


class TenAssayBackend(Backend):
    async def save_state(self, name):
        return await super().save_state("original-start-ten-assay-" + name.removeprefix("six-assay-"))


def prepare_training(assignment):
    _,row,graph,pilot=prepare()
    report_path=OUT/"report.json"
    report=read(report_path)
    results=report["checkpoint_220"]
    assert results["version"]==pilot["checkpoint"] and assignment=="reward_to_go"
    assert results["n"]==len(pilot["seeds"])
    origin=read(PARENT/"results/training/plan.json")
    pilot_cfg=dict(pilot["config"],display_name="RORgamma original-start PPO 220–240")
    continuation.OUT=TRAIN
    backend=TenAssayBackend(pilot_cfg,continuation.Meter(pilot_cfg))
    plan=dict(credit_assignment=assignment,history=pilot["history"],assays=10,
        origin_checkpoint=pilot["checkpoint"],origin_update=220,origin_groups=220,
        origin_eval_sha256=digest(report_path), pilot_plan_sha256=digest(OUT/"plan.json"),
        source_sha256=digest(__file__),trainer_sha256=digest(CONTINUATION/"run.py"),
        configuration=pilot_cfg,group_size=pilot_cfg["group_size"],update_target=240,
        evaluations=continuation.EVAL_UPDATES,eval_seeds=pilot["seeds"],
        training_seed_base=origin["training_seed_base"],pipeline_depth=continuation.PIPELINE_DEPTH,
        checkpoint_interval=continuation.CHECKPOINT_INTERVAL,group_cap=continuation.MAX_GROUPS,
        baseline=dict(mean_new_elites=results["mean_new_elites"],at_least_two=results["at_least_two"],
                      at_least_three=results["at_least_three"]))
    p=TRAIN/"plan.json"
    if p.exists():
        assert read(p)==json.loads(json.dumps(plan))
    save(p,plan)
    return plan,backend,row,graph,results["episodes"]


def summarize(rows):
    scores=[r["new_elites"] for r in rows]
    return dict(n=len(rows),mean_new_elites=statistics.mean(scores),
        mean_starting_recall_percent=statistics.mean(r["starting_elite_recall_percent"] for r in rows),
        mean_final_recall_percent=statistics.mean(r["elite_recall_percent"] for r in rows),
        at_least_two=sum(x>=2 for x in scores),at_least_three=sum(x>=3 for x in scores),
        distribution={str(k):scores.count(k) for k in range(11)})


if __name__=="__main__":
    TRAIN.mkdir(exist_ok=True)
    with (OUT/"pilot.lock").open("a") as pilot_lock:
        fcntl.flock(pilot_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (TRAIN/"run.lock").open("a") as train_lock:
            fcntl.flock(train_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if not (TRAIN/"report.json").exists():
                continuation.OUT=TRAIN
                continuation.prepare=prepare_training
                continuation.summarize=summarize
                try:
                    asyncio.run(continuation.run_arm("reward_to_go"))
                except BaseException as exc:
                    continuation.progress("interrupted",error=type(exc).__name__,reason=str(exc))
                    raise
