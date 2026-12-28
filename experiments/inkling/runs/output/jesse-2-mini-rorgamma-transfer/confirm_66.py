"""Confirm the 66-compound RORγ result on new matched seeds."""
import argparse
import asyncio
from collections import Counter
import fcntl
import itertools
from pathlib import Path
from statistics import mean

import transfer

prior, rl, route = transfer.prior, transfer.rl, transfer.route
OUT = Path(__file__).resolve().parent / "66-confirm12"
SEEDS = tuple(841230000 + 10000*i for i in range(12))


def prepare():
    row, graph, pilot = transfer.prepare("66")
    observed = rl.read(transfer.OUT / "66" / "report.json")
    assert pilot == observed["plan"] and set(SEEDS).isdisjoint(pilot["seeds"])
    plan = dict(pilot, seeds=list(SEEDS), pilot_seeds=pilot["seeds"],
                source_sha256=rl.digest(__file__), pilot_report_sha256=rl.digest(transfer.OUT/"66"/"report.json"),
                comparison="untrained versus frozen overfit checkpoint",
                primary_test="two-sided exact paired sign-flip test of mean elite recall difference",
                included_rollouts="all fresh pairs, including valid termination at the output limit",
                secondary_metric="elite recall at the common number of used assays within each pair")
    return row, graph, plan


def audit(row, graph, plan, result):
    ep = rl.Episode(row, graph)
    feedback = []
    trajectory = [ep.score()["elite_recovered"]]
    for record in result["records"]:
        assert record["assay"] == len(ep.measured)
        obs = route.observation(ep)
        if feedback:
            obs["correction_feedback"] = feedback
        choice = prior.choice_for(obs, [], True)
        sample = rl.read(OUT/record["source"])
        assert not choice.prefill and sample["input_ids"] == choice.ids
        assert sample["sampling_params"]["temperature"] == plan["temperature"]
        assert sample["sampling_params"]["max_tokens"] == plan["output_cap"]
        assert sample["sampling_params"]["seed"] == result["seed"]+record["assay"]+1000*(record["attempt"]-1)
        expected_version = rl.FREE_MODEL if result["arm"] == "untrained" else plan["source"]
        assert sample["behavior_version"] == expected_version
        scored = choice.score(dict(tokens=sample["output_ids"], stop_reason=sample["raw"]["sequences"][0]["stop_reason"]))
        assert scored["picked"] == record["compound"] and scored["failure"] == record["failure"]
        if record["failure"] == "output_limit":
            ep.ending = "output_limit"
        elif record["compound"] is None:
            feedback.append(dict(error=record["failure"],remaining_corrections=3-record["attempt"]))
            if record["attempt"] == 3:
                ep.ending = "protocol_failure"
        else:
            ep.step(rl.parse(scored["text"]))
            feedback = []
            trajectory.append(ep.score()["elite_recovered"])
    assert ep.terminal and ep.score() == result["score"]
    assert result["assays_used"] == len(trajectory)-1
    return trajectory


def summarize(row, graph, plan):
    report = rl.read(OUT/"report.json")
    assert report["plan"] == plan
    by_key = {(r["seed"], r["arm"]):r for r in report["evaluations"]}
    assert len(report["evaluations"]) == len(by_key) == 2*len(SEEDS)
    records = []
    for seed in SEEDS:
        base, fitted = (by_key[seed,label] for label in ("untrained","overfit"))
        base_trace, fitted_trace = (audit(row, graph, plan, r) for r in (base,fitted))
        horizon = min(len(base_trace),len(fitted_trace))-1
        records.append(dict(seed=seed, untrained=base_trace[-1], overfit=fitted_trace[-1],
                            untrained_assays=base["assays_used"], overfit_assays=fitted["assays_used"],
                            untrained_termination=base["score"]["termination"],
                            overfit_termination=fitted["score"]["termination"], matched_assays=horizon,
                            matched_untrained=base_trace[horizon], matched_overfit=fitted_trace[horizon]))
    differences = [r["overfit"]-r["untrained"] for r in records]
    observed = abs(sum(differences))
    permutation = [abs(sum(x*s for x,s in zip(differences,signs)))
                   for signs in itertools.product((-1,1),repeat=len(differences))]
    p_value = sum(value >= observed for value in permutation)/len(permutation)
    scale = 100/plan["total_elites"]
    outcome = Counter("wins" if d > 0 else "losses" if d < 0 else "ties" for d in differences)
    summary = dict(plan=plan, pairs=records, mean_elite_recall_percent=report["mean_elite_recall_percent"],
                   mean_gain_percentage_points=mean(differences)*scale, paired_test_p_two_sided=p_value,
                   win_tie_loss={k:outcome[k] for k in ("wins","ties","losses")},
                   matched_horizon_mean_gain_percentage_points=
                      scale*mean(r["matched_overfit"]-r["matched_untrained"] for r in records))
    rl.save(OUT/"confirmation.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    prior.OUT = route.OUT = OUT
    prior.SEEDS = SEEDS
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        row, graph, plan = prepare()
        receipt = OUT/"preflight.json"
        if not (args.run or args.verify):
            rl.save(receipt, plan)
            return
        assert rl.read(receipt) == plan
        if args.run and not (OUT/"report.json").exists():
            original = prior.rollout

            async def bounded_run():
                limits = {"untrained": asyncio.Semaphore(8), "overfit": asyncio.Semaphore(6)}

                async def bounded(sampler, version, row, graph, arm, seed):
                    async with limits[arm]:
                        return await original(sampler, version, row, graph, arm, seed)

                prior.rollout = bounded
                await prior.run(row, graph, plan)

            try:
                asyncio.run(bounded_run())
            except Exception as error:
                route.status("interrupted", reason=str(error), error_type=type(error).__name__)
                raise
        if (OUT/"report.json").exists():
            summary = summarize(row, graph, plan)
            print({k:summary[k] for k in ("mean_elite_recall_percent","mean_gain_percentage_points",
                                        "paired_test_p_two_sided","win_tie_loss")},flush=True)
        else:
            raise FileNotFoundError(OUT/"report.json")


if __name__ == "__main__":
    main()
