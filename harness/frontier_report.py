"""Replay and score the frozen paired benchmark; never infer completion from a PID."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np

from benchmark import digest, save
from frontier_benchmark import create_episode, step_request
from frontier_codex import ARMS, parse_completed_events
from frontier_protocol import BUDGET, ASSAY_COST, VERSION, validate_response, decision_record
from run import load_manifest


def interval(values, indices, alpha=.05):
    x = np.asarray(values, dtype=float)
    means = x[indices].mean(axis=1)
    return [float(v) for v in np.quantile(means, [alpha/2, 1-alpha/2])]


def provider_rejection(path):
    """Recognize only an explicit provider rejection with no generated answer."""
    if not (path/'error.txt').exists():
        return None
    unanswered=[]
    for events_path in path.glob('step-*.attempt-*.events.jsonl'):
        prefix=events_path.name.split('.attempt-')[0]
        if not (path/(prefix+'.response.json')).exists():
            unanswered.append((events_path,prefix))
    if len(unanswered)!=1:
        return None
    events_path,prefix=unanswered[0]
    receipt_path=events_path.with_name(events_path.name.replace('.events.jsonl','.receipt.json'))
    if not receipt_path.exists():
        return None
    events=[json.loads(line) for line in events_path.read_text().splitlines()]
    receipt=json.loads(receipt_path.read_text())
    message='Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again with a different prompt: https://platform.openai.com/docs/guides/reasoning#advice-on-prompting'
    if (receipt['returncode']!=1 or [e.get('type') for e in events]!=['thread.started','turn.started','error','turn.failed']
        or events[2].get('message')!=message or events[3].get('error',{}).get('message')!=message):
        return None
    return dict(decision_index=int(prefix.split('-')[1]),events_sha256=digest(events_path),
                receipt_sha256=digest(receipt_path),failure_type='provider_policy_rejection',message=message)


def replay_group(task):
    root, name, row, arms, cfg = task
    root=Path(root)
    data={a:[] for a in arms+["random","knn-sar","immediate-stop"]}
    curves={a:[] for a in data}
    timing={a:[] for a in arms}
    usage={a:collections.Counter() for a in arms}
    rows,rationales=[],[]
    audit=collections.Counter()
    for arm, model, effort in ARMS:
        if arm not in arms:
            continue
        path = root/"runs"/arm/name
        failure=provider_rejection(path) if cfg.get('_allow_provider_rejections') and not (path/'evaluation.private.json').exists() else None
        failure_seen=False
        episode = create_episode(row)
        for i in range(BUDGET):
            if episode.observation()['terminated']:
                break
            prefix = path/f"step-{i:03d}"
            req = json.loads(Path(str(prefix)+".request.json").read_text())
            if req != step_request(episode.observation(), model, effort):
                raise ValueError("Prompt replay mismatch: "+str(prefix))
            if failure is not None and i==failure['decision_index']:
                if Path(str(prefix)+'.response.json').exists():
                    raise ValueError('Rejected decision unexpectedly has an answer')
                audit['provider_rejected_episodes']+=1
                failure_seen=True
                break
            rec = json.loads(Path(str(prefix)+".response.json").read_text())
            transport = rec["transport"]
            if transport["requested_model"] != model or transport["requested_effort"] != effort or transport["route"] != "codex_cli_chatgpt_sign_in":
                raise ValueError("Transport identity mismatch")
            event_path = Path(str(prefix)+f".attempt-{transport['attempt']}.events.jsonl")
            receipt_path = event_path.with_name(event_path.name.replace(".events.jsonl", ".receipt.json"))
            events = [json.loads(line) for line in event_path.read_text().splitlines()]
            receipt = json.loads(receipt_path.read_text())
            if transport.get("recovery"):
                if not receipt.get("operator_interrupted") or receipt["returncode"] != -15 or any(e["type"] == "turn.completed" for e in events):
                    raise ValueError("Invalid interrupted-message recovery")
                if digest(event_path) != transport["original_events_sha256"]:
                    raise ValueError("Interrupted source events changed")
                answer, measured_usage = parse_completed_events(events+[{"type":"turn.completed","usage":{}}], 0)
                audit["complete_messages_recovered_without_usage"] += 1
            else:
                answer, measured_usage = parse_completed_events(events, receipt["returncode"])
            if json.loads(answer) != json.loads(rec["response"]["output"][0]["content"][0]["text"]):
                raise ValueError("Response differs from raw CLI answer")
            if measured_usage != rec["response"]["usage"]:
                raise ValueError("Usage differs from CLI events")
            action = validate_response(rec["response"], episode.observation())
            transition = json.loads(Path(str(prefix)+".transition.json").read_text())
            if transition["observation"] != episode.observation() or transition["action"] != action:
                raise ValueError("Saved observation/action mismatch")
            if transition["rationale"] != decision_record(rec['response'],episode.observation())['rationale']:
                raise ValueError("Saved rationale differs from the prospective model response")
            if transition["transition"] != episode.step(action):
                raise ValueError("Transition replay mismatch")
            if transition["response_sha256"] != digest(Path(str(prefix)+".response.json")):
                raise ValueError("Response hash changed after the decision")
            rationales.append({"environment": name, "arm": arm, "query": i+1,
                              "action": action["action"], "rationale": transition["rationale"]})
            if transport.get("elapsed_seconds") is not None:
                timing[arm].append(transport["elapsed_seconds"])
            usage[arm].update({k: v for k,v in measured_usage.items() if isinstance(v,(int,float))})
            audit["replayed_decisions"] += 1
            audit["reconnect_notifications"] += transport.get("reconnect_notifications",0)
            audit["additional_attempts"] += transport["attempt"]
        metrics = episode.evaluation()
        expected_labels=dict(environment=name,provenance_group=row['provenance_group'],arm=arm,model=model,effort=effort)
        if failure_seen:
            if episode.observation()['terminated'] or metrics['stopped_by_model']:
                raise ValueError('Provider rejection occurred after a terminal action')
            (root/'provider-failures'/arm).mkdir(parents=True,exist_ok=True)
            save(root/'provider-failures'/arm/(name+'.json'),dict(**expected_labels,metrics=metrics,failure=failure,
                 status='provider_rejected',external_terminal=True,successful_model_decisions=metrics['model_decisions'],
                 attempted_decisions=metrics['model_decisions']+1))
        else:
            saved = json.loads((path/"evaluation.private.json").read_text())
            if any(saved.get(k)!=v for k,v in expected_labels.items()):
                raise ValueError('Completed episode identity mismatch')
            if any(saved.get(k) != v for k,v in metrics.items()):
                raise ValueError("Saved metrics differ from replay")
            if not episode.observation()['terminated'] or metrics['model_decisions'] > BUDGET or saved["status"] != "complete":
                raise ValueError("Incomplete episode")
        if len(list(path.glob('step-*.response.json'))) != metrics['model_decisions']:
            raise ValueError('Unexpected responses beyond terminal state')
        curve = np.array(metrics['net_reward_curve_0_to_budget'])
        gross_curve=np.array(metrics['terminal_value_curve_0_to_budget'])-metrics['initial_p_activity']
        record = {"environment": name, "group": row["provenance_group"], "arm": arm,
                  "net_reward": metrics['net_reward'], "gain": metrics["improvement"],
                  "queries_used":metrics['query_count'], 'stopped':int(metrics['stopped_by_model']),
                  'provider_failed':int(failure_seen),
                  "mean_net_reward_allowances_1_to_budget": float(curve[1:].mean()),
                  **{f'net_reward_at_{n}':float(curve[n]) for n in (20,50,75)},
                  **{f'gain_at_{n}':float(gross_curve[n]) for n in (20,50,75)},
                  "regret": metrics["reachable_simple_regret"],
                  "pool_optimum_found": int(metrics["reachable_simple_regret"] <= 1e-12)}
        rows.append(record); data[arm].append(record); curves[arm].append(curve)
    baseline = json.loads((root/"baselines"/(name+".json")).read_text())
    if baseline["manifest_sha256"] != digest(root/"manifest.private.json") or baseline["code_sha256"] != cfg["code_sha256"]["frontier_benchmark.py"]:
        raise ValueError("Baseline provenance mismatch")
    for policy in ("random", "knn-sar", "immediate-stop"):
        records = [r for r in baseline["records"] if r["policy"] == policy]
        expected=1 if policy=='immediate-stop' else 20
        if len(records) != expected or {r["replicate"] for r in records} != set(range(expected)):
            raise ValueError("Incomplete baseline replicates")
        for r in records:
            ep = create_episode(row)
            for action in r["actions"]:
                ep.step({"action": action})
            if ep.evaluation() != r["metrics"] or not ep.observation()['terminated']:
                raise ValueError("Baseline replay failed")
            audit["baseline_episodes_replayed"] += 1
        c = np.array([r['metrics']['net_reward_curve_0_to_budget'] for r in records]).mean(axis=0)
        gross=np.array([np.array(r['metrics']['terminal_value_curve_0_to_budget'])-r['metrics']['initial_p_activity'] for r in records]).mean(axis=0)
        record = {"environment": name, "group": row["provenance_group"], "arm": policy,
            "net_reward":float(c[-1]), "gain": float(gross[-1]),
            "queries_used":float(np.mean([r['metrics']['query_count'] for r in records])),
            'stopped':float(np.mean([r['metrics']['stopped_by_model'] for r in records])),
            'provider_failed':0,
            "mean_net_reward_allowances_1_to_budget": float(c[1:].mean()),
            **{f'net_reward_at_{n}':float(c[n]) for n in (20,50,75)},
            **{f'gain_at_{n}':float(gross[n]) for n in (20,50,75)},
            "regret": float(np.mean([r["metrics"]["reachable_simple_regret"] for r in records])),
            "pool_optimum_found": float(np.mean([r["metrics"]["reachable_simple_regret"] <= 1e-12 for r in records]))}
        rows.append(record); data[policy].append(record); curves[policy].append(c)
    return dict(data=data,curves=curves,timing=timing,usage=usage,rows=rows,rationales=rationales,audit=audit)


def report(root, require_complete=False, workers=1):
    if not 1 <= workers <= 8:
        raise ValueError("Use 1..8 replay workers")
    root = Path(root).resolve()
    manifest = load_manifest(root / "manifest.private.json")
    names = list(manifest["environments"])
    arms = [a[0] for a in ARMS]
    available = {arm: sum((root/"runs"/arm/name/"evaluation.private.json").exists() for name in names) for arm in arms}
    failure_policy=json.loads((root/'failure-policy.json').read_text()) if (root/'failure-policy.json').exists() else None
    if failure_policy is not None and failure_policy.get('version')!='provider-rejection-terminal-v1':
        raise ValueError('Unknown provider-failure analysis rule')
    failures={arm:sum(not (root/'runs'/arm/name/'evaluation.private.json').exists()
                      and provider_rejection(root/'runs'/arm/name) is not None for name in names)
              for arm in arms} if failure_policy else {arm:0 for arm in arms}
    baseline_count = sum((root/"baselines"/(name+".json")).exists() for name in names)
    accounted=all(available[a]+failures[a]==100 for a in arms) and baseline_count==100
    status = {"model_episodes": available, "baseline_environments": baseline_count,
              'provider_failed_episodes':failures,'accounted_model_episodes':sum(available.values())+sum(failures.values()),
              "expected_model_episodes_per_arm": 100, "maximum_model_decisions": BUDGET*len(names)*len(arms),
              "saved_model_responses": len(list((root/"runs").glob("*/*/*.response.json"))),
              "status": ('complete_with_provider_failures' if sum(failures.values()) else 'complete') if accounted else 'incomplete'}
    save(root / "report-status.json", status)
    if status["status"] == "incomplete":
        print(json.dumps(status))
        if require_complete:
            raise ValueError("The full prespecified comparison is incomplete")
        return status
    cfg = json.loads((root/"benchmark.json").read_text())
    if cfg['protocol'] != VERSION or cfg['budget'] != BUDGET or cfg['assay_cost'] != ASSAY_COST:
        raise ValueError('Report protocol does not match frozen run')
    for filename, expected in cfg["code_sha256"].items():
        if digest(Path(__file__).parent/filename) != expected:
            raise ValueError("Frozen execution code changed: "+filename)
    cfg['_allow_provider_rejections']=failure_policy is not None
    data = {a: [] for a in arms+["random", "knn-sar", "immediate-stop"]}
    curves = {a: [] for a in data}
    timing = {a: [] for a in arms}
    usage = {a: collections.Counter() for a in arms}
    rows, rationales = [], []
    audit = collections.Counter()
    tasks=[(str(root),name,manifest["environments"][name],arms,cfg) for name in names]
    executor=None
    if workers == 1:
        groups=map(replay_group,tasks)
    else:
        executor=concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        groups=executor.map(replay_group,tasks)
    try:
        for group in groups:
            for arm in data:
                data[arm].extend(group['data'][arm]);curves[arm].extend(group['curves'][arm])
            for arm in arms:
                timing[arm].extend(group['timing'][arm]);usage[arm].update(group['usage'][arm])
            rows.extend(group['rows']);rationales.extend(group['rationales']);audit.update(group['audit'])
    finally:
        if executor is not None:
            executor.shutdown()
    rng = np.random.default_rng(20261106)
    indices = rng.integers(0,100,size=(10000,100))
    summaries = {}
    for arm in data:
        rewards = np.array([r['net_reward'] for r in data[arm]])
        gains = np.array([r["gain"] for r in data[arm]])
        summaries[arm] = {"environments": 100, "mean_net_reward":float(rewards.mean()),'net_reward_ci95':interval(rewards,indices),
            "mean_gain": float(gains.mean()), "gain_ci95": interval(gains,indices),
            "mean_acquisition_net_reward": float(np.mean([r["mean_net_reward_allowances_1_to_budget"] for r in data[arm]])),
            'mean_queries_used':float(np.mean([r['queries_used'] for r in data[arm]])),
            'stop_fraction':float(np.mean([r['stopped'] for r in data[arm]])),
            'provider_failure_fraction':float(np.mean([r['provider_failed'] for r in data[arm]])),
            "mean_regret": float(np.mean([r["regret"] for r in data[arm]])),
            "pool_optimum_found_fraction": float(np.mean([r["pool_optimum_found"] for r in data[arm]]))}
        if arm in usage:
            summaries[arm].update(usage=dict(usage[arm]), latency_observations=len(timing[arm]),
                median_call_seconds=float(np.median(timing[arm])), p95_call_seconds=float(np.quantile(timing[arm],.95)))
    comparisons = []
    for a,b in list(itertools.combinations(arms,2)) + [(a,b) for a in arms for b in ("random","knn-sar","immediate-stop")]:
        differences=np.array([x['net_reward']-y['net_reward'] for x,y in zip(data[a],data[b])])
        ci=interval(differences,indices)
        comparisons.append({"a":a,"b":b,"n_paired_groups":100,"mean_net_reward_difference":float(differences.mean()),
            "paired_ci95":ci,"paired_simultaneous_ci95_model_family":interval(differences,indices,.05/15) if b in arms else None,
            "win_fraction":float(np.mean(differences>1e-12)),"tie_fraction":float(np.mean(np.abs(differences)<=1e-12))})
    failed_environments=sorted({r['environment'] for r in rows if r['provider_failed']})
    keep=[i for i,name in enumerate(names) if name not in failed_environments]
    sensitivity=None
    if failed_environments and keep:
        sub_indices=np.random.default_rng(20261106).integers(0,len(keep),size=(10000,len(keep)))
        sub_rewards={a:np.array([data[a][i]['net_reward'] for i in keep]) for a in data}
        sensitivity=dict(excluded_environments=failed_environments,paired_environments=len(keep),
            summary={a:dict(mean_net_reward=float(v.mean()),net_reward_ci95=interval(v,sub_indices)) for a,v in sub_rewards.items()},
            comparisons=[dict(a=c['a'],b=c['b'],mean_net_reward_difference=float((sub_rewards[c['a']]-sub_rewards[c['b']]).mean()),
                paired_ci95=interval(sub_rewards[c['a']]-sub_rewards[c['b']],sub_indices)) for c in comparisons])
    report_value={**status,"replay_workers":workers,"summary":summaries,"comparisons":comparisons,"audit":dict(audit),
        'failure_handling':failure_policy,'failure_policy_sha256':digest(root/'failure-policy.json') if failure_policy else None,
        'complete_environment_sensitivity':sensitivity,
        "analysis_code_sha256":digest(__file__),
        "limitations":manifest["limitations"]+[cfg["reproducibility"],
            "Only one stochastic model trajectory per source group and arm; intervals summarize variation across the sampled groups.",
            "Latency includes CLI startup and transport recovery and is not a pure model-speed measurement; interrupted-call latency can be unavailable.",
            "Random and kNN-SAR baselines exhaust the budget and average 20 replicates per group; their Monte Carlo uncertainty is not separately bootstrapped. Immediate STOP is a separate deterministic baseline.",
            "Intermediate allowance curves are prefixes of policies told the 75-decision budget, not separately optimized 20- or 50-decision policies."]}
    if failed_environments:
        report_value['limitations'].append('Provider-rejected rollouts use reward earned before rejection and are separate from voluntary STOP. This analysis rule was added after the first rejection; complete-environment sensitivity excludes affected environments from every arm.')
    save(root/"results.json",report_value)
    with (root/"per_environment.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (root/"rationales.jsonl").open("w") as f:
        for r in rationales:f.write(json.dumps(r,ensure_ascii=False)+"\n")
    plot(root,curves,summaries,indices)
    lines=["FRONTIER 100 — PAIRED BENCHMARK", "", f"100 environments; 100 provenance groups; up to {BUDGET} decisions; 8-candidate menus; assay cost {ASSAY_COST}.",
           f"Normally completed model episodes: {sum(available.values())}; provider-rejected episodes: {sum(failures.values())}.",
           f"All {audit['replayed_decisions']} model decisions and {audit['baseline_episodes_replayed']} baseline episodes replayed against frozen data.", "",
           "Model / condition     Mean net reward [95% group-bootstrap CI]"]
    for arm,s in summaries.items():
        lines.append(f"{arm:20}  {s['mean_net_reward']:.3f} [{s['net_reward_ci95'][0]:.3f}, {s['net_reward_ci95'][1]:.3f}]")
    lines.extend(["", "All model calls used saved Codex ChatGPT sign-in, with zero exposed tools.",
        "Rationales are prospective model-reported justifications, not verified accounts of internal computation.",
        "", "Limits:"]+["- "+x for x in report_value["limitations"]])
    (root/"RESULTS.txt").write_text("\n".join(lines)+"\n")
    print(json.dumps({"status":status['status'],"summary":summaries,"audit":dict(audit)}))
    return report_value


def plot(root,curves,summaries,indices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5),gridspec_kw={"width_ratios":[1.45,1]})
    colors={"luna-high":"#5B63D3","terra-high":"#DA8F24","sol-low":"#92B8B0","sol-medium":"#4A9A8B",
            "sol-high":"#1A7264","sol-xhigh":"#063F38","random":"#888888","knn-sar":"#B64F66","immediate-stop":"#333333"}
    weights=np.array([np.bincount(row,minlength=indices.shape[1]) for row in indices],dtype=float)/indices.shape[1]
    for arm in curves:
        array=np.asarray(curves[arm]);mean=array.mean(axis=0)
        lo,hi=np.quantile(weights@array,[.025,.975],axis=0)
        ax.plot(range(BUDGET+1),mean,label=arm,color=colors[arm],linestyle="--" if arm in ("random","knn-sar","immediate-stop") else "-")
        ax.fill_between(range(BUDGET+1),lo,hi,color=colors[arm],alpha=.07)
    ax.set(xlabel="Measurement allowance (terminal reward held after STOP)",ylabel="Mean net reward",xticks=[0,20,50,75])
    ax.legend(frameon=False,ncol=2,fontsize=8)
    names=list(summaries)
    for i,name in enumerate(names):
        s=summaries[name];ci=s["net_reward_ci95"]
        bx.errorbar(s["mean_net_reward"],i,xerr=[[s["mean_net_reward"]-ci[0]],[ci[1]-s["mean_net_reward"]]],fmt="o",color=colors[name],capsize=3)
    bx.set(yticks=range(len(names)),yticklabels=names,xlabel="Final net reward (95% CI)");bx.invert_yaxis()
    fig.suptitle(f"100 source groups · up to {BUDGET} turns · cost {ASSAY_COST} per assay · Codex subscription",fontweight="bold")
    fig.tight_layout();fig.savefig(root/"comparison.png",dpi=200);fig.savefig(root/"comparison.svg");plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True);p.add_argument("--require-complete",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    a=p.parse_args();report(a.root,a.require_complete,workers=a.workers)
