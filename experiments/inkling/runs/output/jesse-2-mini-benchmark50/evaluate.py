"""Run the frozen benchmark's seed 1 with the trained JESSE 2 Mini adapter."""
import argparse
import asyncio
from collections import Counter
import fcntl
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
from statistics import mean
import sys
import time

import tinker

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
BENCHMARK = ROOT/"medchem-rl/output/canonical-frontier30-largest50-20261208"
ARCHIVE = ROOT/"medchem-rl/output/canonical-frontier30-final-20261207"
PROTOCOL = ROOT/"medchem-rl/output/canonical-frontier30-prompt-preview-20261207-v2/source/inkling"
sys.path.insert(0,str(PROTOCOL))
from environment import Episode, InvalidAction, parse
from run import messages, checked_score
from worker import encode, decode, response_limit, sample_json

FREE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SEED = 1
SEED_DOMAIN = "canonical-frontier30-final-20261207"
TRAINING_ENVIRONMENT = "bindingdb_patents_1c469893c88fa0a1__dc0845c802bc"
CONCURRENCY = 32
DISK_HEADROOM = 4 * 1024**3
SETTINGS = dict(model=FREE_MODEL, effort=0.2, max_sequence_tokens=65536, max_new_tokens=16384,
                temperature=1.0, top_p=1.0, top_k=-1, sample_timeout_seconds=1800)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",",":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)


def save(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    raw = json_bytes(value)
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=4, mtime=0)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


def status(phase, **fields):
    save(OUT/"progress.json",dict(phase=phase,updated_at=time.time(),**fields))


def prepare():
    panel_path = BENCHMARK/"panel.private.json"
    panel = read(panel_path)
    verified = read(BENCHMARK/"verified-replicates.private.json")
    assert verified["status"] == "complete"
    assert verified["panel_sha256"] == digest(panel_path.read_bytes())
    selected = panel["environments"]
    assert panel["assay_budget_percent"] == 30 and len(selected) == 50
    assert len({x["patent_family_id"] for x in selected}) == len({x["environment_id"] for x in selected}) == 50
    prior = read(ROOT/"output/jesse-2-mini-rorgamma-transfer/66-confirm12/confirmation.json")
    checkpoint = prior["plan"]["source"]
    cases, audits = {}, []
    for entry in selected:
        eid = entry["environment_id"]
        input_file, graph_file = (ROOT/entry[k] for k in ("approved_input","graph_path"))
        assert digest(input_file.read_bytes()) == entry["input_sha256"]
        assert digest(graph_file.read_bytes()) == entry["graph_sha256"]
        row, graph = read(input_file), read(graph_file)
        assert row["environment_id"] == eid
        assert row["total_budget"] == entry["assay_allowance_including_start"] == 30*len(graph["nodes"])//100
        comparison = f"episodes/seed-{SEED}/inkling/{eid}/result.private.json"
        assert digest((ARCHIVE/comparison).read_bytes()) == verified["sha256_by_result"][comparison]
        baseline = read(ARCHIVE/comparison)
        ep = Episode(row,graph)
        assert baseline["status"] == "complete" and baseline["seed"] == SEED
        assert baseline["environment_id"] == eid and baseline["arm"] == "inkling"
        assert ep.score()["elite_count"] == baseline["elite_count"] == entry["elite_count"]
        assert baseline["measured_compound_ids"][0] == row["start_id"]
        assert baseline["total_budget"] == row["total_budget"]
        public = messages(ep)
        raw = json_bytes(public)
        for hidden in ("AGENTS.md","<environment_context>","id_key","elite_count","provenance_group"):
            assert hidden not in raw.decode()
        _, prompt, _ = encode(public, SETTINGS)
        ids = prompt.to_ints()
        audits.append(dict(environment_id=eid, input_sha256=entry["input_sha256"],
          graph_sha256=entry["graph_sha256"], archived_baseline_sha256=verified["sha256_by_result"][comparison],
          starting_input_sha256=digest(json_bytes(ids)), initial_tokens=len(ids), rank=entry["rank"],
          budget=row["total_budget"]-1, protein_sequence_present=bool(row["public_context"].get("assayed_protein"))))
        cases[eid] = (row,graph,baseline)
    assert TRAINING_ENVIRONMENT in cases
    plan = dict(panel=panel["panel_id"], panel_sha256=digest(panel_path.read_bytes()), seed=SEED,
                source=checkpoint, training_environment=TRAINING_ENVIRONMENT, concurrency=CONCURRENCY,
                settings=SETTINGS, seed_domain=SEED_DOMAIN, protocol_sources={f:digest((PROTOCOL/f).read_bytes())
                    for f in ("environment.py","parent_environment.py","run.py","worker.py")},
                sdk_versions={n:importlib.metadata.version(n) for n in ("tinker","tml-renderers","numpy","torch")},
                source_sha256=digest(Path(__file__).read_bytes()), inputs=audits)
    return cases, plan


def request_for(ep, feedback, eid, turn):
    public = messages(ep,feedback)
    renderer,prompt,parser = encode(public,SETTINGS)
    ids = prompt.to_ints()
    h = hashlib.sha256(f"{SEED_DOMAIN}:{SEED}:{eid}:{turn}".encode()).digest()
    model_seed = int.from_bytes(h[:8],"big") % (2**31-1)
    params = tinker.SamplingParams(max_tokens=response_limit(len(ids),SETTINGS),
        temperature=SETTINGS["temperature"],top_p=SETTINGS["top_p"],top_k=SETTINGS["top_k"],
        stop=renderer.stop(),seed=model_seed)
    receipt = dict(messages_sha256=digest(json_bytes(public)),input_ids_sha256=digest(json_bytes(ids)),
                   input_tokens=len(ids),sampling_params=sample_json_params(params))
    return renderer,prompt,parser,params,receipt


def sample_json_params(params):
    return params.model_dump(mode="json")


def apply(ep, feedback, renderer, parser, raw):
    sequence, = raw["sequences"]
    if sequence["stop_reason"] != "stop":
        ep.ending = "output_limit"
    else:
        try:
            text,_ = decode(renderer,parser,raw)
            ep.step(parse(text))
            feedback.clear()
        except (ValueError, TypeError) as err:
            feedback.append(dict(error=str(err),remaining_corrections=2-len(feedback)))
            if len(feedback) == 3:
                ep.ending = "protocol_failure"


async def evaluate(sampler, eid, row, graph, plan, limit):
    folder = OUT/"episodes"/eid
    summary = folder/"result.json"
    if summary.exists():
        return read(summary)
    ep = Episode(row,graph)
    feedback = []
    turn = 0
    while not ep.terminal:
        if turn >= 3*row["additional_budget"]:
            raise RuntimeError("Allowance for correction attempts was exceeded")
        dirpath = folder/"turns"
        archived = dirpath/f"{turn:04d}.json.gz"
        pending = dirpath/f"{turn:04d}.pending.json"
        renderer,prompt,parser,params,request = request_for(ep,feedback,eid,turn)
        if archived.exists():
            recorded = read(archived)
            assert recorded["request"] == request and recorded["checkpoint"] == plan["source"]
            raw = recorded["response"]
        else:
            if pending.exists():
                raise RuntimeError(f"Unresolved request {eid} at turn {turn}")
            async with limit:
                if shutil.disk_usage(OUT).free < DISK_HEADROOM:
                    raise RuntimeError("Shared benchmark volume has less than 4 GiB free")
                save(pending,dict(checkpoint=plan["source"],request=request,started=time.time()))
                if turn == 0:
                    save(folder/"initial-prompt.json.gz",dict(messages=messages(ep,feedback),input_ids=prompt.to_ints()))
                start = time.monotonic()
                response = await asyncio.wait_for(sampler.sample(prompt=prompt,num_samples=1,sampling_params=params),
                                                  SETTINGS["sample_timeout_seconds"])
                raw = sample_json(response)
                save(archived,dict(checkpoint=plan["source"],request=request,response=raw,seconds=time.monotonic()-start))
        pending.unlink(missing_ok=True)
        apply(ep,feedback,renderer,parser,raw)
        turn += 1
        save(folder/"progress.json",dict(calls=turn,assays=len(ep.measured)-1,budget=row["additional_budget"],
                                         ending=ep.terminal))
    result = dict(checked_score(ep), status="complete", environment_id=eid, seed=SEED, calls=turn,
                  assays_used=len(ep.measured)-1, checkpoint=plan["source"])
    save(summary,result)
    return result


def compare(results, cases, plan):
    pairs = []
    for eid,result in results.items():
        baseline = cases[eid][2]
        assert result["elite_count"] == baseline["elite_count"]
        assert result["starting_elite_recall_percent"] == baseline["starting_elite_recall_percent"]
        pairs.append(dict(environment_id=eid, target=cases[eid][0]["target"],
                     assay_budget=result["total_budget"]-1, elites=result["elite_count"],
                     untrained_elites=baseline["elite_recovered"], overfit_elites=result["elite_recovered"],
                     untrained_recall=baseline["elite_recall_percent"], overfit_recall=result["elite_recall_percent"],
                     untrained_termination=baseline["termination"], overfit_termination=result["termination"],
                     untrained_assays=baseline["measurements"]-1, overfit_assays=result["assays_used"]))

    def metrics(cohort):
        if not cohort:
            return None
        return dict(n=len(cohort), untrained_mean=mean(p["untrained_recall"] for p in cohort),
                    overfit_mean=mean(p["overfit_recall"] for p in cohort),
                    gain_percentage_points=mean(p["overfit_recall"]-p["untrained_recall"] for p in cohort),
                    overfit_endings=Counter(p["overfit_termination"] for p in cohort))

    return dict(plan=plan, completed=len(pairs), expected=len(cases), pairs=pairs, all_environments=metrics(pairs),
                excluding_training=metrics([p for p in pairs if p["environment_id"]!=TRAINING_ENVIRONMENT]))


async def run(cases, plan):
    rest = tinker.RestClient()
    capabilities = await rest.get_server_capabilities()
    supported = next((m for m in capabilities.supported_models if m.model_name==FREE_MODEL),None)
    assert supported and supported.sampleable and supported.max_context_length==SETTINGS["max_sequence_tokens"]
    search = tinker.types.SessionSearchRequest(owner=tinker.types.AccessibleSearchOwner(),
        statuses=[tinker.types.ActiveSessionStatusQuery()],limit=100)
    sessions = await rest.search_sessions(search)
    if sessions.next_cursor is not None:
        raise RuntimeError("Unable to verify active trainers")
    for session in sessions.sessions:
        if (await rest.get_session(session.session_id)).training_run_ids:
            raise RuntimeError("Another Tinker trainer is active")
    service = tinker.ServiceClient(display_name="JESSE 2 Mini canonical 50 seed-1 evaluation")
    success = False
    try:
        status("restoring-frozen-weights",expected=len(cases))
        trainer = await asyncio.wait_for(service.create_training_client_from_state(plan["source"]),600)
        assert trainer.get_info().model_data.model_name == FREE_MODEL
        sampler = await asyncio.wait_for(trainer.save_weights_and_get_sampling_client(),600)
        status("evaluating",expected=len(cases),session_id=trainer.model_id)
        limit = asyncio.Semaphore(CONCURRENCY)
        results, failures = {}, {}

        async def one(eid,row,graph):
            try:
                results[eid] = await evaluate(sampler,eid,row,graph,plan,limit)
                save(OUT/"partial-results.json",compare(results,cases,plan))
            except Exception as error:
                failures[eid] = dict(error_type=type(error).__name__,detail=str(error))
                save(OUT/"failures.json",failures)

        await asyncio.gather(*(one(eid,row,graph) for eid,(row,graph,_) in cases.items()))
        if failures:
            status("interrupted",expected=len(cases),completed=len(results),failures=failures)
            raise RuntimeError(f"{len(failures)} environments need recovery")
        save(OUT/"report.json",compare(results,cases,plan))
        status("complete",expected=len(cases),completed=len(results))
        success = True
    finally:
        await asyncio.wait_for(service.close("success" if success else "errored"),30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cases, plan = prepare()
        receipt = OUT/"preflight.json"
        if not args.run:
            save(receipt,plan)
            print(f"Verified {len(cases)} environments and {sum(x['budget'] for x in plan['inputs'])} new assays")
        elif not (OUT/"report.json").exists():
            assert read(receipt) == plan
            try:
                asyncio.run(run(cases,plan))
            except Exception as exc:
                if not (OUT/"failures.json").exists():
                    status("interrupted",error_type=type(exc).__name__,detail=str(exc))
                raise
