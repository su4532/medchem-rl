"""Evaluator-only census; empty, censored-ambiguous, and unavailable differ."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from .data import load_archive, load_primary, primary_intervals, ranked_decile, save


def intersection(primary_rank, secondary_rank):
    certain = set(primary_rank["guaranteed"]) & set(secondary_rank["guaranteed"])
    possible = set(primary_rank["possible"]) & set(secondary_rank["possible"])
    status = ("nonempty_certified" if certain else "censoring_unresolved" if possible else "empty_certified")
    return dict(status=status, certified_joint_count=len(certain), possible_joint_count=len(possible))


def run(project, output):
    output = Path(output)
    if output.exists():
        raise ValueError("Use a new census output directory")
    roster, elite, archive, provenance = load_archive(project)
    rows, env_rows = [], []
    for number, (eid, metadata) in enumerate(sorted(roster.items()), 1):
        endpoints = archive.get(eid, {})
        if not endpoints:
            env_rows.append(dict(environment_id=eid, stratum="elite100" if eid in elite else "other",
                primary_compounds=metadata["nodes"], measured_secondary_compounds=0,
                secondary_coverage_percent=0., rankable_endpoint_conditions=0,
                lower_status="no_rankable_secondary", higher_status="no_rankable_secondary"))
            continue
        data = load_primary(project, metadata)
        primary = ranked_decile(primary_intervals(data), "higher")
        all_secondary = set().union(*(set(ep["measurements"]) for ep in endpoints.values()))
        statuses = {d: [] for d in ("lower", "higher")}
        rankable = 0
        for key, endpoint in sorted(endpoints.items()):
            if not endpoint["intervals"]:
                continue
            rankable += 1
            row = dict(environment_id=eid, stratum="elite100" if eid in elite else "other",
                document=metadata["document"], primary_target=metadata["target"],
                primary_compounds=metadata["nodes"], endpoint_key=key,
                source_id=endpoint["source_id"], source_endpoint_id=endpoint["source_endpoint_id"],
                endpoint=endpoint["name"], secondary_target=endpoint["target"], category=endpoint["category"],
                unit=endpoint["unit"], conditions=endpoint["conditions"],
                measured_secondary_compounds=len(all_secondary), secondary_coverage_percent=100*len(all_secondary)/metadata["nodes"],
                endpoint_measured_compounds=len(endpoint["measurements"]),
                endpoint_rankable_compounds=len(endpoint["intervals"]), endpoint_exact_compounds=len(endpoint["exact_values"]),
                primary_top_decile_certified=len(primary["guaranteed"]), primary_top_decile_possible=len(primary["possible"]))
            for direction in statuses:
                rank = ranked_decile(endpoint["intervals"], direction)
                result = intersection(primary, rank)
                statuses[direction].append(result["status"])
                row.update({direction + "_" + k: v for k, v in result.items()})
                row[direction + "_secondary_top_certified"] = len(rank["guaranteed"])
                row[direction + "_secondary_top_possible"] = len(rank["possible"])
                row[direction + "_cutoff_interval"] = rank["cutoff"]
            rows.append(row)
        env = dict(environment_id=eid, stratum="elite100" if eid in elite else "other",
            primary_compounds=metadata["nodes"], measured_secondary_compounds=len(all_secondary),
            secondary_coverage_percent=100*len(all_secondary)/metadata["nodes"], rankable_endpoint_conditions=rankable)
        for direction, found in statuses.items():
            env[direction + "_status"] = ("nonempty_certified" if "nonempty_certified" in found else
                "censoring_unresolved" if "censoring_unresolved" in found else
                "empty_certified" if found else "no_rankable_secondary")
        env_rows.append(env)
        if number % 100 == 0:
            print(f"Censused {number}/{len(roster)} environments", flush=True)
    summary = {}
    for group in ("all", "elite100", "other"):
        selected = [r for r in env_rows if group == "all" or r["stratum"] == group]
        eps = [r for r in rows if group == "all" or r["stratum"] == group]
        summary[group] = dict(environments=len(selected), endpoint_conditions=len(eps),
            with_measured_secondary=sum(r["measured_secondary_compounds"] > 0 for r in selected),
            lower=dict(Counter(r["lower_status"] for r in selected)),
            higher=dict(Counter(r["higher_status"] for r in selected)),
            lower_endpoint_counts=dict(Counter(r["lower_status"] for r in eps)),
            higher_endpoint_counts=dict(Counter(r["higher_status"] for r in eps)))
    save(output / "census.private.json", dict(summary=summary, provenance=provenance, environments=env_rows, endpoints=rows,
        rule="Top ceil(0.10*n) ranks with ties in each marginal population; primary uses all graph measurements, secondary uses recorded, nonconflicting numeric intervals for that endpoint and condition; no missing-value imputation.",
        direction_warning="Lower and higher are sensitivity analyses, not automatic desirability assignments. An environment status aggregates across its rankable endpoints, so it is empty only if every endpoint is empty in that direction.",
        missingness_limit="An empty recorded-data intersection does not establish emptiness among compounds without secondary measurements."))
    for name, records in (("environments.csv", env_rows), ("endpoints.csv", rows)):
        if records:
            fields = list(dict.fromkeys(k for r in records for k in r))
            with (output / name).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(records)
    save(output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.project, args.output)
