"""Read the frozen, reviewed endpoint archive without modifying its records."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sqlite3
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path

VERSION = "multienv-top-decile-intersection-v1"
PRIMARY_FIELDS = ("p_activity", "relation", "p_activity_lower", "p_activity_upper",
                  "p_activity_lower_strict", "p_activity_upper_strict")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def top_decile(values, direction):
    """Nearest-rank ceil(n/10), including ties, over distinct exact-valued nodes."""
    if direction not in ("lower", "higher"):
        raise ValueError("A secondary objective needs an explicit lower/higher direction")
    if not values:
        return set(), None
    for value in values.values():
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("Percentiles require finite exact values")
    threshold = sorted(values.values(), reverse=direction == "higher")[(len(values) + 9) // 10 - 1]
    members = {node for node, value in values.items() if near(value, threshold)
               or (value < threshold if direction == "lower" else value > threshold)}
    return members, threshold


def clean(text):
    return " ".join(re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1])), text or "").split())


def scale(unit):
    """Comparable canonical units; unknown/qualified units remain unrankable."""
    u = clean(unit).replace("µ", "u").replace("μ", "u")
    molar = {"M": 1e9, "mol/L": 1e9, "mol/l": 1e9, "mM": 1e6,
             "uM": 1e3, "umol/L": 1e3, "nM": 1., "nmol/L": 1., "pM": 1e-3}
    if u in molar:
        return "nM", molar[u], False
    if u in ("pKi", "pKd", "pIC50", "pEC50", "pKi (dimensionless)"):
        return "nM", 1., True
    if u in ("min", "h", "hr"):
        return "min", 60. if u in ("h", "hr") else 1., False
    mass = {"ug/mL": 1., "ug/ml": 1., "mg/mL": 1000., "ng/mL": .001, "ng/ml": .001}
    if u in mass:
        return "ug/mL", mass[u], False
    allowed = {"%", "dimensionless", "unitless", "ratio", "dimensionless ratio", "fold",
               "mL/min/kg", "L/h/kg", "L/kg", "uL/min/mg", "uL/min/10^6 cells", "ng/g",
               "nm/s", "10^-6 cm/s", "uM · h", "fpKi", "°C"}
    return (u, 1., False) if u in allowed else (None, None, False)


def numeric_record(row):
    if row["value_kind"] not in ("numeric", "mean_uncertainty"):
        return None
    unit, factor, from_p = scale(row["unit"])
    relation = row["relation"]
    if unit is None or relation not in ("=", "<", "<=", ">", ">="):
        return None
    try:
        value = float(row["numeric_value"])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    if from_p:
        try:
            value = 10 ** (9 - value)
        except OverflowError:
            return None
        relation = {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(relation, relation)
    else:
        value *= factor
    return dict(value=value, relation=relation, unit=unit) if math.isfinite(value) else None


def resolve_exact(records):
    """Do not average conflicts or turn censoring/approximation into exact values."""
    numeric = [r["canonical_numeric"] for r in records if r.get("canonical_numeric")]
    exact = [r["value"] for r in numeric if r["relation"] == "="]
    if not exact:
        return None, "no_exact_value"
    v = exact[0]
    if any(not near(v, x) for x in exact[1:]):
        return None, "conflicting_exact_values"
    for r in numeric:
        b, rel = r["value"], r["relation"]
        if ((rel in (">", ">=") and v < b and not near(v, b))
                or (rel in ("<", "<=") and v > b and not near(v, b))
                or (rel in ("<", ">") and near(v, b))):
            return None, "exact_bound_conflict"
    return v, None


def resolve_interval(records):
    """Intersect consistent reported bounds; quarantine conflicting point values."""
    exact, reason = resolve_exact(records)
    if reason not in (None, "no_exact_value"):
        return None, reason
    lo, hi, ls, us = -math.inf, math.inf, False, False
    seen = False
    for record in records:
        r = record.get("canonical_numeric")
        if not r:
            continue
        seen = True
        v, rel = r["value"], r["relation"]
        if rel == "=":
            lo, hi, ls, us = v, v, False, False
            break  # resolve_exact already checked every bound.
        if rel.startswith(">"):
            if v > lo and not near(v, lo):
                lo, ls = v, rel == ">"
            elif near(v, lo):
                ls = ls or rel == ">"
        elif rel.startswith("<"):
            if v < hi and not near(v, hi):
                hi, us = v, rel == "<"
            elif near(v, hi):
                us = us or rel == "<"
    if not seen:
        return None, "no_numeric_interval"
    if lo > hi and not near(lo, hi) or near(lo, hi) and (ls or us):
        return None, "incompatible_bounds"
    return dict(lower=None if lo == -math.inf else lo, upper=None if hi == math.inf else hi,
                lower_strict=ls, upper_strict=us), None


def ranked_decile(intervals, direction):
    """Exact worst/best rank envelopes with ties; independent interval uncertainty.

    Rank is 1 + number strictly better. Guaranteed means top-k in every
    assignment consistent with the bounds; possible means top-k in at least one.
    The reference population is all distinct nodes with a usable interval.
    """
    if direction not in ("lower", "higher"):
        raise ValueError("Choose lower or higher explicitly")
    oriented = {}
    for node, interval in intervals.items():
        lo = -math.inf if interval["lower"] is None else interval["lower"]
        hi = math.inf if interval["upper"] is None else interval["upper"]
        ls, us = interval.get("lower_strict", False), interval.get("upper_strict", False)
        if math.isnan(lo) or math.isnan(hi) or lo > hi or lo == hi and (ls or us):
            raise ValueError("Invalid measurement interval")
        if direction == "lower":
            lo, hi, ls, us = -hi, -lo, us, ls
        oriented[node] = lo, hi, ls, us
    n = len(oriented)
    if not n:
        return dict(population=0, nominal_top_count=0, guaranteed=[], possible=[], ambiguous=[], cutoff=None)
    k = (n + 9) // 10
    lows = sorted(v[0] for v in oriented.values())
    uppers = sorted(v[1] for v in oriented.values())
    open_lows = sorted(v[0] for v in oriented.values() if v[2])
    guaranteed, possible = [], []
    for node, (lo, hi, ls, us) in oriented.items():
        # Rank comparisons use exact stored floating values; ties are inclusive.
        may_beat = n - bisect_right(uppers, lo) - int(hi > lo)
        must_beat = n - bisect_right(lows, hi)
        eq = lows if us else open_lows
        must_beat += bisect_right(eq, hi) - bisect_left(eq, hi)
        if may_beat < k:
            guaranteed.append(node)
        if must_beat < k:
            possible.append(node)
    low_cut, high_cut = lows[-k], uppers[-k]
    if direction == "lower":
        low_cut, high_cut = -high_cut, -low_cut
    cutoff = dict(lower=low_cut if math.isfinite(low_cut) else None,
                  upper=high_cut if math.isfinite(high_cut) else None)
    g, p = set(guaranteed), set(possible)
    if not g <= p:
        raise AssertionError("Guaranteed ranks must be possible")
    return dict(population=n, nominal_top_count=k, guaranteed=sorted(g), possible=sorted(p),
                ambiguous=sorted(p - g), cutoff=cutoff)


def load_archive(project):
    project = Path(project)
    root = project / "research/2026-11-26-secondary-endpoint-screen"
    deliver = root / "deliverables"
    roster = {r["environment_id"]: r for r in json.loads((root / "roster.json").read_text())["environments"]}
    parent = json.loads((project / "harness/gap95-panel-20261122/manifest.private.json").read_text())["environments"]
    elite = {eid: r for eid, r in parent.items() if r["stratum"] == "gap95"}
    excluded = {(r["source_id"], r["endpoint_id"]) for r in csv.DictReader(
        (deliver / "secondary_endpoint_definition_exclusions.csv").open())}
    endpoints = defaultdict(dict)
    database = deliver / "secondary_endpoints.sqlite"
    db = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    query = """SELECT l.environment_id,l.node_id,l.environment_smiles,l.mapping_status,o.*
        FROM environment_links l JOIN observations o USING(observation_id)
        WHERE l.mapping_status='primary_verified' AND l.relation_to_primary='secondary'
        AND o.value_kind!='missing' AND o.endpoint_count_exclusion=''
        ORDER BY l.environment_id,o.source_id,o.endpoint_id,l.node_id,o.observation_id"""
    for raw in db.execute(query):
        r = dict(raw)
        if (r["source_id"], r["endpoint_id"]) in excluded:
            continue
        numeric = numeric_record(r)
        # Preserve distinct experimental conditions and unconvertible units.
        unit = numeric["unit"] if numeric else clean(r["unit"])
        condition = clean(r["conditions"])
        key = fingerprint([r["source_id"], r["endpoint_id"], unit, condition])[:20]
        table = endpoints[r["environment_id"]]
        if key not in table:
            table[key] = dict(key=key, source_id=r["source_id"], source_endpoint_id=r["endpoint_id"],
                name=clean(r["endpoint"]), target=clean(r["target"]), category=r["category"],
                unit=unit, conditions=condition, source_url=r["source_url"], measurements={})
        record = {k: r[k] for k in ("observation_id", "raw_value", "numeric_value", "relation", "unit",
            "value_kind", "category_definitions", "source_url", "source_table", "source_row",
            "source_value_column", "source_line_start", "source_line_end", "source_sha256", "environment_smiles")}
        record["canonical_numeric"] = numeric
        table[key]["measurements"].setdefault(r["node_id"], []).append(record)
    db.close()
    for table in endpoints.values():
        for endpoint in table.values():
            exact, issues, intervals = {}, {}, {}
            for node, records in endpoint["measurements"].items():
                value, reason = resolve_exact(records)
                if reason:
                    issues[node] = reason
                else:
                    exact[node] = value
                interval, interval_reason = resolve_interval(records)
                if interval is not None:
                    intervals[node] = interval
                elif interval_reason:
                    issues[node] = interval_reason
            endpoint.update(exact_values=exact, intervals=intervals, ranking_exclusions=issues)
    return roster, elite, dict(endpoints), dict(database=str(database), database_sha256=digest(database),
        roster_sha256=digest(root / "roster.json"),
        definition_exclusions_sha256=digest(deliver / "secondary_endpoint_definition_exclusions.csv"),
        elite_panel_sha256=digest(project / "harness/gap95-panel-20261122/manifest.private.json"))


def load_primary(project, row):
    path = Path(project) / "bindingdb_campaigns" / row["environment_file"]
    if digest(path) != row["environment_sha256"]:
        raise ValueError(f"Primary environment hash changed: {row['environment_id']}")
    return json.loads(path.read_text())


def primary_values(data):
    return {n["id"]: n["measurement"]["p_activity"] for n in data["nodes"]
            if n["measurement"].get("p_activity") is not None and n["measurement"].get("relation", "=") == "="}


def primary_intervals(data):
    result = {}
    for node in data["nodes"]:
        m = node["measurement"]
        if m.get("p_activity") is not None:
            result[node["id"]] = dict(lower=m["p_activity"], upper=m["p_activity"], lower_strict=False, upper_strict=False)
        else:
            result[node["id"]] = dict(lower=m.get("p_activity_lower"), upper=m.get("p_activity_upper"),
                lower_strict=m.get("p_activity_lower_strict", False), upper_strict=m.get("p_activity_upper_strict", False))
    return result
