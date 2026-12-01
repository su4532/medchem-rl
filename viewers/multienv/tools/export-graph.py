"""Export connectivity and a deterministic layout without altering run evidence."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    env = json.loads(args.environment.read_text())
    trajectory = json.loads(args.trajectory.read_text())
    ids = {n["node_id"]: n["compound_id"] for n in trajectory["nodes"]}
    assert set(ids) == {n["id"] for n in env["nodes"]}
    edges = sorted({tuple(sorted((ids[e["source"]], ids[e["target"]]))) for e in env["edges"]})
    assert len(edges) == len(env["edges"])
    count = len(ids)
    rng = random.Random(20261130)
    positions = {i: [rng.uniform(0, 900), rng.uniform(0, 640)] for i in sorted(ids.values())}
    k = math.sqrt(900 * 640 / count)
    # Fruchterman–Reingold, using only topology, never potency or secondary labels.
    for iteration in range(450):
        delta = {i: [0.0, 0.0] for i in positions}
        for i in positions:
            for j in range(i + 1, count + 1):
                dx, dy = positions[i][0] - positions[j][0], positions[i][1] - positions[j][1]
                d = max(math.hypot(dx, dy), 0.01)
                force = k * k / d
                for axis, value in enumerate((dx, dy)):
                    shift = value / d * force
                    delta[i][axis] += shift
                    delta[j][axis] -= shift
        for i, j in edges:
            dx, dy = positions[i][0] - positions[j][0], positions[i][1] - positions[j][1]
            d = max(math.hypot(dx, dy), 0.01)
            force = d * d / k
            for axis, value in enumerate((dx, dy)):
                shift = value / d * force
                delta[i][axis] -= shift
                delta[j][axis] += shift
        temperature = 24 * (1 - iteration / 450) ** 1.4 + 0.03
        for i in positions:
            size = max(math.hypot(*delta[i]), 0.01)
            for axis in range(2):
                positions[i][axis] += delta[i][axis] / size * min(size, temperature)
    limits = [(min(p[a] for p in positions.values()), max(p[a] for p in positions.values())) for a in (0, 1)]
    layout = [{"compound_id": i, "x": round(45 + (p[0] - limits[0][0]) / (limits[0][1] - limits[0][0]) * 910, 3),
               "y": round(45 + (p[1] - limits[1][0]) / (limits[1][1] - limits[1][0]) * 630, 3)} for i, p in positions.items()]
    payload = {"nodes": layout, "edges": [{"source": i, "target": j} for i, j in edges],
               "width": 1000, "height": 720,
               "layout": "Deterministic force layout from graph connectivity only; visual distance is not graph distance.",
               "environment_sha256": hashlib.sha256(args.environment.read_bytes()).hexdigest(),
               "environment_fingerprint": trajectory["environment_fingerprint"]}
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(json.dumps({"status": "PASS", "nodes": count, "edges": len(edges), "source_edges_exact": True, "layout_uses_outcomes": False}))


if __name__ == "__main__":
    main()
