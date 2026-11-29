"""Four realisations of one Churn signal, for the Chapter 7 Experiment 3 figure (train only; read only).

Selection (fixed before plotting; train data only):
1. The alias graph: the 22 parts of the knockout-and-rescue pool (rescue2_selection.csv, kind leaf), with an
   edge between two parts of different networks whose train logit contributions correlate at r >= 0.9
   (the pair rows' r_ok).
2. The largest connected group, counted in networks (ties: more parts, then the lowest sorted part).
3. One part per network; then four parts with distinct hidden-unit counts, keeping, where two share a count,
   the one with the higher train restore gain (ties: lower seed).

For each chosen part (run_rescue2.load_pool: the part's subgraph and its own genome), records
- the subgraph: input, hidden and output nodes with their depths, every connection with its weight, and the
  hidden-node biases (genome_surgery.DonorSubgraph);
- its response: its logit contribution (genome_surgery.readout_contribution, the part alone, computed with
  its own genome) on a grid of daytime usage (2.5th to 97.5th train percentile, 61 points), at three levels of
  evening usage (the 10th, 50th and 90th train percentiles), every other input at its training median. Both
  columns of an aliased usage variable (minutes, charge; identical after z-scoring) are set together.

Writes alias_examples.json.

    DATABASE_URL=postgresql://localhost/explaneat_dev PYTHONHASHSEED=0 \\
        uv run python experiments/churn/alias_examples.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

import ext_common as ec
import run_rescue2 as r2
from ext_common import gs

HERE = Path(__file__).resolve().parent
OUT = HERE / "alias_examples.json"
MIN_R = 0.9                    # the knockout-and-rescue alias threshold
N_SHOW = 4                     # design choice: four realisations
GRID = 61                      # design choice
GRID_Q = (2.5, 97.5)           # design choice: daytime usage range, train percentiles
EVE_Q = (10, 50, 90)           # design choice: evening usage levels, train percentiles
DAY = ("total day minutes", "total day charge")
EVE = ("total eve minutes", "total eve charge")


def select():
    with open(HERE / "rescue2_selection.csv") as f:
        rows = list(csv.DictReader(f))
    leaves = {(int(r["seed"]), r["feature"]): r for r in rows if r["kind"] == "leaf"}
    adj = {k: set() for k in leaves}
    for r in rows:
        if r["kind"] == "pair" and r["r_ok"] == "True":
            a = (int(r["recipient_seed"]), r["recipient_feature"])
            b = (int(r["donor_seed"]), r["donor_feature"])
            adj[a].add(b)
            adj[b].add(a)
    seen, groups = set(), []
    for k in sorted(adj):
        if k in seen:
            continue
        comp, stack = set(), [k]
        while stack:
            x = stack.pop()
            if x not in comp:
                comp.add(x)
                stack += sorted(adj[x] - comp)
        seen |= comp
        groups.append(sorted(comp))
    best = sorted(groups, key=lambda g: (-len({s for s, _ in g}), -len(g), g))[0]
    per_net = {}
    for s, n in best:
        cur = per_net.get(s)
        g = float(leaves[(s, n)]["train_restore_gain"])
        if cur is None or g > float(leaves[cur]["train_restore_gain"]):
            per_net[s] = (s, n)
    by_h = {}
    for k in sorted(per_net.values()):
        h = int(leaves[k]["n_hidden"])
        g = float(leaves[k]["train_restore_gain"])
        if h not in by_h or g > float(leaves[by_h[h]]["train_restore_gain"]):
            by_h[h] = k
    chosen = [by_h[h] for h in sorted(by_h)]
    if len(chosen) < N_SHOW:
        raise SystemExit(f"only {len(chosen)} distinct hidden-unit counts in the largest group")
    chosen = chosen[:N_SHOW]
    return best, chosen, leaves


def depths(sub, inputs):
    nodes = set(sub.hidden_nodes)
    preds = {}
    for a, b in sub.internal_connections:
        preds.setdefault(b, []).append(a)
    memo = {}

    def d(n):
        if n in inputs:
            return 0
        if n not in memo:
            memo[n] = 1 + max((d(p) for p in preds.get(n, [])), default=0)
        return memo[n]
    return {n: d(n) for n in nodes}


def main():
    torch.set_num_threads(1)
    from explaneat.db.base import db
    db.init_db()
    data = ec.load_data()
    group, chosen, leaf_rows = select()
    pool = {(L["seed"], L["name"]): L for L in r2.load_pool(ec.read_runs(), data)}
    X = data["X_train"]
    fn = list(data["feature_names"])
    mu, sc = data["scaler_mean"], data["scaler_scale"]
    med = np.median(X, axis=0)
    day_i, eve_i = [fn.index(c) for c in DAY], [fn.index(c) for c in EVE]
    day_raw = X[:, day_i[0]] * sc[day_i[0]] + mu[day_i[0]]
    eve_raw = X[:, eve_i[0]] * sc[eve_i[0]] + mu[eve_i[0]]
    day_grid = np.linspace(*np.percentile(day_raw, GRID_Q), GRID)
    eve_levels = np.percentile(eve_raw, EVE_Q)

    def z_of(i, raw):
        return (raw - mu[i]) / sc[i]

    parts = []
    for key in chosen:
        L = pool[key]
        sub, g, cfg = L["sub"], L["genome"], L["config"]
        inputs = set(cfg.genome_config.input_keys)
        dep = depths(sub, inputs)
        edges = [{"from": int(a), "to": int(b), "w": float(g.connections[(a, b)].weight)}
                 for a, b in sorted(sub.internal_connections + sub.readout_connections)]
        curves = []
        for ev in eve_levels:
            Xg = np.tile(med, (GRID, 1))
            for i in day_i:   # the z of the minutes column, for both aliased columns
                Xg[:, i] = z_of(day_i[0], day_grid)
            for i in eve_i:
                Xg[:, i] = z_of(eve_i[0], ev)
            s, _, _ = gs.readout_contribution(g, cfg, Xg, sub.readout_connections, sub.input_output_connections)
            curves.append([float(v) for v in s])
        lr = leaf_rows[key]
        parts.append({
            "seed": key[0], "name": key[1], "n_hidden": len(sub.hidden_nodes),
            "train_restore_gain": float(lr["train_restore_gain"]),
            "inputs": [{"id": int(i), "feature": fn[-int(i) - 1]} for i in sorted(sub.entry_inputs)],
            "hidden": [{"id": int(n), "depth": int(dep[n]), "bias": float(g.nodes[n].bias)}
                       for n in sorted(sub.hidden_nodes)],
            "edges": edges, "eve_curves": curves})
    out = {"rule": __doc__.split("For each chosen part")[0].strip(),
           "group": [{"seed": s, "name": n} for s, n in group],
           "day_minutes": [float(v) for v in day_grid],
           "eve_minutes_levels": [float(v) for v in eve_levels], "eve_quantiles": list(EVE_Q),
           "parts": parts}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT}: " + ", ".join(f"s{p['seed']} {p['name']} ({p['n_hidden']} hidden)" for p in parts))


if __name__ == "__main__":
    main()
