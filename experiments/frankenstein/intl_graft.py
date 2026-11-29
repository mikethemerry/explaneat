"""International-plan graft (INTL_GRAFT.md). Exploratory, just for us; not for the thesis.

A hand-built four-unit leaf for the international plan x international usage signal (plan
holders with <= 2 international calls or > 13 international minutes churn), grafted with
genome_surgery.graft into each churn100 seed, the LR backbone, the deduplicated and the
standalone Frankenstein; refit only (frankenstein.py's validation-chosen L2 readout refit).

    DATABASE_URL=postgresql://localhost/explaneat_dev PYTHONHASHSEED=0 \\
        uv run python experiments/frankenstein/intl_graft.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from neat.genes import DefaultConnectionGene, DefaultNodeGene
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frankenstein as fk  # noqa: E402  (sets the churn paths)
from frankenstein import ec, gs  # noqa: E402

PLAN, CALLS, MINS = "international plan", "total intl calls", "total intl minutes"
CALLS_AT, MINS_AT = 3.0, 13.0    # catalogue knots (basis.py: ic3, im13); design choices below
MINS_SLOPE = 2.0                 # minutes step width 0.5 minute
GATE = 100.0                     # gate pre-activation for non-holders
GAM_META = fk.REPO / "experiments" / "churn_signals" / "cache" / "meta.json"
UNITS = ["calls_a", "calls_b", "mins_a", "mins_b"]


def unit_specs(data):
    """{unit: (input feature, weight on its z input, bias without gate)}; with the plan gate
    (weight on plan_z, bias term) separately. All in z-units of the split's scaler."""
    fn = list(data["feature_names"])
    mu, sc = data["scaler_mean"], data["scaler_scale"]
    c, m, p = fn.index(CALLS), fn.index(MINS), fn.index(PLAN)
    specs = {"calls_a": (CALLS, -sc[c], CALLS_AT - mu[c]),
             "calls_b": (CALLS, -sc[c], CALLS_AT - mu[c] - 1.0),
             "mins_a": (MINS, MINS_SLOPE * sc[m], MINS_SLOPE * (mu[m] - MINS_AT)),
             "mins_b": (MINS, MINS_SLOPE * sc[m], MINS_SLOPE * (mu[m] - MINS_AT) - 1.0)}
    z1, z0 = (1.0 - mu[p]) / sc[p], (0.0 - mu[p]) / sc[p]
    M = GATE / (z1 - z0)
    return specs, (M, -M * z1), fn


def intl_donor(cache, data, gate=True):
    """(donor genome, DonorSubgraph) holding the part, with readout weights 0."""
    g0, conf, _ = cache[0]
    specs, (gw, gb), fn = unit_specs(data)
    key = {n: -(fn.index(n) + 1) for n in (PLAN, CALLS, MINS)}
    template = next(n for k, n in g0.nodes.items() if k not in conf.genome_config.output_keys)
    d = copy.deepcopy(g0)
    start = max(d.nodes) + 1
    hidden, internal, readout = [], [], []
    for i, u in enumerate(UNITS):
        nid = start + i
        inp, w, b = specs[u]
        ng = DefaultNodeGene(nid)
        ng.bias = float(b + (gb if gate else 0.0))
        ng.response, ng.activation, ng.aggregation = 1.0, template.activation, template.aggregation
        d.nodes[nid] = ng
        hidden.append(nid)
        conns = [((key[inp], nid), float(w))] + ([((key[PLAN], nid), float(gw))] if gate else [])
        for k, wt in conns + [((nid, 0), 0.0)]:
            cg = DefaultConnectionGene(k)
            cg.weight, cg.enabled = wt, True
            d.connections[k] = cg
        internal += [k for k, _ in conns]
        readout.append((nid, 0))
    sub = gs.DonorSubgraph(annotation_name="intl_plan_gate" if gate else "intl_nogate",
                           genome_key=d.key, hidden_nodes=hidden,
                           entry_inputs=sorted({k[0] for k in internal}), exit_nodes=hidden,
                           internal_connections=sorted(internal), readout_connections=readout)
    return d, sub


def expected_units(data, X, gate=True):
    """The part's unit activations by formula (raw units)."""
    fn = list(data["feature_names"])
    raw = X * data["scaler_scale"] + data["scaler_mean"]
    plan, calls, mins = (raw[:, fn.index(n)] for n in (PLAN, CALLS, MINS))
    g = GATE * (plan - 1.0) if gate else 0.0
    r = lambda v: np.maximum(v, 0.0)  # noqa: E731
    return {"calls_a": r(CALLS_AT - calls + g), "calls_b": r(CALLS_AT - calls - 1.0 + g),
            "mins_a": r(MINS_SLOPE * (mins - MINS_AT) + g),
            "mins_b": r(MINS_SLOPE * (mins - MINS_AT) - 1.0 + g)}


def graft_intl(g, conf, cache, data, gate):
    d, sub = intl_donor(cache, data, gate)
    g2, rec = gs.graft(g, conf, d, sub)
    B, labels = gs.signal_basis(g2, conf, data["X_train"])
    exp = expected_units(data, data["X_train"], gate)
    for u, old in zip(UNITS, sub.hidden_nodes):
        col = labels.index(f"h:{rec['id_map'][old]}")
        err = float(np.max(np.abs(B[:, col] - exp[u])))
        if err > 1e-9:
            raise SystemExit(f"intl part unit {u} differs from its formula ({err})")
    return g2, rec


def drop_state_edges(g, conf, data):
    fn = list(data["feature_names"])
    g = copy.deepcopy(g)
    for i, n in enumerate(fn):
        if n.startswith("state:"):
            g.connections.pop((-(i + 1), 0), None)
    return g


def rule_rows(data):
    fn = list(data["feature_names"])
    raw = data["X_train"] * data["scaler_scale"] + data["scaler_mean"]
    y = np.asarray(data["y_train"]).ravel()
    plan = np.round(raw[:, fn.index(PLAN)])
    calls = np.round(raw[:, fn.index(CALLS)], 6)
    mins = raw[:, fn.index(MINS)]
    a, b = (plan == 1) & (calls <= 2), (plan == 1) & (mins > MINS_AT)
    groups = [("plan, <= 2 intl calls", a), ("plan, > 13 intl minutes", b),
              ("plan, either", a | b), ("plan, neither", (plan == 1) & ~(a | b)),
              ("no plan", plan == 0)]
    return [{"group": n, "n_train": int(m.sum()), "churn_train": int(y[m].sum()),
             "churn_rate_train": float(y[m].mean())} for n, m in groups]


COLS = ["build", "variant", "recipient_seed", "C", "val_auc_at_C", "n_readout", "train_auc",
        "test_auc", "test_auc_ci_lo", "test_auc_ci_hi", "hidden_nodes",
        "phenotype_connections_enabled",
        "d_vs_base", "d_vs_base_lo", "d_vs_base_hi", "d_vs_nogate", "d_vs_nogate_lo",
        "d_vs_nogate_hi", "d_vs_best_seed", "d_vs_best_seed_lo", "d_vs_best_seed_hi",
        "d_vs_ensemble", "d_vs_ensemble_lo", "d_vs_ensemble_hi",
        "intl_readout_weights", "intl_contrib_sd_train"]
SUM_COLS = ["statistic", "n", "median", "min", "max", "n_pos", "n_neg", "sign_p", "n_ci_above0"]
REF_COLS = ["model", "test_auc", "test_auc_ci_lo", "test_auc_ci_hi", "source"]


def main():
    ap = argparse.ArgumentParser(description="International-plan graft (INTL_GRAFT.md)")
    ap.add_argument("--out-dir", default=str(fk.RESULTS))
    ap.add_argument("--dry-run", action="store_true",
                    help="builds, checks and refits only (train); no test data read, no files")
    args = ap.parse_args()
    if "DATABASE_URL" not in os.environ:
        raise SystemExit("set DATABASE_URL=postgresql://localhost/explaneat_dev (read only)")
    torch.set_num_threads(1)
    out = Path(args.out_dir)
    from explaneat.db.base import db
    db.init_db()
    data = ec.load_data()
    runs = ec.read_runs()
    feats, _, cache = fk.load_pool(runs, data)
    val = ec.load_val_split(data)
    Xf, yf, Xv, yv, vs = val
    fpos, vpos = vs["fit_train_positions"], vs["val_train_positions"]
    Xtr, ytr = data["X_train"], data["y_train"]
    conf = cache[0][1]
    if not args.dry_run:
        fk.write(out / "intl_rule_train.csv", rule_rows(data),
                 ["group", "n_train", "churn_train", "churn_rate_train"])
    with open(fk.RESULTS / "dedup_steps.csv") as f:
        kept = {int(float(r["added"])) for r in csv.DictReader(f) if r["accepted"] == "True"}

    bases = [(f"s{s}", s, cache[s][0]) for s in ec.SEEDS]
    for name, only in (("lr-backbone", set()), ("dedup", kept), ("standalone", None)):
        g, _, _ = fk.build(fk.STANDALONE, feats, cache, only=only)
        bases.append((name, "", g))

    # train-only: every build and its refit before any test evaluation
    made = []
    for name, seed, g in bases:
        variants = [("base", g), ("intl", graft_intl(g, conf, cache, data, True)[0]),
                    ("nogate", graft_intl(g, conf, cache, data, False)[0])]
        if name in ("lr-backbone", "dedup"):
            variants.append(("intl-nostate", drop_state_edges(variants[1][1], conf, data)))
        for var, gg in variants:
            _, A, _, _ = fk.readout(gg, conf, Xtr)
            C, v, vauc, _ = fk.choose_C(A[fpos], yf, A[vpos], yv)
            gr, ri = fk.refit(gg, conf, Xtr, ytr, C)
            made.append((name, seed, var, gr, C, vauc, ri))
            print(f"   {name} {var}: C {C} val AUC {vauc:.4f}", flush=True)

    if args.dry_run:
        print("DRY RUN: nothing evaluated on test, nothing written")
        return
    boot = ec.bootstrap_indices(len(data["y_test"]))
    comp, p_ref, best = fk.comparators(cache, runs, data, boot, conf)
    rows, p = [], {}
    for name, seed, var, gr, C, vauc, ri in made:
        m, p[(name, var)] = ec.evaluate(gr, conf, data, boot)
        keys, A, _, w = fk.readout(gr, conf, Xtr)
        top = sorted(k for k in keys if k[0] > 0)[-4:] if var != "base" else []
        idx = [keys.index(k) for k in top]
        rows.append({"build": name, "variant": var, "recipient_seed": seed, "C": C,
                     "val_auc_at_C": vauc, "n_readout": ri["n_readout"], **m,
                     "intl_readout_weights": ";".join(f"{w[i]:.6g}" for i in idx),
                     "intl_contrib_sd_train": float(np.std(A[:, idx] @ w[idx])) if idx else ""})
    for r in rows:
        k = (r["build"], r["variant"])
        pairs = [("best_seed", p_ref["best"]), ("ensemble", p_ref["ensemble10"])]
        if r["variant"] != "base":
            pairs.append(("base", p[(r["build"], "base")]))
        if r["variant"] == "intl":
            pairs.append(("nogate", p[(r["build"], "nogate")]))
        for nm, pr in pairs:
            d, lo, hi = ec.paired_delta(data, p[k], pr, boot)
            r.update({f"d_vs_{nm}": d, f"d_vs_{nm}_lo": lo, f"d_vs_{nm}_hi": hi})
        print(f"{r['build']:12s} {r['variant']:13s} test {r['test_auc']:.4f} "
              f"d_base {r.get('d_vs_base', 0):+.4f} d_best {r['d_vs_best_seed']:+.4f}")

    summ = []
    seeds = [r for r in rows if r["build"] in {f"s{x}" for x in ec.SEEDS}]
    for var in ("base", "intl", "nogate"):
        for col in ["test_auc"] + [c for c in ("d_vs_base", "d_vs_nogate", "d_vs_best_seed",
                                               "d_vs_ensemble")]:
            rr = [r for r in seeds if r["variant"] == var and col in r]
            if not rr:
                continue
            d = np.array([r[col] for r in rr])
            o = {"statistic": f"seeds {var} {col}", "n": len(d), "median": float(np.median(d)),
                 "min": float(d.min()), "max": float(d.max())}
            if col != "test_auc":
                npos, nneg = int((d > 0).sum()), int((d < 0).sum())
                o.update(n_pos=npos, n_neg=nneg,
                         sign_p=binomtest(npos, npos + nneg, 0.5).pvalue if npos + nneg else "",
                         n_ci_above0=int(sum(r[f"{col}_lo"] > 0 for r in rr)))
            summ.append(o)

    refs = [{"model": r["model"], "test_auc": r["test_auc"], "test_auc_ci_lo": r["test_auc_ci_lo"],
             "test_auc_ci_hi": r["test_auc_ci_hi"], "source": r.get("source", "")}
            for r in comp if r["model"] in (f"churn100-s{best}", "ensemble10")]
    with open(fk.BENCHMARKS_CSV) as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "churn" and r["model_key"] in ("ebm", "gb", "lr_l2"):
                refs.append({"model": f"benchmarks:{r['model_key']}",
                             "test_auc": float(r["test_value"]),
                             "test_auc_ci_lo": float(r["ci_lo"]), "test_auc_ci_hi": float(r["ci_hi"]),
                             "source": "experiments/benchmarks/benchmarks.csv"})
    gam = json.loads(GAM_META.read_text())["gam"]
    refs.append({"model": "catalogue ridge on the signal list", "test_auc": gam["auc_test"],
                 "source": "experiments/churn_signals/cache/meta.json"})
    fk.write(out / "intl_conditions.csv", rows, COLS)
    fk.write(out / "intl_summary.csv", summ, SUM_COLS)
    fk.write(out / "intl_references.csv", refs, REF_COLS)


if __name__ == "__main__":
    main()
