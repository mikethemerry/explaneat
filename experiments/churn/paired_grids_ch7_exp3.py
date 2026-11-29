"""Paired comparison grids for the Chapter 7 Experiment 3 tables (from committed CSVs only).

Every pair of arms within each table is compared on its units: the paired difference in test AUC
(first-listed arm minus second-listed arm), its median, the counts with the difference positive /
negative / zero, and a two-sided exact sign test on the positive and negative counts (ties
excluded; graft_fg.sign_test). Within each table, the p-values of all its comparisons are adjusted
together by Holm-Bonferroni.

- prune: the ten churn100 networks (repair.csv, fixed E = 500): prune all state edges + ft, prune
  flagged states + ft, prune all state edges (no ft), ft only, unedited.
- rescue: the 35 knockout-and-rescue cases with early stopping (kaiming_sham_cases.csv, regime es,
  from rescue2_es.csv and kaiming_sham_d2_es.csv). Refit: alias, Kaiming sham, wrong family,
  knockout, unedited; refit + ft: alias, Kaiming sham, wrong family, unedited.
- monk2: the 14 MONK-2 cases with early stopping (kaiming_sham_cases.csv, study f2, regime es).
  Refit: graft, Kaiming sham, unedited; refit + ft: graft, Kaiming sham, unedited.

Writes ch7_exp3_paired.csv.

    uv run python experiments/churn/paired_grids_ch7_exp3.py
"""

from __future__ import annotations

import csv
from itertools import combinations
from pathlib import Path

import numpy as np

from graft_fg import sign_test

HERE = Path(__file__).resolve().parent
OUT = HERE / "ch7_exp3_paired.csv"
COLS = ["table", "stage", "a", "b", "unit", "n", "median", "n_positive", "n_negative", "n_zero",
        "sign_test_p", "family_size", "p_holm"]


def read(name):
    with open(HERE / name) as f:
        return list(csv.DictReader(f))


def holm(ps):
    order = np.argsort(ps, kind="stable")
    m = len(ps)
    adj, run = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def grid(table, stage, arms, values, unit):
    """arms: [(label, key)] in table order; values: {key: [per-unit values]}."""
    out = []
    for (la, ka), (lb, kb) in combinations(arms, 2):
        t = sign_test([x - y for x, y in zip(values[ka], values[kb])])
        out.append({"table": table, "stage": stage, "a": la, "b": lb, "unit": unit, "n": t["n"],
                    "median": t["median"], "n_positive": t["n_positive"],
                    "n_negative": t["n_negative"], "n_zero": t["n_zero"],
                    "sign_test_p": t["sign_test_p"]})
    return out


def prune():
    rows = [r for r in read("repair.csv") if r["epochs_role"] in ("primary", "")]
    by = {}
    for r in rows:
        by.setdefault(r["condition"], {})[int(r["seed"])] = float(r["test_auc"])
    seeds = sorted(by["base"])
    if any(sorted(by[c]) != seeds or len(seeds) != 10 for c in by):
        raise SystemExit("repair.csv: conditions do not cover the same ten networks")
    arms = [("Prune all + ft", "prune-ft"), ("Prune flagged + ft", "flagged-ft"),
            ("Prune all, no ft", "prune-noft"), ("Fine-tune only", "ftonly"), ("Unedited", "base")]
    vals = {k: [by[k][s] for s in seeds] for _, k in arms}
    return grid("prune", "", arms, vals, "networks")


def cases(study, regime, arms_by_stage, table):
    rr = [r for r in read("kaiming_sham_cases.csv") if r["study"] == study and r["regime"] == regime]
    out = []
    for stage, arms in arms_by_stage:
        vals = {k: [float(r[k]) for r in rr] for _, k in arms}
        out += grid(table, stage, arms, vals, "cases")
    return out, len(rr)


def main():
    out = prune()
    resc, n = cases("d2", "es", [
        ("refit", [("Alias", "alias_refit"), ("Random weights", "ksham_refit"),
                   ("Wrong family", "wrong_refit"), ("Knockout", "ko"), ("Unedited", "base")]),
        ("refit + fine-tune", [("Alias", "alias_refit_ft"), ("Random weights", "ksham_refit_ft"),
                               ("Wrong family", "wrong_refit_ft"), ("Unedited", "base")])], "rescue")
    if n != 35:
        raise SystemExit(f"{n} early-stopping knockout-and-rescue cases, expected 35")
    monk, n2 = cases("f2", "es", [
        ("refit", [("Graft", "graft_refit"), ("Random weights", "ksham_refit"), ("Unedited", "base")]),
        ("refit + fine-tune", [("Graft", "graft_refit_ft"), ("Random weights", "ksham_refit_ft"),
                               ("Unedited", "base")])], "monk2")
    if n2 != 14:
        raise SystemExit(f"{n2} early-stopping MONK-2 cases, expected 14")
    out += resc + monk
    for t in ("prune", "rescue", "monk2"):
        fam = [r for r in out if r["table"] == t]
        for r, p in zip(fam, holm([r["sign_test_p"] for r in fam])):
            r.update(family_size=len(fam), p_holm=p)
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {OUT} ({len(out)} comparisons)")


if __name__ == "__main__":
    main()
