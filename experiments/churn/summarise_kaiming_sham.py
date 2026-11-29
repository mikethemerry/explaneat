"""Amendment K summaries (RESCUE2_REINIT_PLAN.md, GRAFT_F_G_PLAN.md), from files only.

Reads kaiming_sham_d2.csv, kaiming_sham_d2_es.csv (amendment K-ES), kaiming_sham_f2.csv
(run_kaiming_sham.py) and the committed study CSVs (rescue2.csv, rescue2_es.csv, monk2graft_es.csv,
monk2graft_e500.csv). Each case's Kaiming sham value is its median
over the 10 draws. Writes:
- kaiming_sham_cases.csv: one row per case (and regime for F2), with every condition's test AUC
  and the paired deltas;
- kaiming_sham_summary.csv: medians over cases, deltas over cases and over recipient features (D2)
  or recipients (F2), with sign counts, two-sided sign tests and a bootstrap 95% CI of the median
  (10,000 resamples, seed 42), plus the redraw and dead-unit counts.

    uv run python experiments/churn/summarise_kaiming_sham.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import graft_fg as fg

HERE = Path(__file__).resolve().parent
D2_CONDS = {"base": "base", "ko": "ko", "alias_refit": "ko-alias-refit",
            "alias_refit_ft": "ko-alias-refit-ft", "wrong_refit": "ko-wrong-refit",
            "wrong_refit_ft": "ko-wrong-refit-ft", "n01sham_refit": "ko-sham-refit",
            "n01sham_refit_ft": "ko-sham-refit-ft"}
D2_DELTAS = [("alias_refit - ksham_refit", "alias_refit", "ksham_refit"),
             ("alias_refit_ft - ksham_refit_ft", "alias_refit_ft", "ksham_refit_ft"),
             ("alias_refit - wrong_refit", "alias_refit", "wrong_refit"),
             ("alias_refit_ft - wrong_refit_ft", "alias_refit_ft", "wrong_refit_ft"),
             ("alias_refit - ko", "alias_refit", "ko"),
             ("alias_refit - n01sham_refit", "alias_refit", "n01sham_refit"),
             ("alias_refit_ft - n01sham_refit_ft", "alias_refit_ft", "n01sham_refit_ft")]
F2_DELTAS = [("graft_refit - ksham_refit", "graft_refit", "ksham_refit"),
             ("graft_refit_ft - ksham_refit_ft", "graft_refit_ft", "ksham_refit_ft"),
             ("graft_refit_ft - n01sham_refit_ft", "graft_refit_ft", "n01sham_refit_ft")]
SUM_COLS = ["study", "regime", "quantity", "scope", "n", "median", "ci_lo", "ci_hi", "min", "max",
            "n_positive", "n_negative", "n_zero", "sign_test_p", "count_at_1", "total"]


def read(name):
    with open(HERE / name) as f:
        return list(csv.DictReader(f))


def med(vals):
    return float(np.median([float(v) for v in vals]))


def stats(vals):
    s = fg.sign_test(vals)
    lo, hi = fg.median_ci(vals)
    d = np.asarray(vals, dtype=float)
    return {"n": s["n"], "median": s["median"], "ci_lo": lo, "ci_hi": hi, "min": float(d.min()),
            "max": float(d.max()), "n_positive": s["n_positive"], "n_negative": s["n_negative"],
            "n_zero": s["n_zero"], "sign_test_p": s["sign_test_p"]}


def counts(rows, study, regime=""):
    """Redraw and dead-unit counts over every draw (rows of one study / regime)."""
    refit = [r for r in rows if not r["condition"].endswith("-ft")]
    ft = [r for r in rows if r["condition"].endswith("-ft")]
    units = sum(int(r["n_grafted_units"]) for r in refit)
    out = []
    for q, v, tot in (("redraws (sum over units and draws)", sum(int(r["n_redraws"]) for r in refit), ""),
                      ("draws with any redraw", sum(int(r["n_redraws"]) > 0 for r in refit), len(refit)),
                      ("grafted units dead after the draw (cap reached)",
                       sum(int(r["dead_after_draw"]) for r in refit), units),
                      ("grafted units dead after the refit", sum(int(r["dead_after_refit"]) for r in refit),
                       units),
                      ("grafted units dead after the fine-tune", sum(int(r["dead_after_ft"]) for r in ft),
                       units)):
        out.append({"study": study, "regime": regime, "quantity": q, "scope": "all draws",
                    "count_at_1": v, "total": tot})
    return out


def d2(regime="e500"):
    """D2 at fixed E = 500 (amendment K; summary rows keep regime "") or with early stopping
    (amendment K-ES, regime "es")."""
    es = regime == "es"
    k = read("kaiming_sham_d2_es.csv" if es else "kaiming_sham_d2.csv")
    reg = "es" if es else ""
    cases = list(dict.fromkeys(r["case"] for r in k))
    res = {}
    for r in read("rescue2_es.csv" if es else "rescue2.csv"):
        if r["kind"] == "condition" and r["test_auc"]:
            res[(r["case"], r["condition"])] = float(r["test_auc"])
    rows = []
    for c in cases:
        kr = [r for r in k if r["case"] == c]
        row = {"study": "d2", "regime": reg, "case": c, "recipient_seed": kr[0]["recipient_seed"],
               "recipient_feature": kr[0]["recipient_feature"],
               "ksham_refit": med(r["test_auc"] for r in kr if r["condition"] == "ko-ksham-refit"),
               "ksham_refit_ft": med(r["test_auc"] for r in kr if r["condition"] == "ko-ksham-refit-ft")}
        for key, cond in D2_CONDS.items():
            row[key] = res[(c, cond)]
        for name, a, b in D2_DELTAS:
            row[name] = row[a] - row[b]
        row["rescue_fraction_ksham_refit"] = ((row["ksham_refit"] - row["ko"]) / (row["base"] - row["ko"])
                                              if row["base"] > row["ko"] else "")
        rows.append(row)
    summ = [{"study": "d2", "regime": reg, "quantity": q, "scope": "median over 35 cases",
             **stats([r[q] for r in rows])}
            for q in ["base", "ko", "alias_refit", "ksham_refit", "wrong_refit", "n01sham_refit",
                      "alias_refit_ft", "ksham_refit_ft", "wrong_refit_ft", "n01sham_refit_ft"]]
    feats = {}
    for r in rows:
        feats.setdefault((r["recipient_seed"], r["recipient_feature"]), []).append(r)
    for name, _, _ in D2_DELTAS:
        summ.append({"study": "d2", "regime": reg, "quantity": name, "scope": "over cases",
                     **stats([r[name] for r in rows])})
        summ.append({"study": "d2", "regime": reg, "quantity": name, "scope": f"over {len(feats)} recipient features",
                     **stats([med(x[name] for x in v) for v in feats.values()])})
    summ += counts(k, "d2", regime)
    return rows, summ


def d_f2():
    k = read("kaiming_sham_f2.csv")
    rows, summ = [], []
    for reg in fg.REGIMES:
        comm = {f"r{r['seed']}-{r['arm']}": r for r in read(f"monk2graft_{reg}.csv") if r["kind"] == "case"}
        kr_all = [r for r in k if r["regime"] == reg]
        rr = []
        for c in dict.fromkeys(r["case"] for r in kr_all):
            kr = [r for r in kr_all if r["case"] == c]
            cm = comm[c]
            row = {"study": "f2", "regime": reg, "case": c, "recipient_seed": kr[0]["recipient_seed"],
                   "base": float(cm["auc_base"]), "graft_refit": float(cm["auc_graft-refit"]),
                   "graft_refit_ft": float(cm["auc_graft-refit-ft"]),
                   "n01sham_refit_ft": float(cm["auc_sham-refit-ft"]),
                   "ksham_refit": med(r["test_auc"] for r in kr if r["condition"] == "ksham-refit"),
                   "ksham_refit_ft": med(r["test_auc"] for r in kr if r["condition"] == "ksham-refit-ft")}
            for name, a, b in F2_DELTAS:
                row[name] = row[a] - row[b]
            rr.append(row)
        for q in ["base", "graft_refit", "ksham_refit", "graft_refit_ft", "ksham_refit_ft",
                  "n01sham_refit_ft"]:
            summ.append({"study": "f2", "regime": reg, "quantity": q, "scope": f"median over {len(rr)} cases",
                         **stats([r[q] for r in rr]), "count_at_1": sum(r[q] == 1.0 for r in rr),
                         "total": len(rr)})
        rec = {}
        for r in rr:
            rec.setdefault(r["recipient_seed"], []).append(r)
        for name, _, _ in F2_DELTAS:
            summ.append({"study": "f2", "regime": reg, "quantity": name, "scope": "over cases",
                         **stats([r[name] for r in rr])})
            summ.append({"study": "f2", "regime": reg, "quantity": name,
                         "scope": f"over {len(rec)} recipients",
                         **stats([med(x[name] for x in v) for v in rec.values()])})
        summ += counts(kr_all, "f2", reg)
        rows += rr
    return rows, summ


def write(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(r[c]) if isinstance(r.get(c), float) else r.get(c, "")) for c in cols})
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    r2, s2 = d2()
    r2e, s2e = (d2("es") if (HERE / "kaiming_sham_d2_es.csv").exists() else ([], []))
    rf, sf = d_f2()
    cols = []
    for r in r2 + r2e + rf:
        cols += [k for k in r if k not in cols]
    write(HERE / "kaiming_sham_cases.csv", r2 + r2e + rf, cols)
    write(HERE / "kaiming_sham_summary.csv", s2 + s2e + sf, SUM_COLS)


if __name__ == "__main__":
    main()
