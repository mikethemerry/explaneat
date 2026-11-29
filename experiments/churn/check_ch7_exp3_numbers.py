"""Check the Chapter 7 Experiment 3 numbers quoted in the brief and the draft against the CSVs.

Each claim (the value as quoted, at its quoted precision) is recomputed from its source file and
compared after rounding to the same precision. Writes ch7_exp3_number_check.csv; prints mismatches.

    uv run python experiments/churn/check_ch7_exp3_numbers.py
"""

from __future__ import annotations

import csv
import statistics as st
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with open(HERE / name) as f:
        return list(csv.DictReader(f))


def summ(study, quantity, scope, regime=""):
    for r in read("kaiming_sham_summary.csv"):
        if (r["study"], r["quantity"], r["scope"], r["regime"]) == (study, quantity, scope, regime):
            return r
    raise KeyError((study, quantity, scope, regime))


def main():
    checks = []

    def add(claim, quoted, value, source, nd=None):
        if nd is None:
            ok = str(quoted) == str(value)
        else:
            ok = round(float(value), nd) == round(float(quoted), nd)
        checks.append({"claim": claim, "quoted": quoted, "computed": value, "source": source,
                       "match": ok})

    # knockout and rescue (D2)
    grafted = {r["case"] for r in read("kaiming_sham_cases.csv") if r["study"] == "d2"}
    rf = [float(r["rescue_fraction_4"]) for r in read("rescue2.csv")
          if r["kind"] == "rescue_fraction" and r["status"] == "ok" and r["case"] in grafted]
    add("rescue fraction, refit only (median)", 0.94, st.median(rf), "rescue2.csv", 2)
    w = summ("d2", "alias_refit - wrong_refit", "over cases")
    add("alias - wrong family, refit: sign count", "32/3",
        f"{int(float(w['n_positive']))}/{int(float(w['n_negative']))}", "kaiming_sham_summary.csv")
    add("alias - wrong family, refit: median", 0.030, w["median"], "kaiming_sham_summary.csv", 3)
    for q, v in (("ksham_refit", 0.864),):
        add(f"median {q}", v, summ("d2", q, "median over 35 cases")["median"], "kaiming_sham_summary.csv", 3)
    k = summ("d2", "alias_refit - ksham_refit", "over cases")
    add("alias - Kaiming sham, refit: median", 0.026, k["median"], "kaiming_sham_summary.csv", 3)
    add("alias - Kaiming sham, refit: sign count", "35/0",
        f"{int(float(k['n_positive']))}/{int(float(k['n_negative']))}", "kaiming_sham_summary.csv")
    kf = summ("d2", "alias_refit - ksham_refit", "over 19 recipient features")
    add("alias - Kaiming sham, refit: features positive", "19/19",
        f"{int(float(kf['n_positive']))}/{int(float(kf['n']))}", "kaiming_sham_summary.csv")
    k2 = summ("d2", "alias_refit_ft - ksham_refit_ft", "over cases")
    add("alias - Kaiming sham, refit + ft: sign count", "29/6",
        f"{int(float(k2['n_positive']))}/{int(float(k2['n_negative']))}", "kaiming_sham_summary.csv")
    add("alias - Kaiming sham, refit + ft: median", 0.004, k2["median"], "kaiming_sham_summary.csv", 3)
    k2f = summ("d2", "alias_refit_ft - ksham_refit_ft", "over 19 recipient features")
    add("alias - Kaiming sham, refit + ft: features positive", "15/19",
        f"{int(float(k2f['n_positive']))}/{int(float(k2f['n']))}", "kaiming_sham_summary.csv")
    wf = summ("d2", "alias_refit_ft - wrong_refit_ft", "over cases")
    add("alias - wrong family, refit + ft: median", -0.001, wf["median"], "kaiming_sham_summary.csv", 3)

    # MONK-2 (F2)
    add("MONK-2 base (median)", 0.767, summ("f2", "base", "median over 14 cases", "es")["median"],
        "kaiming_sham_summary.csv (from monk2graft_es.csv)", 3)
    add("MONK-2 graft + refit (median)", 0.920, summ("f2", "graft_refit", "median over 14 cases", "es")["median"],
        "kaiming_sham_summary.csv (from monk2graft_es.csv)", 3)
    g = summ("f2", "graft_refit_ft", "median over 14 cases", "es")
    add("MONK-2 graft + refit + ft, ES: minimum >= 0.996", True, float(g["min"]) >= 0.996,
        "kaiming_sham_summary.csv (from monk2graft_es.csv)")
    add("MONK-2 graft + refit + ft, ES: cases at 1.000", "12/14",
        f"{int(float(g['count_at_1']))}/{int(float(g['total']))}", "kaiming_sham_summary.csv")
    rho = next(float(r["spearman_rho"]) for r in read("graft_fg_summary.csv")
               if (r["study"], r["regime"], r["statistic"], r["subset"]) == ("F2", "es", "D1 vs nov", "all pairs"))
    add("MONK-2 rho(D1, novelty), ES", 0.90, rho, "graft_fg_summary.csv", 2)
    add("MONK-2 Kaiming sham + refit (median)", 0.753,
        summ("f2", "ksham_refit", "median over 14 cases", "es")["median"], "kaiming_sham_summary.csv", 3)
    d = summ("f2", "graft_refit - ksham_refit", "over cases", "es")
    add("MONK-2 graft - Kaiming sham, refit: median", 0.092, d["median"], "kaiming_sham_summary.csv", 3)
    add("MONK-2 graft - Kaiming sham, refit: sign count", "14/0",
        f"{int(float(d['n_positive']))}/{int(float(d['n_negative']))}", "kaiming_sham_summary.csv")
    s = summ("f2", "ksham_refit_ft", "median over 14 cases", "es")
    add("MONK-2 Kaiming sham + refit + ft, ES (median)", 0.952, s["median"], "kaiming_sham_summary.csv", 3)
    add("MONK-2 Kaiming sham + refit + ft, ES: cases at 1.000", "3/14",
        f"{int(float(s['count_at_1']))}/{int(float(s['total']))}", "kaiming_sham_summary.csv")
    d2 = summ("f2", "graft_refit_ft - ksham_refit_ft", "over cases", "es")
    add("MONK-2 graft - Kaiming sham, refit + ft: median", 0.046, d2["median"], "kaiming_sham_summary.csv", 3)
    add("MONK-2 graft - Kaiming sham, refit + ft: ahead/level", "11/3",
        f"{int(float(d2['n_positive']))}/{int(float(d2['n_zero']))}", "kaiming_sham_summary.csv")

    # pruning (B)
    rep = [r for r in read("repair.csv") if r["epochs_role"] in ("primary", "")]

    def cond(c):
        return [r for r in rep if r["condition"] == c]
    pf = [float(r["delta_test_auc_vs_ftonly"]) for r in cond("prune-ft")]
    add("pruning: median delta vs ft-only", 0.0085, st.median(pf), "repair.csv", 4)
    add("pruning: min delta", 0.0017, min(pf), "repair.csv", 4)
    add("pruning: max delta", 0.0140, max(pf), "repair.csv", 4)
    add("pruning: networks with delta > 0", "10/10", f"{sum(x > 0 for x in pf)}/{len(pf)}", "repair.csv")
    add("pruning: connections before (median)", 82,
        st.median(float(r["phenotype_connections_enabled"]) for r in cond("base")), "repair.csv", 0)
    add("pruning: connections after (median)", 38,
        st.median(float(r["phenotype_connections_enabled"]) for r in cond("prune-ft")), "repair.csv", 0)
    ff = [float(r["delta_test_auc_vs_ftonly"]) for r in cond("flagged-ft")]
    add("flagged-only: median delta", 0.0073, st.median(ff), "repair.csv", 4)
    add("flagged-only: connections (median)", 70,
        st.median(float(r["phenotype_connections_enabled"]) for r in cond("flagged-ft")), "repair.csv", 0)

    # novelty screen (C2) and refit check
    nov = [float(r["nov"]) for r in read("transplant2_selection.csv") if r["kind"] == "candidate_pair"]
    add("novelty screen median (about 0.10)", 0.10, st.median(nov), "transplant2_selection.csv", 2)
    rc = max(abs(float(r["d_test_auc"])) for r in read("refit_check.csv"))
    add("refit check (N(0,1) arms): largest |test AUC change| < 0.001", True, rc < 0.001, "refit_check.csv")
    rk = max(abs(float(r["d_test_auc"])) for r in read("refit_check_kaiming.csv"))
    add("refit check (Kaiming sham): largest |test AUC change| < 0.001", True, rk < 0.001,
        "refit_check_kaiming.csv")
    checks[-1]["computed"] = f"{rk < 0.001} (largest {rk:.4f})"
    checks[-2]["computed"] = f"{rc < 0.001} (largest {rc:.5f})"

    with open(HERE / "ch7_exp3_number_check.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(checks[0]), lineterminator="\n")
        wr.writeheader()
        for c in checks:
            wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in c.items()})
    bad = [c for c in checks if not c["match"]]
    print(f"{len(checks)} checks, {len(bad)} mismatches")
    for c in bad:
        print(f"   MISMATCH {c['claim']}: quoted {c['quoted']}, computed {c['computed']} ({c['source']})")


if __name__ == "__main__":
    main()
