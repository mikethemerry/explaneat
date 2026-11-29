"""Amendment K (RESCUE2_REINIT_PLAN.md, GRAFT_F_G_PLAN.md): the Kaiming sham for D2 and F2.

Same topology as each case's graft, weights redrawn by genome_surgery.kaiming_sham (Kaiming
normal on the sparse fan-in, grafted biases 0, dead-at-draw units redrawn up to 10 times),
10 draws per case (seeds 1000-1009), then the study's own readout refit and fine-tune. No
dead-unit resets during fine-tuning. All training is done before any test evaluation. Read only
on the database; nothing is stored.

    DATABASE_URL=postgresql://localhost/explaneat_dev PYTHONHASHSEED=0 \\
        uv run python experiments/churn/run_kaiming_sham.py --study d2 [--shard 0/4] [--out-dir DIR]
    ... --study d2 --merge 4 [--out-dir DIR]      # shards -> kaiming_sham_d2.csv
    ... --study f2 [--out-dir DIR]                # -> kaiming_sham_f2.csv

Rows: one per case x draw x condition, with test and train AUC, redraw count, dead grafted units
after the draw, after the refit and after the fine-tune. Case medians and deltas are computed by
summarise_kaiming_sham.py.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

import ext_common as ec
from ext_common import gs

SEEDS = list(range(1000, 1010))
LOGIT_TOL = 1e-8
AUC_TOL = 1e-12
COLS = ["study", "case", "recipient_seed", "recipient_feature", "donor_seed", "donor_feature",
        "regime", "draw_seed", "condition", "train_auc", "test_auc", "n_grafted_units",
        "n_redraws", "redraws_per_unit", "dead_after_draw", "dead_after_refit", "dead_after_ft",
        "refit_converged", "refit_n_rows", "ft_epochs", "ft_best_epoch", "ft_stopped_by",
        "check_graft_refit_test_auc", "check_committed_test_auc"]


def auc(genome, cfg, X, y):
    return float(roc_auc_score(y, gs.predict_proba(genome, cfg, X)))


def fmt(v):
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    return v


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in COLS})
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def draw_and_refit(gg, rec, cfg, Xtr, seed, refit_fn):
    sh, kinfo = gs.kaiming_sham(gg, cfg, rec, Xtr, seed)
    sr, rinfo = refit_fn(sh)
    return sh, kinfo, sr, rinfo


def base_fields(kinfo, rec):
    return {"n_grafted_units": len(rec["id_map"]), "n_redraws": kinfo["n_redraws"],
            "redraws_per_unit": [kinfo["redraws"][k] for k in sorted(kinfo["redraws"], key=int)],
            "dead_after_draw": len(kinfo["dead_after_draw"])}


# ====================================================================== D2

def d2_cases():
    import run_rescue2 as r2
    data = ec.load_data()
    leaves = r2.load_pool(ec.read_runs(), data)
    _, pair_rows, _, prepared = r2.select(leaves, data)
    r2.check_against_committed(pair_rows, r2.committed_selection_rows())
    cases = [r["case"] for r in pair_rows if r["include"]
             and all(x in prepared[r["case"]]["grafts"] for x in ("alias", "sham", "wrong"))]
    if len(cases) != 35:
        raise SystemExit(f"{len(cases)} D2 cases, the amendment says 35")
    return data, cases, prepared


def committed_d2_alias_refit(regime="e500"):
    with open(ec.HERE / ("rescue2_es.csv" if regime == "es" else "rescue2.csv")) as f:
        return {r["case"]: float(r["test_auc"]) for r in csv.DictReader(f)
                if r["kind"] == "condition" and r["condition"] == "ko-alias-refit" and r["test_auc"]}


def run_d2(args, out_dir):
    import run_rescue as rr
    data, cases, prepared = d2_cases()
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        cases = cases[i::n]
    Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    es = args.regime == "es"
    committed = committed_d2_alias_refit(args.regime)
    if es:  # amendment K-ES: refit on the fit rows, early stopping on the validation rows
        Xf, yf, Xv, yv, _ = ec.load_val_split(data)
        Xr, yr = Xf, yf
    else:
        Xr, yr = Xtr, ytr
    t0 = time.time()
    trained = []
    for case in cases:  # train only
        P = prepared[case]
        R, K, gr = P["R"], P["K"], P["grafts"]["alias"]
        cfg, rs = R["config"], R["seed"]
        gg, rec = gr["graft"], gr["rec"]
        readout = [tuple(k) for k in rec["readout_connections"]]
        io = [tuple(k) for k in rec["added_connections"]
              if k[0] < 0 and k[1] in cfg.genome_config.output_keys]
        for seed in SEEDS:
            sh, kinfo, sr, rinfo = draw_and_refit(
                gg, rec, cfg, Xtr, seed, lambda g: rr.refit_graft(g, rec, cfg, Xr, yr))
            z = gs.output_preactivation_terms(sh, cfg, Xtr)["z"]
            s_sh, _, _ = gs.readout_contribution(sh, cfg, Xtr, readout, io)
            err = float(np.max(np.abs(z - (K["z_ko"] + s_sh))))
            if err > LOGIT_TOL:
                raise SystemExit(f"{case} draw {seed}: sham logit != KO logit + contribution ({err})")
            if es:
                ft, finfo = gs.finetune(sr, cfg, Xf, yf, seed=rs, **ec.es_kwargs(Xv, yv))
            else:
                ft, finfo = gs.finetune(sr, cfg, Xtr, ytr, 500, rs, mask_phantom=True,
                                        return_info=True)
            trained.append((case, P, seed, rec, kinfo, sr, rinfo, ft, finfo))
        print(f"   {case}: trained ({time.time() - t0:.0f}s)", flush=True)
    rows, checked = [], {}
    for case, P, seed, rec, kinfo, sr, rinfo, ft, finfo in trained:  # test
        R = P["R"]
        cfg = R["config"]
        if case not in checked:
            alias = (rr.refit_graft(P["grafts"]["alias"]["graft"], P["grafts"]["alias"]["rec"], cfg,
                                    Xr, yr)[0] if es else P["grafts"]["alias"]["refit"])
            a = auc(alias, cfg, Xte, yte)
            if abs(a - committed[case]) > AUC_TOL:
                raise SystemExit(f"{case}: rebuilt alias + refit test AUC {a} != rescue2.csv "
                                 f"{committed[case]}")
            checked[case] = a
        common = {"study": "d2", "case": case, "recipient_seed": R["seed"],
                  "recipient_feature": R["name"], "donor_seed": P["A"]["seed"],
                  "donor_feature": P["A"]["name"], "regime": args.regime, "draw_seed": seed,
                  **base_fields(kinfo, rec),
                  "dead_after_refit": len(gs.dead_grafted_units(sr, cfg, rec, Xtr)),
                  "refit_converged": rinfo["converged"], "refit_n_rows": rinfo["n_rows"],
                  "check_graft_refit_test_auc": checked[case],
                  "check_committed_test_auc": committed[case]}
        rows.append(dict(common, condition="ko-ksham-refit", train_auc=auc(sr, cfg, Xtr, ytr),
                         test_auc=auc(sr, cfg, Xte, yte)))
        rows.append(dict(common, condition="ko-ksham-refit-ft", train_auc=auc(ft, cfg, Xtr, ytr),
                         test_auc=auc(ft, cfg, Xte, yte),
                         dead_after_ft=len(gs.dead_grafted_units(ft, cfg, rec, Xtr)),
                         ft_epochs=finfo["epochs"], ft_best_epoch=finfo.get("best_epoch", ""),
                         ft_stopped_by=finfo.get("stopped_by", "")))
    stem = "kaiming_sham_d2" + ("_es" if es else "")
    name = (f"{stem}.shard{args.shard.replace('/', 'of')}.csv" if args.shard else f"{stem}.csv")
    write(out_dir / name, rows)


def merge_d2(n, out_dir, regime="e500"):
    import run_rescue2  # noqa: F401  (case order comes from the committed selection)
    with open(ec.HERE / "rescue2_selection.csv") as f:
        order = [r["case"] for r in csv.DictReader(f) if r["kind"] == "pair" and r["include"] == "True"]
    stem = "kaiming_sham_d2" + ("_es" if regime == "es" else "")
    rows = []
    for i in range(n):
        with open(out_dir / f"{stem}.shard{i}of{n}.csv") as f:
            rows += list(csv.DictReader(f))
    rows.sort(key=lambda r: (order.index(r["case"]), int(r["draw_seed"]), r["condition"]))
    if len(rows) != 35 * len(SEEDS) * 2:
        raise SystemExit(f"{len(rows)} merged rows, expected {35 * len(SEEDS) * 2}")
    with open(out_dir / f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_dir / (stem + '.csv')} ({len(rows)} rows)")


# ====================================================================== F2

def run_f2(out_dir):
    import graft_fg as fg
    import run_monk2graft as m2
    data = fg.load_split_any(fg.MONK2_SPLIT)
    runs, correct, wrong, gen = m2.load(data)
    leaf_rows, pair_rows, recips, cases = m2.selection(data, runs, correct, wrong, gen)
    committed_sel = [r for r in fg.read_rows(m2.SEL_OUT) if r["kind"] == "pair"]
    fg.check_selection(pair_rows, committed_sel, m2.SEL_KEYS, m2.SEL_FLOATS)
    if len(cases) != 14:
        raise SystemExit(f"{len(cases)} F2 cases, the amendment says 14")
    Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    val = fg.monk2_val_split(data)
    committed = {}
    for reg in fg.REGIMES:
        for r in fg.read_rows(fg.HERE / f"monk2graft_{reg}.csv"):
            if r["kind"] == "case":
                committed[(reg, int(r["seed"]), r["arm"])] = float(r["auc_graft-refit"])
    trained = []
    t0 = time.time()
    for c in cases:  # train only
        r, d = c["recipient"], c["donor"]
        g, cfg, rs = r["genome"], r["config"], r["seed"]
        G = fg.make_grafts(g, cfg, d, rs, Xtr)
        gg, rec = G["graft"]
        for reg in fg.REGIMES:
            rd = fg.regime_data(data, reg, val)
            gr, _ = fg.refit(gg, rec, cfg, rd["X_refit"], rd["y_refit"])
            for seed in SEEDS:
                sh, kinfo, sr, rinfo = draw_and_refit(
                    gg, rec, cfg, Xtr, seed,
                    lambda x: fg.refit(x, rec, cfg, rd["X_refit"], rd["y_refit"]))
                ft, finfo = fg.finetune(sr, cfg, rd, rs)
                trained.append((c, reg, seed, rec, kinfo, sr, rinfo, ft, finfo, gr))
        print(f"   r{rs} {c['arm']}: trained ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for c, reg, seed, rec, kinfo, sr, rinfo, ft, finfo, gr in trained:  # test
        r = c["recipient"]
        cfg, rs = r["config"], r["seed"]
        a = auc(gr, cfg, Xte, yte)
        ref = committed[(reg, rs, c["arm"])]
        if abs(a - ref) > AUC_TOL:
            raise SystemExit(f"F2 r{rs} {c['arm']} {reg}: rebuilt graft + refit test AUC {a} != "
                             f"committed {ref}")
        common = {"study": "f2", "case": f"r{rs}-{c['arm']}", "recipient_seed": rs,
                  "donor_seed": c["donor"]["seed"], "donor_feature": c["donor"]["name"],
                  "regime": reg, "draw_seed": seed, **base_fields(kinfo, rec),
                  "dead_after_refit": len(gs.dead_grafted_units(sr, cfg, rec, Xtr)),
                  "refit_converged": rinfo["converged"], "refit_n_rows": rinfo["n_rows"],
                  "check_graft_refit_test_auc": a, "check_committed_test_auc": ref}
        rows.append(dict(common, condition="ksham-refit", train_auc=auc(sr, cfg, Xtr, ytr),
                         test_auc=auc(sr, cfg, Xte, yte)))
        rows.append(dict(common, condition="ksham-refit-ft", train_auc=auc(ft, cfg, Xtr, ytr),
                         test_auc=auc(ft, cfg, Xte, yte),
                         dead_after_ft=len(gs.dead_grafted_units(ft, cfg, rec, Xtr)),
                         ft_epochs=finfo["epochs"], ft_best_epoch=finfo.get("best_epoch", ""),
                         ft_stopped_by=finfo.get("stopped_by", "")))
    write(out_dir / "kaiming_sham_f2.csv", rows)


def main():
    ap = argparse.ArgumentParser(description="Amendment K: Kaiming sham for D2 / F2")
    ap.add_argument("--study", choices=["d2", "f2"], required=True)
    ap.add_argument("--shard", help="d2 only: i/n, run every n-th case starting at i")
    ap.add_argument("--merge", type=int, help="d2 only: merge n shards")
    ap.add_argument("--regime", choices=["e500", "es"], default="e500",
                    help="d2 only: fixed E = 500 (amendment K) or early stopping (amendment K-ES)")
    ap.add_argument("--out-dir", default=str(ec.HERE))
    args = ap.parse_args()
    torch.set_num_threads(1)
    out_dir = Path(args.out_dir)
    if args.study == "d2" and args.merge:
        merge_d2(args.merge, out_dir, args.regime)
        return
    from explaneat.db.base import db
    db.init_db()
    if args.study == "d2":
        run_d2(args, out_dir)
    else:
        run_f2(out_dir)


if __name__ == "__main__":
    main()
