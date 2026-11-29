"""D2 refit check: each graft's Newton readout refit against masked backprop on the same parameters.

Plan: REFIT_CHECK_PLAN.md (committed before this script was run).

    PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \
      uv run python experiments/churn/refit_check.py

Rebuilds D2's cases, knockouts, grafts and Newton refits with D2's own code (run_rescue2.load_pool / select,
checked against the committed rescue2_selection.csv), then, for the 35 cases whose alias, sham and wrong-family
grafts all succeed, refits the same parameters (grafted readout weights, one scale per grafted identity exit's
input->output group, output bias) by masked backprop: everything else frozen, start at the grafted values, binary
cross-entropy on the training rows, full batch, no penalty, Adadelta lr 1.5, float64, until the train log-loss
changes by less than 1e-8 between epochs or 20,000 epochs. With everything upstream frozen the output
pre-activation is z = offset + F theta (refit_readout's decomposition); the trained theta is written into a copy of
the genome and the network's output recomputed from it, and the run stops if the two differ by more than 1e-9.

Writes refit_check.csv (one row per case and condition) and REFIT_CHECK.md (generated from those rows).
Read-only on the database; deterministic (no randomness, one thread).
"""
from __future__ import annotations

import copy
import csv
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ext_common as ec  # noqa: E402
import run_rescue2 as r2  # noqa: E402
from ext_common import gs  # noqa: E402

LR = 1.5                 # PropNEAT's backprop (BackpropPopulation, Adadelta)
TOL = 1e-8               # stop when the train log-loss changes by less than this between epochs
MAX_EPOCHS = 20_000
FORWARD_TOL = 1e-9       # reduced form vs the network recomputed from the genome
CONDITION = {"alias": 4, "sham": 8, "wrong": 9}
FLAG_LL = 1e-4          # design choice: a train log-loss difference above this is listed as a disagreement
OUT_CSV = HERE / "refit_check.csv"
OUT_K_CSV = HERE / "refit_check_kaiming.csv"
OUT_MD = HERE / "REFIT_CHECK.md"
K_SEEDS = list(range(1000, 1010))  # amendment K (RESCUE2_REINIT_PLAN.md): Kaiming sham draws


def design(gg, cfg, X, rec):
    """refit_readout's decomposition on X: offset, F (bias column, readout sources, one column per scaled group),
    theta at the grafted values, and the readout keys / groups (as run_rescue.refit_graft passes them)."""
    readout = [tuple(k) for k in rec["readout_connections"]]
    inputs, outputs = set(cfg.genome_config.input_keys), set(cfg.genome_config.output_keys)
    io = [tuple(k) for k in rec["added_connections"] if k[0] in inputs and k[1] in outputs]
    groups = [io] if io else []
    t = gs.output_preactivation_terms(gg, cfg, X)
    imap = t["net"].layers[t["layer"]]["input_map"]
    row = lambda k: imap[k][0]  # noqa: E731
    inp, w = t["inputs"], t["w"]
    feats, theta0 = [np.ones(len(inp))], [t["b"]]
    explained = t["b"] * np.ones(len(inp))
    for k in readout:
        feats.append(inp[:, row(k)]); theta0.append(w[row(k)]); explained = explained + w[row(k)] * inp[:, row(k)]
    for g in groups:
        f = sum(w[row(k)] * inp[:, row(k)] for k in g)
        feats.append(f); theta0.append(1.0); explained = explained + f
    return t["z"] - explained, np.column_stack(feats), np.asarray(theta0, dtype=np.float64), readout, groups


def write_theta(gg, theta, readout, groups):
    g = copy.deepcopy(gg)
    g.nodes[0].bias = float(theta[0])
    for i, k in enumerate(readout):
        g.connections[k].weight = float(theta[1 + i])
    for s, grp in zip(theta[1 + len(readout):], groups):
        for k in grp:
            g.connections[k].weight = float(gg.connections[k].weight * s)
    return g


def logloss(z, y):
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def backprop(offset, F, y, theta0):
    off, Ft, yt = (torch.as_tensor(a, dtype=torch.float64) for a in (offset, F, y))
    theta = torch.tensor(theta0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adadelta([theta], lr=LR)
    lossf = torch.nn.BCEWithLogitsLoss()
    prev, epochs, converged = None, 0, False
    for epochs in range(1, MAX_EPOCHS + 1):
        opt.zero_grad()
        loss = lossf(off + Ft @ theta, yt)
        loss.backward()
        opt.step()
        with torch.no_grad():
            cur = float(lossf(off + Ft @ theta, yt))
        if prev is not None and abs(prev - cur) < TOL:
            converged = True
            break
        prev = cur
    return theta.detach().numpy().copy(), epochs, converged


def summary(vals):
    a = [abs(v) for v in vals]
    return st.median(a), max(a)


def compare(case, role, cond, gg, rec, cfg, newton, ninfo, Xtr, ytr, Xte, yte):
    offset, F, theta0, readout, groups = design(gg, cfg, Xtr, rec)
    theta_n = np.array([ninfo["output_bias_after"], *ninfo["readout_weights_after"],
                        *ninfo["group_scales_after"]], dtype=np.float64)
    theta_b, epochs, converged = backprop(offset, F, ytr, theta0)
    bp = write_theta(gg, theta_b, readout, groups)
    z_b = gs.output_preactivation_terms(bp, cfg, Xtr)["z"]
    err = float(np.max(np.abs(z_b - (offset + F @ theta_b))))
    if err > FORWARD_TOL:
        raise SystemExit(f"{case} {role}: genome forward differs from offset + F theta ({err:.3g})")
    z_n = gs.output_preactivation_terms(newton, cfg, Xtr)["z"]
    err_n = float(np.max(np.abs(z_n - (offset + F @ theta_n))))
    if err_n > FORWARD_TOL:
        raise SystemExit(f"{case} {role}: Newton genome differs from its theta ({err_n:.3g})")
    ll_n, ll_b = logloss(z_n, ytr), logloss(z_b, ytr)
    auc_n = float(roc_auc_score(yte, gs.output_preactivation_terms(newton, cfg, Xte)["z"]))
    auc_b = float(roc_auc_score(yte, gs.output_preactivation_terms(bp, cfg, Xte)["z"]))
    return dict(case=case, role=role, condition=cond, n_params=len(theta0),
                newton_iter=ninfo["n_iter"], newton_converged=ninfo["converged"],
                bp_epochs=epochs, bp_converged=converged,
                train_logloss_newton=ll_n, train_logloss_bp=ll_b, d_train_logloss=ll_b - ll_n,
                max_abs_d_readout=float(np.max(np.abs(theta_b[1:] - theta_n[1:]))) if len(theta0) > 1 else 0.0,
                d_output_bias=float(theta_b[0] - theta_n[0]),
                test_auc_newton=auc_n, test_auc_bp=auc_b, d_test_auc=auc_b - auc_n)


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def read_rows(path):
    ints = {"n_params", "newton_iter", "bp_epochs", "condition", "draw_seed"}
    out = []
    with open(path) as f:
        for r in csv.DictReader(f):
            row = {}
            for k, v in r.items():
                if v in ("True", "False"):
                    row[k] = v == "True"
                elif k in ints and v.lstrip("-").isdigit():
                    row[k] = int(v)
                else:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            out.append(row)
    return out


def main_kaiming():
    """Amendment K: the same check on the 350 Kaiming sham refits (35 cases x 10 draws)."""
    import run_rescue as rr
    torch.set_num_threads(1)
    from explaneat.db.base import db
    db.init_db()
    data = ec.load_data()
    Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    leaves = r2.load_pool(ec.read_runs(), data)
    _, pair_rows, _, prepared = r2.select(leaves, data)
    r2.check_against_committed(pair_rows, r2.committed_selection_rows())
    cases = [r["case"] for r in pair_rows if r["include"] and all(x in prepared[r["case"]]["grafts"]
                                                                 for x in CONDITION)]
    assert len(cases) == 35, len(cases)
    rows = []
    for case in cases:
        P = prepared[case]
        cfg = P["R"]["config"]
        gr = P["grafts"]["alias"]
        for seed in K_SEEDS:
            sh, _ = gs.kaiming_sham(gr["graft"], cfg, gr["rec"], Xtr, seed)
            newton, ninfo = rr.refit_graft(sh, gr["rec"], cfg, Xtr, ytr)
            row = compare(case, "kaiming sham", "K8", sh, gr["rec"], cfg, newton, ninfo,
                          Xtr, ytr, Xte, yte)
            rows.append(dict(row, draw_seed=seed))
        print(f"{case}: kaiming dLL max {max(abs(r['d_train_logloss']) for r in rows[-10:]):.2e}", flush=True)
    write_rows(OUT_K_CSV, rows)
    write_md(read_rows(OUT_CSV), rows)
    print(f"wrote {OUT_K_CSV.name} and {OUT_MD.name}")


def main():
    if "--kaiming" in sys.argv[1:]:
        return main_kaiming()
    torch.set_num_threads(1)
    from explaneat.db.base import db
    db.init_db()
    data = ec.load_data()
    Xtr, ytr, Xte, yte = data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    t0 = time.time()
    leaves = r2.load_pool(ec.read_runs(), data)
    _, pair_rows, _, prepared = r2.select(leaves, data)
    r2.check_against_committed(pair_rows, r2.committed_selection_rows())
    cases = [r["case"] for r in pair_rows if r["include"] and all(x in prepared[r["case"]]["grafts"]
                                                                 for x in CONDITION)]
    print(f"selection rebuilt and matches the committed file ({time.time() - t0:.0f}s); {len(cases)} cases")
    assert len(cases) == 35, len(cases)

    rows = []
    for case in cases:
        P = prepared[case]
        cfg = P["R"]["config"]
        for role, cond in CONDITION.items():
            gr = P["grafts"][role]
            gg, rec, newton, ninfo = gr["graft"], gr["rec"], gr["refit"], gr["refit_info"]
            offset, F, theta0, readout, groups = design(gg, cfg, Xtr, rec)
            theta_n = np.array([ninfo["output_bias_after"], *ninfo["readout_weights_after"],
                                *ninfo["group_scales_after"]], dtype=np.float64)
            theta_b, epochs, converged = backprop(offset, F, ytr, theta0)
            bp = write_theta(gg, theta_b, readout, groups)
            z_b = gs.output_preactivation_terms(bp, cfg, Xtr)["z"]
            err = float(np.max(np.abs(z_b - (offset + F @ theta_b))))
            if err > FORWARD_TOL:
                raise SystemExit(f"{case} {role}: genome forward differs from offset + F theta ({err:.3g})")
            z_n = gs.output_preactivation_terms(newton, cfg, Xtr)["z"]
            err_n = float(np.max(np.abs(z_n - (offset + F @ theta_n))))
            if err_n > FORWARD_TOL:
                raise SystemExit(f"{case} {role}: Newton genome differs from its theta ({err_n:.3g})")
            ll_n, ll_b = logloss(z_n, ytr), logloss(z_b, ytr)
            auc_n = float(roc_auc_score(yte, gs.output_preactivation_terms(newton, cfg, Xte)["z"]))
            auc_b = float(roc_auc_score(yte, gs.output_preactivation_terms(bp, cfg, Xte)["z"]))
            rows.append(dict(case=case, role=role, condition=cond, n_params=len(theta0),
                             newton_iter=ninfo["n_iter"], newton_converged=ninfo["converged"],
                             bp_epochs=epochs, bp_converged=converged,
                             train_logloss_newton=ll_n, train_logloss_bp=ll_b, d_train_logloss=ll_b - ll_n,
                             max_abs_d_readout=float(np.max(np.abs(theta_b[1:] - theta_n[1:]))) if len(theta0) > 1 else 0.0,
                             d_output_bias=float(theta_b[0] - theta_n[0]),
                             test_auc_newton=auc_n, test_auc_bp=auc_b, d_test_auc=auc_b - auc_n))
        print(f"{case}: " + "  ".join(f"{r['role']} dLL {r['d_train_logloss']:+.2e} dAUC {r['d_test_auc']:+.5f} "
                                     f"ep {r['bp_epochs']}" for r in rows[-3:]), flush=True)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    write_md(rows)
    print(f"wrote {OUT_CSV.name} and {OUT_MD.name}")


def write_md(rows, kaiming_rows=None):
    def line(label, sel):
        out = [label, str(len(sel))]
        for k in ("d_train_logloss", "max_abs_d_readout", "d_output_bias", "d_test_auc"):
            md, mx = summary([r[k] for r in sel])
            out.append(f"{md:.2e} / {mx:.2e}")
        out.append(f"{sum(r['bp_converged'] for r in sel)}/{len(sel)}")
        out.append(f"{st.median(r['bp_epochs'] for r in sel):g} ({min(r['bp_epochs'] for r in sel)}–"
                   f"{max(r['bp_epochs'] for r in sel)})")
        return "| " + " | ".join(out) + " |"
    signs = {k: (sum(r[k] > 0 for r in rows), sum(r[k] < 0 for r in rows))
             for k in ("d_train_logloss", "d_test_auc")}
    L = ["# D2 refit check: Newton refit vs masked backprop", "",
         "Generated by `experiments/churn/refit_check.py` (plan: `REFIT_CHECK_PLAN.md`); per-case rows in "
         "`refit_check.csv`. Do not edit by hand.", "",
         "For each of the 35 D2 cases, the readout refit of conditions 4 (alias), 8 (sham) and 9 (wrong-family) was "
         "redone by masked backprop on the same parameters (grafted readout weights, identity-exit scale, output "
         "bias; everything else frozen; Adadelta lr 1.5, full batch, from the grafted values, until the train "
         "log-loss changed by less than 1e-8 or 20,000 epochs) and compared with D2's damped-Newton refit "
         "(L2 1e-6 on the readout parameters). Differences are backprop minus Newton; cells give the median / the "
         "largest absolute difference.", "",
         "| Condition | Refits | Train log-loss | Readout weights (max abs) | Output bias | Test AUC | "
         "Backprop met tolerance | Epochs, median (range) |",
         "|---|---|---|---|---|---|---|---|"]
    for role, cond in CONDITION.items():
        L.append(line(f"{cond} ({role})", [r for r in rows if r["role"] == role]))
    L.append(line("all", rows))
    flagged = [r for r in rows if abs(r["d_train_logloss"]) > FLAG_LL or not r["bp_converged"]]
    big_w = sorted(rows, key=lambda r: -r["max_abs_d_readout"])[:3]
    L += ["", f"**Refits where the two disagree on the fit** (|train log-loss difference| > {FLAG_LL:g}, or backprop "
          "reached the epoch cap):", "",
          "| Case | Condition | Train log-loss diff | Readout weights (max abs) | Output bias | Test AUC diff | Epochs |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {r['case']} | {r['condition']} ({r['role']}) | {r['d_train_logloss']:+.2e} | {r['max_abs_d_readout']:.3g} | "
          f"{r['d_output_bias']:+.3g} | {r['d_test_auc']:+.5f} | {r['bp_epochs']}{'' if r['bp_converged'] else ' (cap)'} |"
          for r in flagged] or ["| none | | | | | | |"]
    L += ["", "**Largest readout-weight differences** (for scale against their effect on the fit):", "",
          "| Case | Condition | Readout weights (max abs) | Train log-loss diff | Parameters |", "|---|---|---|---|---|"]
    L += [f"| {r['case']} | {r['condition']} ({r['role']}) | {r['max_abs_d_readout']:.3g} | {r['d_train_logloss']:+.2e} | "
          f"{r['n_params']} |" for r in big_w]
    L += ["", f"Sign of the differences over all {len(rows)} refits (backprop higher / lower than Newton): "
          f"train log-loss {signs['d_train_logloss'][0]}/{signs['d_train_logloss'][1]}, "
          f"test AUC {signs['d_test_auc'][0]}/{signs['d_test_auc'][1]}.", "",
          "Regenerate:", "", "```bash",
          "PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \\",
          "  uv run python experiments/churn/refit_check.py", "```", ""]
    if kaiming_rows is None and OUT_K_CSV.exists():
        kaiming_rows = read_rows(OUT_K_CSV)
    if kaiming_rows:
        K = kaiming_rows
        flagged = [r for r in K if abs(r["d_train_logloss"]) > FLAG_LL or not r["bp_converged"]]
        L += ["## Kaiming sham refits (amendment K)", "",
              "The same check on the readout refit of the Kaiming sham (condition K8, `RESCUE2_REINIT_PLAN.md` "
              "amendment K): 35 cases x 10 draws (seeds 1000-1009); per-refit rows in `refit_check_kaiming.csv`.", "",
              "| Condition | Refits | Train log-loss | Readout weights (max abs) | Output bias | Test AUC | "
              "Backprop met tolerance | Epochs, median (range) |",
              "|---|---|---|---|---|---|---|---|", line("K8 (Kaiming sham)", K), "",
              f"**Refits where the two disagree on the fit** (|train log-loss difference| > {FLAG_LL:g}, or backprop "
              "reached the epoch cap):", "",
              "| Case | Draw | Train log-loss diff | Readout weights (max abs) | Output bias | Test AUC diff | Epochs |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r['case']} | {r['draw_seed']} | {r['d_train_logloss']:+.2e} | {r['max_abs_d_readout']:.3g} | "
              f"{r['d_output_bias']:+.3g} | {r['d_test_auc']:+.5f} | {r['bp_epochs']}{'' if r['bp_converged'] else ' (cap)'} |"
              for r in flagged] or ["| none | | | | | | |"]
        ks = (sum(r["d_train_logloss"] > 0 for r in K), sum(r["d_train_logloss"] < 0 for r in K),
              sum(r["d_test_auc"] > 0 for r in K), sum(r["d_test_auc"] < 0 for r in K))
        L += ["", f"Sign of the differences over the {len(K)} Kaiming refits (backprop higher / lower than Newton): "
              f"train log-loss {ks[0]}/{ks[1]}, test AUC {ks[2]}/{ks[3]}.", "",
              "Regenerate:", "", "```bash",
              "PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_dev \\",
              "  uv run python experiments/churn/refit_check.py --kaiming", "```", ""]
    OUT_MD.write_text("\n".join(L))


if __name__ == "__main__":
    main()
