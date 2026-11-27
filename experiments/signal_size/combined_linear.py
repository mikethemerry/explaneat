"""Combined size of the linear terms every seed carries (Experiment 2 signal tick tables).

For each set (Adult, Churn-100, Heart-100) the tick tables group the linear terms that all ten
seeds carry in the same direction into one row. Its "size" is the size of their *combined*
contribution, not of each term: for each seed, the per-training-row sum of the logit contributions
of all the terms in the group, then ``contribution_sd`` of that sum (the clipped SD of the shared
presence rule, ``explaneat/analysis/signal_presence.py``).

The analyses saved each term's clipped SD (``sd_robust`` / ``sd_contribution``) but not the per-row
contributions, so this script rebuilds them with each set's own analysis code (imported, not
copied), so the projection is the same:

- Adult: ``experiments/adult_signals/catalogue.py`` (``load_all``, ``build_basis``, ``project``,
  ``comp``); the network cache goes to ``cache/adult/`` here, never to the analysis folder.
- Churn-100: ``experiments/churn_signals/basis.py`` (``build_basis``) and ``catalogue.Proj`` on the
  network's training logit ``m.ev.logit(m.X)`` (``common.ChurnNet.full_tr``).
- Heart-100: ``experiments/heart100_audit/audit.py`` (``linear_basis``, ``ols``; the term's
  contribution is ``beta_j * (Phi_j - mean)``, as ``Net.linear_presence``) on ``m.ev.logit(m.X)``.

The group: the linear terms whose state is "ok" (presence ``used``, direction ``ok``) in all ten
seeds, read from the analysis outputs (``matrix.csv`` of adult_signals and churn_signals,
``linear_core.csv`` of heart100_audit), the rule of ``thesis/ch7/exp2/signal_ticks.py``.

Check (asserted): every single linear term's clipped SD recomputed here equals the analysis's
stored value to 1e-9, in every seed, so the reconstruction is the analyses' projection.

Output: ``combined_linear.csv`` (set, network, seed, terms, sd_robust_combined).

    PGOPTIONS='-c default_transaction_read_only=on' DATABASE_URL=postgresql://localhost/explaneat_v4 \\
    EXPLANEAT_RECORDS_DIR=experiments/10seed/explanations_v4 OMP_NUM_THREADS=1 PYTHONHASHSEED=0 \\
    uv run python experiments/signal_size/combined_linear.py

Every database session is read only (``plain_language.load_model`` issues SET TRANSACTION READ ONLY).
"""
from __future__ import annotations

import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for p in (str(REPO), str(REPO / "experiments/churn_signals"), str(REPO / "experiments/heart100_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from explaneat.analysis.signal_presence import contribution_sd  # noqa: E402

TOL = 1e-9
SEEDS = range(10)


def _module(name, path):
    """Import an analysis script under a unique name (adult and churn both have a catalogue.py)."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(rel):
    with open(REPO / rel) as f:
        return list(csv.DictReader(f))


def always_ok(rel, key, state):
    """Terms whose state is 'ok' in all ten seeds, in first-appearance order; and every linear
    term's stored clipped SD by (seed, term)."""
    per, sd = {}, {}
    for r in _rows(rel):
        k = key(r)
        if k is None:
            continue
        seed = int(r["network"].rsplit("-s", 1)[1])
        per.setdefault(k, [None] * 10)[seed] = state(r)
        sd[(seed, k)] = r
    return [k for k, st in per.items() if all(x == "ok" for x in st)], sd


def check(set_name, stored, recon):
    """Recomputed single-term clipped SD == stored, for every (seed, term)."""
    worst = 0.0
    for k, v in stored.items():
        d = abs(contribution_sd(recon[k]) - v)
        worst = max(worst, d)
        assert d < TOL, (set_name, k, v, contribution_sd(recon[k]))
    print(f"  {set_name}: {len(stored)} single-term SDs reproduced, max |diff| {worst:.1e}", flush=True)
    return worst


# ============================================================================ Adult

def adult():
    cat = _module("adult_catalogue", REPO / "experiments/adult_signals/catalogue.py")
    cat.CACHE = HERE / "cache" / "adult"   # caches only here, never in the analysis folder
    cat.CACHE.mkdir(parents=True, exist_ok=True)
    group, rows = always_ok("experiments/adult_signals/matrix.csv",
                            lambda r: r["signal"] if r["signal"].startswith("lin:") else None,
                            lambda r: ("opp" if r["direction"] == "opp" else "ok") if r["presence"] == "used"
                            else ("weak" if r["presence"] == "weak" else None))
    D, nets = cat.load_all()
    B = cat.build_basis(D)
    out, stored, recon = [], {}, {}
    for seed in SEEDS:
        lab = f"adult-s{seed}"
        _, beta = cat.project(B, nets[lab]["eta_tr"])
        for (s, b), r in rows.items():
            if s == seed:
                recon[(s, b)] = cat.comp(B, beta, b)
                stored[(s, b)] = float(r["sd_robust"])
        tot = sum(recon[(seed, b)] for b in group)
        out.append(dict(set="adult", network=lab, seed=seed, terms=" ".join(group),
                        sd_robust_combined=contribution_sd(tot)))
    return out, check("adult", stored, recon)


# ============================================================================ Churn-100

def churn():
    import common  # experiments/churn_signals/common.py
    from basis import build_basis
    from explaneat.analysis.plain_language import load_model
    from explaneat.export.plain_cli import genome_for_label
    cat = _module("churn_catalogue", REPO / "experiments/churn_signals/catalogue.py")
    common.check_env()
    group, rows = always_ok("experiments/churn_signals/matrix.csv",
                            lambda r: r["signal"] if r["signal"].startswith("lin:") else None,
                            lambda r: ("opp" if r["direction"] == "opp" else "ok") if r["presence"] == "used"
                            else ("weak" if r["presence"] == "weak" else None))
    ms = {}
    for seed in SEEDS:
        lab = common.LABELS[seed]
        print("loading", lab, flush=True)
        ms[lab], _ = load_model(genome_for_label(lab))
    m0 = ms[common.LABELS[0]]
    for m in ms.values():
        assert np.array_equal(m.X, m0.X)
    B = build_basis(m0)
    proj = cat.Proj(B)
    out, stored, recon = [], {}, {}
    for seed in SEEDS:
        lab = common.LABELS[seed]
        m = ms[lab]
        _, beta = proj(m.ev.logit(m.X))          # = ChurnNet.full_tr
        for (s, b), r in rows.items():
            if s == seed:
                recon[(s, b)] = B.component(beta, b)
                stored[(s, b)] = float(r["sd_robust"])
        tot = sum(recon[(seed, b)] for b in group)
        out.append(dict(set="churn100", network=lab, seed=seed, terms=" ".join(group),
                        sd_robust_combined=contribution_sd(tot)))
    return out, check("churn100", stored, recon)


# ============================================================================ Heart-100

def heart():
    import audit  # experiments/heart100_audit/audit.py
    from explaneat.analysis.plain_language import load_model
    from explaneat.export.plain_cli import genome_for_label
    group, rows = always_ok("experiments/heart100_audit/linear_core.csv", lambda r: r["term"],
                            lambda r: {"used": r["direction"], "weak": "weak"}.get(r["presence"]))
    ms = {}
    for seed in SEEDS:
        lab = audit.LABELS[seed]
        print("loading", lab, flush=True)
        ms[lab], _ = load_model(genome_for_label(lab))
    m0 = ms[audit.LABELS[0]]
    for m in ms.values():
        assert np.array_equal(m.X, m0.X)
    Phi, terms = audit.linear_basis(m0, m0.X)
    col = dict(terms)
    out, stored, recon = [], {}, {}
    for seed in SEEDS:
        lab = audit.LABELS[seed]
        m = ms[lab]
        _, beta = audit.ols(Phi, m.ev.logit(m.X))   # = Net.full_tr; Net.linear_presence
        for (s, t), r in rows.items():
            if s == seed:
                j = col[t]
                recon[(s, t)] = beta[j] * (Phi[:, j] - Phi[:, j].mean())
                stored[(s, t)] = float(r["sd_contribution"])
        tot = sum(recon[(seed, t)] for t in group)
        out.append(dict(set="heart100", network=lab, seed=seed, terms=" ".join(group),
                        sd_robust_combined=contribution_sd(tot)))
    return out, check("heart100", stored, recon)


def main():
    if "explaneat_v4" not in os.environ.get("DATABASE_URL", ""):
        sys.exit("set DATABASE_URL=postgresql://localhost/explaneat_v4 (read-only use)")
    rows = []
    for f in (adult, churn, heart):
        print(f.__name__, flush=True)
        r, _ = f()
        rows += r
    with open(HERE / "combined_linear.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["set", "network", "seed", "terms", "sd_robust_combined"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "sd_robust_combined": repr(r["sd_robust_combined"])})
    for s in ("adult", "churn100", "heart100"):
        v = [r["sd_robust_combined"] for r in rows if r["set"] == s]
        print(f"{s}: combined SD median {np.median(v):.3f} ({min(v):.3f}-{max(v):.3f})")


if __name__ == "__main__":
    main()
