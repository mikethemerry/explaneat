"""Ch 7 Experiment 3, step 2: is there a wrong-family donor for the MONK-2 graft study (F2)?

For each of F2's 14 cases (recipient, gate donor), every leaf part of a correct MONK-2 seed
(train AUC 1.0) is checked, on train only, against the wrong-family rule:
- graftable into the recipient (all-input entries, the collapse preconditions, no connection-key
  collision);
- a readout edge to the output;
- |r| < 0.3 between its train logit contribution and the gate's;
- train restore gain > 0.

Writes monk2_wrong_family_check.csv (one row per case x leaf). No test data is read; read only
on the database.

    DATABASE_URL=postgresql://localhost/explaneat_dev PYTHONHASHSEED=0 \\
        uv run python experiments/churn/monk2_wrong_family_check.py
"""

from __future__ import annotations

import csv

import numpy as np
import torch

import ext_common as ec  # noqa: F401  (paths, READ ONLY sessions)
import graft_fg as fg
import run_monk2graft as m2
from ext_common import gs

MAX_ABS_R = 0.3
OUT = fg.HERE / "monk2_wrong_family_check.csv"


def main():
    torch.set_num_threads(1)
    from explaneat.db.base import db
    db.init_db()
    data = fg.load_split_any(fg.MONK2_SPLIT)
    runs, correct, wrong, gen = m2.load(data)
    _, pair_rows, _, cases = m2.selection(data, runs, correct, wrong, gen)
    committed = [r for r in fg.read_rows(m2.SEL_OUT) if r["kind"] == "pair"]
    fg.check_selection(pair_rows, committed, m2.SEL_KEYS, m2.SEL_FLOATS)
    if len(cases) != 14:
        raise SystemExit(f"{len(cases)} F2 cases, expected 14")
    leaf_rows, pool = fg.candidate_leaves({s: gen[s] for s in correct}, data, min_gain=0.0)
    by_name = {(p["seed"], p["name"]): p for p in pool}
    rows = []
    for c in cases:
        r, gate = c["recipient"], c["donor"]
        for L in leaf_rows:
            p = by_name.get((L["seed"], L["name"]))
            row = {"case": f"r{r['seed']}-{c['arm']}", "recipient_seed": r["seed"],
                   "gate_seed": gate["seed"], "gate": gate["name"], "leaf_seed": L["seed"],
                   "leaf": L["name"], "train_restore_gain": L["train_restore_gain"],
                   "entries_all_inputs": L.get("entries_all_inputs", False),
                   "preconditions_ok": L["preconditions_ok"],
                   "has_readout": bool(L.get("n_readout")), "is_gate": (L["seed"], L["name"]) == (
                       gate["seed"], gate["name"])}
            if p is not None:
                row["r_with_gate"] = gs.pearson_r(p["s"], gate["s"])
                row["graftable"] = not gs.graft_collisions(r["genome"], r["config"], p["sub"])
            else:
                row["r_with_gate"], row["graftable"] = "", False
            row["qualifies"] = bool(
                row["graftable"] and row["has_readout"] and row["preconditions_ok"]
                and row["entries_all_inputs"] and not row["is_gate"]
                and row["r_with_gate"] != "" and np.isfinite(row["r_with_gate"])
                and abs(row["r_with_gate"]) < MAX_ABS_R and L["train_restore_gain"] > 0)
            rows.append(row)
    cols = list(rows[0])
    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: repr(v) if isinstance(v, float) else v for k, v in row.items()})
    n_q = sum(r["qualifies"] for r in rows)
    print(f"wrote {OUT} ({len(rows)} rows); {len({(r['leaf_seed'], r['leaf']) for r in rows})} "
          f"leaves from correct seeds {correct}; qualifying (case, leaf) pairs: {n_q}")
    for row in rows:
        if row["qualifies"]:
            print("   ", row["case"], row["leaf_seed"], row["leaf"], row["r_with_gate"])


if __name__ == "__main__":
    main()
