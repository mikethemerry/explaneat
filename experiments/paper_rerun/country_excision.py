"""Adult (the AAAI paper network): what removing country of origin costs, in stages (read-only).

    DATABASE_URL=postgresql://localhost/explaneat_dev uv run python experiments/paper_rerun/country_excision.py

Checks the thesis claim (Ch 7, Discussion) that disabling the country terms of the capital-gain pathway "yielded a
model that provably does not consult country of origin". The genome is the original Adult network (4bc8fa07, in
explaneat_dev, read in a read-only transaction); nothing is written to any database.

Removing an edge from a country input folds it into its target's bias at the home-country value (design choice):
the model then treats every person as born in the home country (the most common level), so it no longer reads
country, and only people born elsewhere can change. (Setting the weight to zero instead holds the z-scored input at
its mean, which also shifts everyone born in the home country; that is variant pathway_zero, the thesis's ablation.)
A unit that loses its only input keeps a constant, so it no longer consults the input.
Variants (design choice):
- full: the model as trained;
- pathway_zero: the country edges into the capital-gain pathway set to zero (the thesis's ablation, as reported);
- pathway: those edges removed (folded at the home country);
- direct: only the country edges straight to the output removed;
- units: only the country edges into the single-category units removed;
- all_country: every edge from a native-country input removed (the model no longer reads country at all).
For each, on the train and test splits: AUC, accuracy at 0.5, the number of predictions that change class against
the full model, and the mean and largest absolute change in predicted probability; plus the rows the change touches
(any change above 1e-9) and the largest change among the people born outside the home country (the most common native-country level).

Output: country_excision.csv (one row per variant and split) and country_edges.csv (every country edge removed, by
group). Deterministic (no randomness).
"""
from __future__ import annotations

import csv
import os
import uuid
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
GENOME = "4bc8fa07-bbf5-48e4-96a8-77be8b577ba3"
PATHWAY = {"3446", "4739", "2129", "655", "313", "5102", "6421"}   # the capital-gain pathway's units (both explanations)
os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"


def load():
    from explaneat.api.routes.evidence import _load_genome_and_config, _load_split_data
    from explaneat.core.explaneat import ExplaNEAT
    from explaneat.db import db
    db.init_db(os.environ.get("DATABASE_URL", "postgresql://localhost/explaneat_dev"))
    with db.session_scope() as s:
        gdb, ng, config = _load_genome_and_config(s, GENOME)
        split = str(gdb.population.experiment.split_id)
        data = {k: _load_split_data(s, split, k, 1.0, None)[:3] for k in ("train", "test")}
        s.rollback()
    return ExplaNEAT(ng, config).get_phenotype_network(), data


def predict(ph, X):
    from explaneat.core.structure_network import StructureNetwork
    sn = StructureNetwork(ph)
    sn.override_output_activation(sn.model_output_activation)
    sn.override_hidden_activation(sn.model_hidden_activation)
    with torch.no_grad():
        return sn.forward(torch.as_tensor(np.asarray(X), dtype=torch.float64)).numpy().ravel()


def main():
    import copy
    ph, data = load()
    names = list(data["train"][2])
    ids = [str(i) for i in ph.input_node_ids]
    name_of = {i: names[k] for k, i in enumerate(ids)}
    country = {i for i in ids if name_of[i].startswith("native-country")}
    out_ids = {str(o) for o in ph.output_node_ids}
    edges = [c for c in ph.connections if c.enabled and str(c.from_node) in country]

    def group(c):
        t = str(c.to_node)
        return "direct" if t in out_ids else ("pathway" if t in PATHWAY else "units")

    with open(HERE / "country_edges.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "input", "to_node", "weight"])
        for c in sorted(edges, key=lambda c: (group(c), name_of[str(c.from_node)], str(c.to_node))):
            w.writerow([group(c), name_of[str(c.from_node)], str(c.to_node), repr(float(c.weight))])

    variants = {"full": set(), "pathway_zero": {"pathway"}, "pathway": {"pathway"}, "direct": {"direct"},
                "units": {"units"}, "all_country": {"pathway", "direct", "units"}}
    # the home country: the most common native-country level in training (z above the mean = has that level)
    Xtr = np.asarray(data["train"][0])
    us = max((n for n in names if n.startswith("native-country")), key=lambda n: (Xtr[:, names.index(n)] > 0).mean())
    # each country column's z-value for a person born in the home country
    z_home = {}
    for i in country:
        col = Xtr[:, names.index(name_of[i])]
        z_home[i] = float(col.max() if name_of[i] == us else col.min())
    rows = []
    base = {k: predict(ph, data[k][0]) for k in ("train", "test")}
    for v, groups in variants.items():
        m = copy.deepcopy(ph)
        node = {str(n.id): n for n in m.nodes}
        for c in m.connections:
            if c.enabled and str(c.from_node) in country and group(c) in groups:
                if v != "pathway_zero":
                    node[str(c.to_node)].bias = (node[str(c.to_node)].bias or 0.0) + float(c.weight) * z_home[str(c.from_node)]
                c.weight = 0.0
        for split in ("train", "test"):
            X, y, _ = data[split]
            y = np.asarray(y).ravel()
            p = base[split] if v == "full" else predict(m, X)
            d = np.abs(p - base[split])
            foreign = np.asarray(X)[:, names.index(us)] < 0   # not born in the home country
            rows.append(dict(variant=v, split=split, n=len(y), n_foreign_born=int(foreign.sum()),
                             n_edges_removed=sum(group(c) in groups for c in edges),
                             auc=round(float(roc_auc_score(y, p)), 6),
                             accuracy=round(float(((p >= 0.5) == (y == 1)).mean()), 6),
                             flipped_vs_full=int(((p >= 0.5) != (base[split] >= 0.5)).sum()),
                             rows_changed=int((d > 1e-9).sum()),
                             mean_abs_change=round(float(d.mean()), 6), max_abs_change=round(float(d.max()), 6),
                             max_abs_change_home_born=round(float(d[~foreign].max()), 6),
                             mean_abs_change_foreign_born=round(float(d[foreign].mean()), 6),
                             foreign_born_changed_over_1pt=int((d[foreign] > 0.01).sum()),
                             foreign_born_changed_over_10pt=int((d[foreign] > 0.10).sum())))
    with open(HERE / "country_excision.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(edges)} country edges; home country {us} "
          f"({(Xtr[:, names.index(us)] > 0).mean():.3f} of training); wrote country_excision.csv and country_edges.csv")


if __name__ == "__main__":
    main()
