"""Twin genomes for a second explanation of the same network (paper re-run, 27 Nov 2026).

    DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python experiments/paper_rerun/clone_genomes.py
    DATABASE_URL=postgresql://localhost/explaneat_v4 uv run python experiments/paper_rerun/clone_genomes.py --check

The tools hold one explanation per genome. To explain a network a second time without touching the
first explanation, this copies the genome into a twin: a new Experiment row (same config, dataset and
split; ``config_json["clone_of"]`` names the original), one Population row (the original's generation)
and one Genome row (same ``genome_data``, ``genome_id`` and fitness; no parents or species). Nothing of
the original is changed and no explanation is copied.

Idempotent: a twin is found again by ``config_json["clone_of"]["label"]``. Writes ``clones.csv``
(label, original and twin ids). ``--check`` writes nothing to the database: it asserts every twin's
phenotype and its predictions on the training split equal the original's (``check.csv``).

Refuses to run against explaneat_dev.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The networks (design choice: the three AAAI paper networks of experiments/10seed/runs_paper_reference.csv,
# and the churn case of experiments/churn_case/).
NETWORKS = {
    "adult-paper-v4": "4bc8fa07-bbf5-48e4-96a8-77be8b577ba3",
    "heart-paper-v4": "9022a9eb-ecf9-41ba-b138-28ed4d131c9d",
    "monk2-paper-v4": "23dde0fa-a635-4974-91aa-c05266ea0747",
    "churn-case-v4": "9cacd431-a3b0-4649-89fb-961d5a6fe5b3",
}
PURPOSE = "second explanation, frozen methodology v4 (experiments/paper_rerun)"


def _db():
    url = os.environ.get("DATABASE_URL", "")
    if not url.rstrip("/").endswith("explaneat_v4"):
        sys.exit(f"DATABASE_URL must be explaneat_v4 (got {url!r}); explaneat_dev is never written")
    from explaneat.db import db
    db.init_db(url)
    return db


def find_twin(session, label):
    from explaneat.db.models import Experiment
    return (session.query(Experiment)
            .filter(Experiment.config_json["clone_of"]["label"].astext == label).one_or_none())


def clone(session, label, genome_id):
    from explaneat.db.models import Experiment, Genome, Population
    twin_exp = find_twin(session, label)
    g = session.get(Genome, uuid.UUID(genome_id))
    pop = g.population
    exp = pop.experiment
    if twin_exp is not None:
        tpop = session.query(Population).filter_by(experiment_id=twin_exp.id).one()
        tg = session.query(Genome).filter_by(population_id=tpop.id).one()
        return exp, g, twin_exp, tg, False
    now = datetime.now(timezone.utc)
    cfg = copy.deepcopy(exp.config_json or {})
    cfg["clone_of"] = {"label": label, "experiment_id": str(exp.id), "genome_id": str(g.id),
                       "population_id": str(pop.id), "generation": pop.generation, "purpose": PURPOSE}
    twin_exp = Experiment(
        id=uuid.uuid4(), experiment_sha=exp.experiment_sha, name=f"{exp.name} [twin {label}]",
        description=f"Twin of experiment {exp.id} for a {PURPOSE}.", dataset_name=exp.dataset_name,
        dataset_version=exp.dataset_version, config_json=cfg, neat_config_text=exp.neat_config_text,
        start_time=now, end_time=now, status="completed", git_commit_sha=exp.git_commit_sha,
        git_branch=exp.git_branch, hardware_info=exp.hardware_info, dataset_id=exp.dataset_id,
        random_seed=exp.random_seed, split_id=exp.split_id, config_template_id=exp.config_template_id,
        created_at=now, updated_at=now)
    session.add(twin_exp)
    tpop = Population(
        id=uuid.uuid4(), experiment_id=twin_exp.id, generation=pop.generation, population_size=1,
        num_species=1, best_fitness=g.fitness, mean_fitness=g.fitness, stdev_fitness=0.0,
        config_json=copy.deepcopy(pop.config_json or {}), created_at=now, updated_at=now)
    session.add(tpop)
    tg = Genome(
        id=uuid.uuid4(), population_id=tpop.id, species_id=None, genome_id=g.genome_id, fitness=g.fitness,
        adjusted_fitness=g.adjusted_fitness, genome_data=copy.deepcopy(g.genome_data), parent1_id=None,
        parent2_id=None, mutation_history=None, network_depth=g.network_depth, network_width=g.network_width,
        num_nodes=g.num_nodes, num_connections=g.num_connections,
        num_enabled_connections=g.num_enabled_connections, created_at=now, updated_at=now)
    session.add(tg)
    session.flush()
    return exp, g, twin_exp, tg, True


def predictions(session, genome_id):
    """The phenotype (node and connection ids, weights, biases) and the training-split predictions, read
    through the evidence routes' own loaders (the split's stored rows and scaler)."""
    import numpy as np
    import torch
    from explaneat.api.routes.evidence import _load_genome_and_config, _load_split_data
    from explaneat.core.explaneat import ExplaNEAT
    from explaneat.core.structure_network import StructureNetwork
    gdb, ng, config = _load_genome_and_config(session, genome_id)
    ph = ExplaNEAT(ng, config).get_phenotype_network()
    split_id = str(gdb.population.experiment.split_id)
    X, *_ = _load_split_data(session, split_id, "train", 1.0, None)
    sig = (sorted((n.id, n.bias, str(n.activation)) for n in ph.nodes),
           sorted((c.from_node, c.to_node, c.weight, c.enabled) for c in ph.connections))
    sn = StructureNetwork(ph)
    sn.override_output_activation(sn.model_output_activation)
    sn.override_hidden_activation(sn.model_hidden_activation)
    with torch.no_grad():
        y = sn.forward(torch.as_tensor(np.asarray(X), dtype=torch.float64)).numpy().ravel()
    return sig, y, len(X), split_id


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="write nothing; compare every twin with its original")
    args = ap.parse_args(argv)
    db = _db()
    rows = []
    if not args.check:
        with db.session_scope() as s:
            for label, gid in NETWORKS.items():
                exp, g, texp, tg, made = clone(s, label, gid)
                rows.append(dict(label=label, original_genome_id=str(g.id), original_experiment_id=str(exp.id),
                                 twin_genome_id=str(tg.id), twin_experiment_id=str(texp.id),
                                 dataset_id=str(exp.dataset_id), split_id=str(exp.split_id)))
                print(f"{'created' if made else 'exists '} {label}: twin genome {tg.id}")
        with open(HERE / "clones.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {HERE / 'clones.csv'}")
        return 0
    import numpy as np
    out, ok = [], True
    with db.session_scope() as s:
        for r in csv.DictReader(open(HERE / "clones.csv")):
            so, yo, no, spo = predictions(s, r["original_genome_id"])
            st, yt, nt, spt = predictions(s, r["twin_genome_id"])
            same_ph = so == st
            same_split = spo == spt
            max_diff = float(np.max(np.abs(yo - yt))) if yo is not None else float("nan")
            good = same_ph and same_split and max_diff == 0.0
            ok &= good
            out.append(dict(label=r["label"], same_phenotype=same_ph, same_split=same_split, train_rows=no,
                            max_abs_prediction_diff=max_diff, identical=good))
            print(out[-1])
        s.rollback()
    with open(HERE / "check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
