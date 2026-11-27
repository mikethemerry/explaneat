"""Model summary (explaneat/analysis/model_summary.py, explaneat/api/routes/summary.py) and the
"which record is this" fields of the record and review routes."""

import json
import os
from datetime import datetime, timedelta

import numpy as np
import pytest

from explaneat.analysis import model_summary as ms


# ------------------------------------------------------------------ library
def _ops():
    return [
        {"seq": 0, "type": "split_node", "params": {"node_id": "-1"}},
        {"seq": 1, "type": "add_identity_node", "params": {}},
        {"seq": 2, "type": "annotate", "params": {"name": "A"}},
        {"seq": 3, "type": "annotate", "params": {"name": "B"}},
        {"seq": 4, "type": "annotate", "params": {"name": "C", "child_annotation_ids": ["A"]}},
        {"seq": 5, "type": "annotate", "params": {"name": "R", "child_annotation_ids": ["B", "C"]}},
    ]


def test_explanation_counts():
    c = ms.explanation_counts(_ops())
    assert (c["n_leaf"], c["n_composition"], c["n_parts"]) == (2, 2, 4)
    assert c["root"] == "R" and c["n_first_order"] == 2
    assert (c["n_splits"], c["n_identity"]) == (1, 1)
    # two roots: no first-order count
    assert ms.explanation_counts(_ops()[:4])["n_first_order"] is None
    assert ms.explanation_counts([])["n_parts"] == 0


def test_median_iqr_matches_numpy():
    v = [50, 51, 53, 55, 60, 61, 63, 63, 65, 66]
    m = ms.median_iqr(v + [None, float("nan")])
    assert m["median"] == 60.5 and m["q1"] == 53.5 and m["q3"] == 63 and m["n"] == 10
    assert ms.median_iqr([None]) is None
    assert ms.aggregate([{"a": 1}, {"a": 3}], ["a", "b"]) == {"a": ms.median_iqr([1, 3]), "b": None}


def test_stream_writes_and_window_counts():
    t0 = datetime(2026, 1, 1, 12, 0, 0)
    ops = [{"type": "annotate", "created_at": (t0 + timedelta(minutes=3)).isoformat(),
            "params": {"name": "A", "evidence": {"records": [{"timestamp": (t0 + timedelta(minutes=9)).isoformat()}],
                                                  "visualizations": [{}]}}}]
    inc, n_excl, n_rec = ms.stream_writes(ops)
    assert max(inc) == ms.ts(t0 + timedelta(minutes=9)) and n_excl == 1 and n_rec == 1
    assert ms.record_minutes({"start": t0.isoformat(), "end": (t0 + timedelta(minutes=12)).isoformat()}) == 12.0
    assert ms.record_minutes({}) is None


def test_network_structure_and_library_metrics(neat_config):
    import neat
    from neat.genes import DefaultConnectionGene, DefaultNodeGene

    g = neat.DefaultGenome(1)
    for k in (0, 1):
        g.nodes[k] = DefaultNodeGene(k)
        g.nodes[k].bias, g.nodes[k].activation, g.nodes[k].aggregation, g.nodes[k].response = 0.0, "relu", "sum", 1.0
    for a, b in ((-1, 1), (1, 0), (-2, 0), (-3, 0)):
        c = DefaultConnectionGene((a, b))
        c.weight, c.enabled = 1.0, True
        g.connections[(a, b)] = c
    s = ms.network_structure(g, neat_config)
    n_in = len(neat_config.genome_config.input_keys)
    assert s["n_inputs"] == n_in and s["inputs_connected"] == 3 and s["hidden_nodes"] == 1
    assert s["phenotype_connections_enabled"] == 4 and s["depth"] == 2
    assert s["skip_connections"] == 0 and s["direct_io_edges"] == 2
    lib = ms.library_metrics(g, neat_config)
    assert lib["layers"] - 1 == s["depth"]
    assert lib["skippiness"] == pytest.approx(2 / 4)   # the two direct edges skip the hidden layer


# ------------------------------------------------------------------ API
def _record(label, gid, minutes=None, start="2026-01-01T12:00:00", end="2026-01-01T12:20:00"):
    r = {"label": label, "genome_id": gid, "start": start, "end": end}
    if minutes is not None:
        r["mike_verification"] = {"verified": True, "minutes": minutes}
    return json.dumps(r)


@pytest.fixture
def api(test_db, db_session, test_genome, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from explaneat.api.app import create_app
    from explaneat.api.routes import summary
    from explaneat.db import Dataset, DatasetSplit, Experiment, Explanation, Population

    summary._CACHE.clear()
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 10))
    y = (X[:, 0] > 0).astype(float)
    ds = Dataset(name="d", num_samples=60, num_features=10, num_classes=2,
                 feature_names=[f"f{i}" for i in range(10)])
    ds.set_data(X, y)
    db_session.add(ds)
    db_session.flush()
    sp = DatasetSplit(dataset_id=ds.id, split_type="train_test", train_indices=list(range(40)),
                      test_indices=list(range(40, 60)))
    db_session.add(sp)
    db_session.flush()
    pop = db_session.get(Population, test_genome.population_id)
    exp = db_session.get(Experiment, pop.experiment_id)
    exp.split_id, exp.dataset_id, exp.name = sp.id, ds.id, "study-s3"
    ops = [{"seq": 0, "type": "annotate", "params": {
        "name": "lin", "entry_nodes": [str(i) for i in range(-10, 0)], "exit_nodes": ["0"],
        "subgraph_nodes": [str(i) for i in range(-10, 1)],
        "subgraph_connections": [[str(i), "0"] for i in range(-10, 0)]},
        "result": {"annotation_id": "ann_0"}, "created_at": "2026-01-01T12:05:00"}]
    db_session.add(Explanation(genome_id=test_genome.id, operations=ops, created_at=datetime(2026, 1, 1, 12, 0, 0)))
    db_session.commit()

    gid = str(test_genome.id)
    old, new = tmp_path / "s" / "explanations", tmp_path / "s" / "explanations_v4"
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    (old / "t-s3.json").write_text(_record("t-s3", gid), encoding="utf-8")
    (new / "t-s3.json").write_text(_record("t-s3", gid, minutes=7), encoding="utf-8")
    monkeypatch.setenv("EXPLANEAT_RECORDS_DIR", os.pathsep.join([str(old), str(new)]))
    monkeypatch.setenv("EXPLANEAT_RECORDS_DISCOVER", "0")
    monkeypatch.setenv("EXPLANEAT_RECORDS_DB", "0")
    return TestClient(create_app()), gid, str(exp.id)


@pytest.mark.db
def test_genome_summary_route(api):
    client, gid, _ = api
    r = client.get(f"/api/genomes/{gid}/summary")
    assert r.status_code == 200, r.text
    b = r.json()
    m = b["metrics"]
    assert m["inputs_connected"] == 10 and m["n_inputs"] == 10 and m["hidden_nodes"] == 0
    assert m["enabled_connections"] == 10 and m["depth"] == 1 and m["layers"] == 2
    assert (m["n_parts"], m["n_leaf"], m["n_composition"], m["n_first_order"]) == (1, 1, 0, 0)
    assert m["structural_coverage"] == 1.0 and m["function_preservation_max_abs_err"] == 0.0
    assert 0 <= m["train_auc"] <= 1 and 0 <= m["test_auc"] <= 1
    assert b["performance"]["train"]["n"] == 40 and b["performance"]["test"]["n"] == 20
    assert m["agent_minutes"] == 5.0 and m["record_minutes"] == 20.0
    # the first record set searched wins by default; the other is listed
    assert b["record"]["label"] == "t-s3" and b["record"]["study"] == "s"
    assert [o["label"] for o in b["other_records"]] == ["s-v4.t-s3"]
    assert m["verification_minutes"] is None
    # study= picks the v4 record
    b = client.get(f"/api/genomes/{gid}/summary?study=s-v4").json()
    assert b["record"]["label"] == "s-v4.t-s3" and b["metrics"]["verification_minutes"] == 7
    assert client.get("/api/genomes/00000000-0000-0000-0000-000000000000/summary").status_code == 404


@pytest.mark.db
def test_experiments_summary_route(api, monkeypatch):
    client, gid, eid = api
    assert client.get("/api/experiments/summary").status_code == 400
    r = client.get(f"/api/experiments/summary?ids={eid}&study=s-v4")
    assert r.status_code == 200, r.text
    b = r.json()
    (e,) = b["experiments"]
    assert e["seed"] == 3 and e["primary_genome_id"] == gid and e["explained"]
    assert {x["label"] for x in e["genomes"][0]["records"]} == {"t-s3", "s-v4.t-s3"}
    assert e["summaries"][0]["metrics"]["verification_minutes"] == 7
    assert b["n"] == 1 and b["aggregate"]["hidden_nodes"]["median"] == 0
    assert "test_auc" in b["columns"]
    assert client.get("/api/experiments/summary?q=study-s").json()["n"] == 1
    assert client.get("/api/experiments/summary?q=nomatch").json()["n"] == 0
    # read-only mode: GETs still work
    monkeypatch.setenv("EXPLANEAT_READ_ONLY", "1")
    assert client.get(f"/api/experiments/summary?ids={eid}").status_code == 200


@pytest.mark.db
def test_record_routes_name_other_records(api):
    client, gid, _ = api
    b = client.get(f"/api/genomes/{gid}/tools/record").json()
    assert b["record"]["label"] == "t-s3" and b["source"]["study"] == "s"
    assert b["source"]["location"].endswith("explanations/t-s3.json")
    assert [o["label"] for o in b["others"]] == ["s-v4.t-s3"] and b["others"][0]["verified"]
    b = client.get(f"/api/genomes/{gid}/tools/record?label=s-v4.t-s3").json()
    assert b["record"]["label"] == "s-v4.t-s3" and [o["label"] for o in b["others"]] == ["t-s3"]
